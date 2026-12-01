"""索引编排（离线流水线第 ④ 步：存储）。

一篇 PaperIR 入库的完整步骤：
  1. 参考文献结构化 + 库内互联（小模型）→ paper_references
  2. 切分（v1 MultiGranularityChunker / v2 StructuredChunker）；正文块记下引用的 ref_id（cites）
  3. 向量化 → Qdrant（重新入库先删旧块）
  4. 父块、元素表 → Postgres（按切分器版本区分）
  5. 表格 → 数值行（小模型，带取值条件）→ result_rows
  6. 引用图 → Neo4j（库内论文和库外文献都是 Work 节点）
  7. 论文卡片（小模型）→ papers

每一步的存储都是可选的，没注入就跳过；只依赖 ports，可用 fakes 端到端测试。
同一篇论文重复入库是幂等的：每个存储都先删后写。
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Protocol

from core.config import settings
from core.domain import Chunk, ChunkSet, Granularity, ReferenceRecord
from core.index.chunker import MultiGranularityChunker
from core.index.paper_card import extract_card
from core.index.references import (
    CitationIndex,
    count_contexts,
    detect_style,
    link_library,
    structure_references,
    work_id,
)
from core.index.registry import PaperMeta, PaperRegistry
from core.index.table_extractor import TableExtractor
from core.ingest.schema import PaperIR, ResultRow
from core.ports import (
    ElementStore,
    Embedder,
    GraphStore,
    LLMClient,
    ParentStore,
    ReferenceStore,
    TableStore,
    VectorStore,
)

TABLE_CONCURRENCY = 4


class Chunker(Protocol):
    """切分器：v1 只有 chunk()，v2 还有 split() 返回父块和元素表。"""

    async def chunk(self, paper: PaperIR) -> list[Chunk]: ...


@dataclass
class IndexReport:
    paper_id: str
    n_chunks: int
    n_table_rows: int
    n_citations: int  # 引用图里这篇论文发出的边数
    n_parents: int = 0
    n_elements: int = 0
    n_references: int = 0
    n_linked: int = 0  # 指向库内论文的参考文献数
    chunker: str = "v1"
    skipped: list[str] = field(default_factory=list)  # 没有注入存储而跳过的步骤


def chunker_name(chunker: Chunker) -> str:
    return str(getattr(chunker, "name", "v1"))


async def split(chunker: Chunker, paper: PaperIR) -> ChunkSet:
    """统一两个切分器的输出：v2 直接返回 ChunkSet，v1 只有块。"""
    splitter: Callable[[PaperIR], ChunkSet] | None = getattr(chunker, "split", None)
    if splitter is not None:
        return splitter(paper)
    return ChunkSet(paper_id=paper.paper_id, chunker="v1", chunks=await chunker.chunk(paper))


class Indexer:
    def __init__(
        self,
        *,
        embedder: Embedder,
        vector_store: VectorStore,
        chunker: Chunker | None = None,
        table_extractor: TableExtractor | None = None,
        table_store: TableStore | None = None,
        graph_store: GraphStore | None = None,
        parent_store: ParentStore | None = None,
        element_store: ElementStore | None = None,
        reference_store: ReferenceStore | None = None,
        registry: PaperRegistry | None = None,
        llm: LLMClient | None = None,
        context_model: str | None = None,
        small_model: str | None = None,
    ) -> None:
        self._embedder = embedder
        self._vs = vector_store
        self._chunker: Chunker = chunker or MultiGranularityChunker(
            llm if settings.contextual_chunk else None,
            concurrency=settings.contextual_concurrency,
            timeout=settings.contextual_timeout,
            model=context_model,
        )
        self._table_extractor = table_extractor
        self._table_store = table_store
        self._graph_store = graph_store
        self._parents = parent_store
        self._elements = element_store
        self._references = reference_store
        self._registry = registry
        self._llm = llm
        self._small_model = small_model

    async def index_paper(
        self,
        paper: PaperIR,
        *,
        collection: str = "default",
        library: dict[str, str] | None = None,
        chunks: ChunkSet | None = None,
    ) -> IndexReport:
        """library：库内论文 paper_id → 标题，用于参考文献互联（不给就用登记表里的论文）。
        chunks：已经切好的结果（离线批量入库时从本地 JSON 读入），不给就现场切分。"""
        collection = collection.strip() or "default"
        skipped: list[str] = []

        # 1. 参考文献
        refs = await self._structure_refs(paper, library, skipped)

        # 2. 切分；正文块记下引用的参考文献
        cs = chunks or await split(self._chunker, paper)
        name = cs.chunker
        if refs:
            index = CitationIndex(refs, detect_style(paper, refs))
            for c in cs.chunks:
                c.collection = collection
                if c.level == Granularity.CHUNK:
                    c.cites = index.find(c.text)
        else:
            for c in cs.chunks:
                c.collection = collection

        # 3. 向量库
        await self._vs.delete_by_paper(paper.paper_id)
        vectors = await self._embedder.embed([c.indexed_text for c in cs.chunks])
        await self._vs.upsert(cs.chunks, vectors)

        # 4. 父块、元素表
        if self._parents is not None:
            await self._parents.delete_by_paper(paper.paper_id, chunker=name)
            await self._parents.upsert(cs.parents, chunker=name)
        elif cs.parents:
            skipped.append("parents")
        if self._elements is not None:
            await self._elements.delete_by_paper(paper.paper_id, chunker=name)
            await self._elements.upsert(cs.elements, chunker=name)
        elif cs.elements:
            skipped.append("elements")

        # 5. 数值行
        n_rows = await self._table_rows(paper, skipped)

        # 6. 引用图
        n_cite = await self._citation_graph(paper, refs, skipped)

        # 7. 论文卡片 + 登记
        await self._register(paper, collection, len(cs.chunks), skipped)

        return IndexReport(
            paper_id=paper.paper_id,
            n_chunks=len(cs.chunks),
            n_table_rows=n_rows,
            n_citations=n_cite,
            n_parents=len(cs.parents),
            n_elements=len(cs.elements),
            n_references=len(refs),
            n_linked=sum(r.linked_paper_id is not None for r in refs),
            chunker=name,
            skipped=skipped,
        )

    async def _structure_refs(
        self, paper: PaperIR, library: dict[str, str] | None, skipped: list[str]
    ) -> list[ReferenceRecord]:
        if self._llm is None or not paper.references:
            # 没有 LLM 时复用参考文献库里已结构化的结果（只给块标 cites，不改写）
            if self._references is not None and paper.references:
                return await self._references.list_by_paper(paper.paper_id)
            if paper.references:
                skipped.append("references")
            return []
        refs = await structure_references(paper, self._llm, model=self._small_model)
        if library is None and self._registry is not None:
            library = {p.paper_id: p.title for p in await self._registry.list()}
        link_library(refs, {**(library or {}), paper.paper_id: paper.title})
        counts = count_contexts(paper, refs)
        for r in refs:
            r.n_contexts = counts.get(r.ref_id, 0)
        if self._references is not None:
            await self._references.delete_by_paper(paper.paper_id)
            await self._references.upsert(refs)
        else:
            skipped.append("references")
        return refs

    async def _table_rows(self, paper: PaperIR, skipped: list[str]) -> int:
        if self._table_store is None:
            return 0
        await self._table_store.delete_by_paper(paper.paper_id)
        if self._table_extractor is None:
            skipped.append("table_rows")
            return 0
        extractor = self._table_extractor
        sem = asyncio.Semaphore(TABLE_CONCURRENCY)

        async def one(block_index: int) -> list[ResultRow]:
            async with sem:
                try:
                    return await extractor.extract(paper.blocks[block_index], paper)
                except Exception:  # noqa: BLE001  单张表失败不影响其他表
                    return []

        tables = [i for i, b in enumerate(paper.blocks) if b.type == "table"]
        rows = [r for got in await asyncio.gather(*(one(i) for i in tables)) for r in got]
        await self._table_store.insert_rows(rows)
        return len(rows)

    async def _citation_graph(
        self, paper: PaperIR, refs: list[ReferenceRecord], skipped: list[str]
    ) -> int:
        g = self._graph_store
        if g is None:
            return 0
        await g.upsert_work(paper.paper_id, title=paper.title, year=paper.year, in_library=True)
        await g.delete_citations_from(paper.paper_id)
        edges: list[Awaitable[None]] = []
        if refs:
            seen: set[str] = set()
            for r in refs:
                dst = work_id(r)
                if dst in seen or dst == paper.paper_id:
                    continue
                seen.add(dst)
                await g.upsert_work(
                    dst,
                    title=r.title,
                    title_norm=r.title_norm,
                    year=r.year,
                    in_library=r.linked_paper_id is not None,
                )
                edges.append(
                    g.add_citation(paper.paper_id, dst, ref_id=r.ref_id, n_contexts=r.n_contexts)
                )
        else:  # 没有 LLM 时退回到解析器给的外部 id
            for ref in paper.references:
                if ref.s2_paper_id:
                    edges.append(g.add_citation(paper.paper_id, ref.s2_paper_id, ref_id=ref.key))
        for e in edges:
            await e
        return len(edges)

    async def _register(
        self, paper: PaperIR, collection: str, n_chunks: int, skipped: list[str]
    ) -> None:
        if self._registry is None:
            return
        meta = PaperMeta(
            paper_id=paper.paper_id,
            title=paper.title,
            collection=collection,
            n_chunks=n_chunks,
            year=paper.year,
        )
        if self._llm is not None:
            try:
                card = await extract_card(paper, self._llm, model=self._small_model)
                meta.aliases, meta.methods = card.aliases, card.methods
                meta.datasets, meta.metrics = card.datasets, card.metrics
            except Exception:  # noqa: BLE001  卡片抽取失败不影响入库
                skipped.append("paper_card")
        else:
            skipped.append("paper_card")
        await self._registry.add(meta)
