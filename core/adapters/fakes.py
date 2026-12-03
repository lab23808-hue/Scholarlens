"""所有 port 的内存假实现。

目标：行为「足够真实」，让整条检索/问答链路能在单测里端到端跑通，而不需要
Qdrant / Neo4j / GPU / 模型下载。向量用确定性的词袋哈希，相似度可预测可断言。
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import defaultdict
from collections.abc import AsyncIterator
from typing import Any

from pydantic import BaseModel

from core.domain import (
    Chunk,
    ElementRecord,
    Evidence,
    NumericSlots,
    ParentBlock,
    Query,
    ReferenceRecord,
    label_text,
)
from core.ingest.schema import PaperIR, Provenance, ResultRow

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_DIM = 64


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _hash_bucket(token: str, dim: int) -> int:
    return int(hashlib.md5(token.encode()).hexdigest(), 16) % dim


def _dense(text: str, dim: int = _DIM) -> list[float]:
    """确定性词袋向量，L2 归一化。"""
    vec = [0.0] * dim
    for tok in _tokens(text):
        vec[_hash_bucket(tok, dim)] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _sparse(text: str) -> dict[int, float]:
    counts: dict[int, float] = defaultdict(float)
    for tok in _tokens(text):
        counts[_hash_bucket(tok, 1 << 20)] += 1.0
    return dict(counts)


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def _sparse_dot(a: dict[int, float], b: dict[int, float]) -> float:
    small, large = (a, b) if len(a) <= len(b) else (b, a)
    return sum(w * large.get(k, 0.0) for k, w in small.items())


def _match_filters(chunk: Chunk, filters: dict[str, Any]) -> bool:
    """fake 支持 paper_id / paper_ids / exclude_paper_ids / collection / levels / kinds / cites。"""
    if "paper_id" in filters and chunk.paper_id != filters["paper_id"]:
        return False
    if "paper_ids" in filters and chunk.paper_id not in filters["paper_ids"]:
        return False
    if chunk.paper_id in filters.get("exclude_paper_ids", ()):
        return False
    if "collection" in filters and chunk.collection != filters["collection"]:
        return False
    if "levels" in filters and int(chunk.level) not in filters["levels"]:
        return False
    if "kinds" in filters and chunk.kind not in filters["kinds"]:
        return False
    if "cites" in filters and not set(chunk.cites) & set(filters["cites"]):
        return False
    return True


class FakeEmbedder:
    async def embed(self, texts: list[str]) -> list[tuple[list[float], dict[int, float]]]:
        return [(_dense(t), _sparse(t)) for t in texts]


class FakeVectorStore:
    """按 chunk 存向量，dense 用 cosine、sparse 用点积排序。"""

    def __init__(self) -> None:
        self._chunks: dict[str, Chunk] = {}
        self._dense: dict[str, list[float]] = {}
        self._sparse: dict[str, dict[int, float]] = {}

    async def upsert(
        self, chunks: list[Chunk], vectors: list[tuple[list[float], dict[int, float]]]
    ) -> None:
        for chunk, (dvec, svec) in zip(chunks, vectors, strict=True):
            self._chunks[chunk.id] = chunk
            self._dense[chunk.id] = dvec
            self._sparse[chunk.id] = svec

    def _to_evidence(self, cid: str, score: float) -> Evidence:
        c = self._chunks[cid]
        return Evidence(
            id=cid,
            text=c.text,
            score=score,
            provenance=c.provenance,
            section_path=c.section_path,
            level=int(c.level),
            kind=c.kind,
            label=c.label,
            parent_id=c.parent_id,
            mentions=c.mentions,
            elements=c.elements,
            tokens=c.tokens,
        )

    async def fetch(self, chunk_ids: list[str]) -> list[Evidence]:
        return [self._to_evidence(c, 0.0) for c in chunk_ids if c in self._chunks]

    async def delete_by_paper(self, paper_id: str) -> None:
        for cid in [c for c, ch in self._chunks.items() if ch.paper_id == paper_id]:
            self._chunks.pop(cid)
            self._dense.pop(cid)
            self._sparse.pop(cid)

    async def search_dense(
        self, vec: list[float], filters: dict[str, Any], limit: int
    ) -> list[Evidence]:
        scored = [
            (cid, _cosine(vec, dv))
            for cid, dv in self._dense.items()
            if _match_filters(self._chunks[cid], filters)
        ]
        scored.sort(key=lambda kv: kv[1], reverse=True)
        return [self._to_evidence(cid, s) for cid, s in scored[:limit]]

    async def search_sparse(
        self, vec: dict[int, float], filters: dict[str, Any], limit: int
    ) -> list[Evidence]:
        scored = [
            (cid, _sparse_dot(vec, sv))
            for cid, sv in self._sparse.items()
            if _match_filters(self._chunks[cid], filters) and _sparse_dot(vec, sv) > 0
        ]
        scored.sort(key=lambda kv: kv[1], reverse=True)
        return [self._to_evidence(cid, s) for cid, s in scored[:limit]]


class FakeReranker:
    """用 query 与候选的 token Jaccard 相似度重排。"""

    async def rerank(self, query: str, candidates: list[Evidence], top_k: int) -> list[Evidence]:
        q = set(_tokens(query))

        def jaccard(ev: Evidence) -> float:
            t = set(_tokens(ev.text))
            return len(q & t) / len(q | t) if (q | t) else 0.0

        ranked = sorted(candidates, key=jaccard, reverse=True)
        for ev in ranked:
            ev.score = jaccard(ev)
        return ranked[:top_k]


class FakeGraphStore:
    def __init__(self) -> None:
        self._out: dict[str, set[str]] = defaultdict(set)  # 引用
        self._in: dict[str, set[str]] = defaultdict(set)  # 被引
        self.works: dict[str, dict[str, Any]] = {}
        self.edges: dict[tuple[str, str], dict[str, Any]] = {}

    async def upsert_work(
        self,
        work_id: str,
        *,
        title: str = "",
        title_norm: str = "",
        year: int | None = None,
        in_library: bool = True,
    ) -> None:
        self.works[work_id] = {
            "title": title,
            "title_norm": title_norm,
            "year": year,
            "in_library": in_library,
        }

    async def add_citation(
        self, src_paper_id: str, dst_paper_id: str, *, ref_id: str = "", n_contexts: int = 0
    ) -> None:
        self._out[src_paper_id].add(dst_paper_id)
        self._in[dst_paper_id].add(src_paper_id)
        self.edges[(src_paper_id, dst_paper_id)] = {"ref_id": ref_id, "n_contexts": n_contexts}

    async def delete_citations_from(self, src_paper_id: str) -> None:
        for dst in self._out.pop(src_paper_id, set()):
            self._in[dst].discard(src_paper_id)
            self.edges.pop((src_paper_id, dst), None)

    def _in_library(self, work_id: str) -> bool:
        return bool(self.works.get(work_id, {}).get("in_library", True))

    async def expand(self, seed_papers: list[str], hops: int) -> list[str]:
        seen: set[str] = set(seed_papers)
        frontier = set(seed_papers)
        for _ in range(hops):
            nxt: set[str] = set()
            for p in frontier:
                nxt |= self._out[p] | self._in[p]
            nxt -= seen
            seen |= nxt
            frontier = nxt
        return sorted(w for w in seen - set(seed_papers) if self._in_library(w))


class FakeLLM:
    """可脚本化的假 LLM。

    - responses: 按调用顺序返回的文本列表（complete / stream）
    - structured_responses: structured() 按顺序返回的对象
    """

    def __init__(
        self,
        responses: list[str] | None = None,
        structured_responses: list[BaseModel] | None = None,
    ) -> None:
        self._responses = list(responses or [])
        self._structured = list(structured_responses or [])
        self.calls: list[str] = []

    async def complete(
        self,
        prompt: str,
        *,
        model: str | None = None,
        system: str | None = None,
        temperature: float | None = None,
    ) -> str:
        self.calls.append(prompt)
        return self._responses.pop(0) if self._responses else ""

    async def stream(
        self, prompt: str, *, model: str | None = None, system: str | None = None
    ) -> AsyncIterator[str]:
        text = await self.complete(prompt, model=model, system=system)
        for tok in text.split(" "):
            yield tok + " "

    async def structured[T: BaseModel](
        self, prompt: str, schema: type[T], *, model: str | None = None
    ) -> T:
        self.calls.append(prompt)
        if not self._structured:
            # 没有预置时返回该 schema 的空实例（字段都有默认值的 schema 可构造）。
            return schema()
        obj = self._structured.pop(0)
        assert isinstance(obj, schema), f"预置返回 {type(obj)} 与期望 {schema} 不符"
        return obj


class FakeNLI:
    """token 重叠比例近似蕴含概率：假设的词被前提覆盖得越多，概率越高。"""

    async def entailment(self, pairs: list[tuple[str, str]]) -> list[float]:
        probs = []
        for premise, hypothesis in pairs:
            p, h = set(_tokens(premise)), set(_tokens(hypothesis))
            probs.append(len(p & h) / len(h) if h else 0.0)
        return probs


class FakeParser:
    """返回预置的 PaperIR（构造测试数据用）。"""

    def __init__(self, paper: PaperIR) -> None:
        self._paper = paper

    async def parse(self, pdf_bytes: bytes, *, source_hint: str | None = None) -> PaperIR:
        return self._paper


class FakeTableStore:
    def __init__(self) -> None:
        self.rows: list[ResultRow] = []

    async def insert_rows(self, rows: list[ResultRow]) -> None:
        self.rows.extend(rows)

    async def delete_by_paper(self, paper_id: str) -> None:
        self.rows = [r for r in self.rows if (r.source.paper_id if r.source else None) != paper_id]

    async def query(self, q: Query) -> list[Evidence]:
        hits = []
        q_tokens = set(_tokens(q.text))
        for i, r in enumerate(self.rows):
            text = f"{r.method} on {r.dataset}: {r.metric}={r.value}"
            if q_tokens & set(_tokens(text)):
                prov = r.source or None
                hits.append(
                    Evidence(
                        id=f"table-{i}",
                        text=text,
                        score=1.0,
                        provenance=prov or _null_provenance(),
                    )
                )
        return hits

    async def search(
        self, slots: NumericSlots, paper_ids: list[str] | None, limit: int = 20
    ) -> list[tuple[ResultRow, float]]:
        """fake：每个非空槽位与对应字段有共同词得 1 分，条件值命中各加 0.5。"""
        if slots.empty():
            return []
        out: list[tuple[ResultRow, float]] = []
        for r in self.rows:
            if paper_ids and (r.source.paper_id if r.source else None) not in paper_ids:
                continue
            score = sum(
                1.0
                for col in ("method", "dataset", "metric")
                if getattr(slots, col)
                and set(_tokens(getattr(slots, col))) & set(_tokens(getattr(r, col)))
            )
            if not score:
                continue
            vals = {v.lower() for v in r.conditions.values()}
            score += 0.5 * sum(1 for v in slots.conditions.values() if v.lower() in vals)
            out.append((r, score))
        out.sort(key=lambda x: x[1], reverse=True)
        return out[:limit]


class FakeBlobStore:
    def __init__(self) -> None:
        self._store: dict[str, bytes] = {}

    async def put(self, key: str, data: bytes) -> None:
        self._store[key] = data

    async def get(self, key: str) -> bytes:
        return self._store[key]

    async def exists(self, key: str) -> bool:
        return key in self._store

    async def list_keys(self, prefix: str) -> list[str]:
        return sorted(k for k in self._store if k.startswith(prefix))


def _null_provenance() -> Provenance:
    return Provenance(paper_id="unknown", block_id="unknown")


class FakeParentStore:
    def __init__(self) -> None:
        self.items: dict[tuple[str, str], ParentBlock] = {}

    async def upsert(self, parents: list[ParentBlock], *, chunker: str) -> None:
        for p in parents:
            self.items[(chunker, p.id)] = p

    async def delete_by_paper(self, paper_id: str, *, chunker: str) -> None:
        self.items = {
            k: v for k, v in self.items.items() if not (k[0] == chunker and v.paper_id == paper_id)
        }

    async def get(self, ids: list[str], *, chunker: str) -> list[ParentBlock]:
        return [self.items[(chunker, i)] for i in ids if (chunker, i) in self.items]


class FakeElementStore:
    def __init__(self) -> None:
        self.items: dict[tuple[str, str], ElementRecord] = {}

    async def upsert(self, elements: list[ElementRecord], *, chunker: str) -> None:
        for e in elements:
            self.items[(chunker, e.block_id)] = e

    async def delete_by_paper(self, paper_id: str, *, chunker: str) -> None:
        self.items = {
            k: v for k, v in self.items.items() if not (k[0] == chunker and v.paper_id == paper_id)
        }

    async def get(self, block_ids: list[str], *, chunker: str) -> list[ElementRecord]:
        return [self.items[(chunker, b)] for b in block_ids if (chunker, b) in self.items]

    async def find(
        self, paper_ids: list[str], kind: str, label_no: int, *, chunker: str
    ) -> list[ElementRecord]:
        label = label_text(kind, label_no)
        return [
            e
            for (c, _), e in self.items.items()
            if c == chunker
            and e.paper_id in paper_ids
            and e.kind == kind
            and (e.label_no == label_no or e.label == label)
        ]


class FakeReferenceStore:
    def __init__(self) -> None:
        self.items: dict[str, ReferenceRecord] = {}

    async def upsert(self, refs: list[ReferenceRecord]) -> None:
        for r in refs:
            self.items[r.ref_id] = r

    async def delete_by_paper(self, paper_id: str) -> None:
        self.items = {k: v for k, v in self.items.items() if v.paper_id != paper_id}

    async def list_by_paper(self, paper_id: str) -> list[ReferenceRecord]:
        return sorted(
            (r for r in self.items.values() if r.paper_id == paper_id), key=lambda r: r.idx
        )

    async def cited_by(self, paper_ids: list[str]) -> list[ReferenceRecord]:
        return sorted(
            (r for r in self.items.values() if r.linked_paper_id in paper_ids),
            key=lambda r: (r.paper_id, r.idx),
        )

    async def match_titles(self, text: str, limit: int = 20) -> list[ReferenceRecord]:
        """fake：问题工作名的词全部出现在标题里才算。"""
        words = set(_tokens(text))
        hits = [r for r in self.items.values() if words and words <= set(_tokens(r.title))]
        return sorted(hits, key=lambda r: (r.paper_id, r.idx))[:limit]
