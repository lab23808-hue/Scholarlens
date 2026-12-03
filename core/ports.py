"""Ports：所有外部系统的抽象接口（六边形架构的「端口」）。

业务逻辑只依赖这些 Protocol，不依赖具体实现。每个 port 都有：
- 一个真实 adapter（core/adapters/，接 Qdrant / Neo4j / LiteLLM / MinerU …）
- 一个内存 fake（core/adapters/fakes.py，用于单测和本地快速起步）

更换后端 = 换一个 adapter，业务代码零改动。
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel

from core.domain import (
    Chunk,
    ElementRecord,
    Evidence,
    NumericSlots,
    ParentBlock,
    Query,
    ReferenceRecord,
)
from core.ingest.schema import PaperIR, ResultRow


class EmbedResult(Protocol):
    dense: list[float]
    sparse: dict[int, float]


@runtime_checkable
class Embedder(Protocol):
    """文本向量化。BGE-M3 一次前向同时给出 dense 与 sparse。"""

    async def embed(self, texts: list[str]) -> list[tuple[list[float], dict[int, float]]]:
        """返回每条文本的 (dense_vec, sparse_vec)。"""
        ...


@runtime_checkable
class VectorStore(Protocol):
    """向量库（Qdrant）。payload filter 在召回阶段下推。"""

    async def upsert(
        self, chunks: list[Chunk], vectors: list[tuple[list[float], dict[int, float]]]
    ) -> None: ...

    async def search_dense(
        self, vec: list[float], filters: dict[str, Any], limit: int
    ) -> list[Evidence]: ...

    async def search_sparse(
        self, vec: dict[int, float], filters: dict[str, Any], limit: int
    ) -> list[Evidence]: ...

    async def delete_by_paper(self, paper_id: str) -> None:
        """重新入库前删掉这篇论文的旧块（块数变少时，旧 id 不会被覆盖）。"""
        ...


@runtime_checkable
class ChunkFetcher(Protocol):
    """按 chunk_id 取回切块（向量库实现）。检索流水线的提及扩展用。"""

    async def fetch(self, chunk_ids: list[str]) -> list[Evidence]: ...


@runtime_checkable
class Reranker(Protocol):
    """Cross-Encoder 精排（bge-reranker-v2-m3）。"""

    async def rerank(
        self, query: str, candidates: list[Evidence], top_k: int
    ) -> list[Evidence]: ...


@runtime_checkable
class GraphStore(Protocol):
    """引用图（Neo4j）。节点是作品 Work（库内论文和库外文献都是），边是 CITES。"""

    async def upsert_work(
        self,
        work_id: str,
        *,
        title: str = "",
        title_norm: str = "",
        year: int | None = None,
        in_library: bool = True,
    ) -> None: ...

    async def add_citation(
        self, src_paper_id: str, dst_paper_id: str, *, ref_id: str = "", n_contexts: int = 0
    ) -> None: ...

    async def delete_citations_from(self, src_paper_id: str) -> None:
        """重新入库前清掉这篇论文发出的引用边。"""
        ...

    async def expand(self, seed_papers: list[str], hops: int) -> list[str]:
        """从种子论文沿引用/被引关系扩展，只返回库内论文的 paper_id。"""
        ...


@runtime_checkable
class LLMClient(Protocol):
    """LLM 网关（LiteLLM）。失败 fallback 由 adapter 内部处理。"""

    async def complete(
        self,
        prompt: str,
        *,
        model: str | None = None,
        system: str | None = None,
        temperature: float | None = None,
    ) -> str: ...

    def stream(
        self, prompt: str, *, model: str | None = None, system: str | None = None
    ) -> AsyncIterator[str]:
        """异步产出 token。"""
        ...

    async def structured[T: BaseModel](
        self, prompt: str, schema: type[T], *, model: str | None = None
    ) -> T:
        """约束 JSON 输出并解析为 Pydantic 模型。"""
        ...


@runtime_checkable
class NLIModel(Protocol):
    """自然语言推理（DeBERTa-NLI），判断 P(前提蕴含假设)。"""

    async def entailment(self, pairs: list[tuple[str, str]]) -> list[float]:
        """每对 (premise, hypothesis) 返回蕴含概率。"""
        ...


@runtime_checkable
class Parser(Protocol):
    """PDF 解析器（MinerU + GROBID），输出归一化的 PaperIR。"""

    async def parse(self, pdf_bytes: bytes, *, source_hint: str | None = None) -> PaperIR: ...


@runtime_checkable
class TableStore(Protocol):
    """实验结果表格的结构化存储（Postgres）。"""

    async def insert_rows(self, rows: list[ResultRow]) -> None: ...

    async def delete_by_paper(self, paper_id: str) -> None: ...

    async def query(self, q: Query) -> list[Evidence]:
        """数值类问题路由到这里做结构化查询。"""
        ...

    async def search(
        self, slots: NumericSlots, paper_ids: list[str] | None, limit: int = 20
    ) -> list[tuple[ResultRow, float]]:
        """按槽位模糊匹配数值行（方法 / 数据集 / 指标相似度之和 + 条件命中加分），分高在前。"""
        ...


@runtime_checkable
class BlobStore(Protocol):
    """对象存储（MinIO），存 PDF 原件与解析产物。"""

    async def put(self, key: str, data: bytes) -> None: ...

    async def get(self, key: str) -> bytes: ...

    async def exists(self, key: str) -> bool: ...


@runtime_checkable
class ParentStore(Protocol):
    """父块存储（Postgres）。按切分器版本区分，命中子块后按 parent_id 取回。"""

    async def upsert(self, parents: list[ParentBlock], *, chunker: str) -> None: ...

    async def delete_by_paper(self, paper_id: str, *, chunker: str) -> None: ...

    async def get(self, ids: list[str], *, chunker: str) -> list[ParentBlock]: ...


@runtime_checkable
class ElementStore(Protocol):
    """元素表（Postgres）：图、表、编号公式的完整内容。编号直取和挂附件都查这里。"""

    async def upsert(self, elements: list[ElementRecord], *, chunker: str) -> None: ...

    async def delete_by_paper(self, paper_id: str, *, chunker: str) -> None: ...

    async def get(self, block_ids: list[str], *, chunker: str) -> list[ElementRecord]: ...

    async def find(
        self, paper_ids: list[str], kind: str, label_no: int, *, chunker: str
    ) -> list[ElementRecord]:
        """按 论文范围 + 类型 + 编号 直取（「YaRN 的表 2」）。"""
        ...


@runtime_checkable
class ReferenceStore(Protocol):
    """结构化参考文献（Postgres paper_references）。"""

    async def upsert(self, refs: list[ReferenceRecord]) -> None: ...

    async def delete_by_paper(self, paper_id: str) -> None: ...

    async def list_by_paper(self, paper_id: str) -> list[ReferenceRecord]: ...

    async def cited_by(self, paper_ids: list[str]) -> list[ReferenceRecord]:
        """库内哪些参考文献条目链接到这些论文（即谁引用了它们）。"""
        ...

    async def match_titles(self, text: str, limit: int = 20) -> list[ReferenceRecord]:
        """按标题相似度找参考文献条目（库外工作用），相似度高在前。"""
        ...
