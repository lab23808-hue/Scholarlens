"""真实向量库 adapter：Qdrant（dense + sparse 混合 + payload 过滤）。

实现 core.ports.VectorStore。payload 里存 paper_id / collection / level / kind / label /
parent_id / section_path / provenance 等，过滤在召回阶段下推到 Qdrant；常用过滤字段建了
payload 索引。稀疏向量开启 IDF（Modifier.IDF）：文档侧只存词频饱和权重，IDF 由 Qdrant 按
集合统计，不同集合（v1 / v2 切分）各算各的。
⚠️ 需运行中的 Qdrant（deploy/docker-compose.yml），无法在沙箱里联调。
"""

from __future__ import annotations

from typing import Any

from core.config import settings
from core.domain import Chunk, Evidence
from core.ingest.schema import Provenance

_COLLECTION = "scholarlens"
_DENSE = "dense"
_SPARSE = "sparse"
_BATCH = 128
_INDEXED = {
    "paper_id": "keyword",
    "collection": "keyword",
    "level": "integer",
    "kind": "keyword",
    "label": "keyword",
    "parent_id": "keyword",
}


class QdrantVectorStore:
    def __init__(
        self, url: str | None = None, *, collection: str = _COLLECTION, dense_dim: int = 1024
    ) -> None:
        self._url = url or settings.qdrant_url
        self._collection = collection
        self._dense_dim = dense_dim
        self._client: Any = None

    def _ensure(self) -> Any:
        if self._client is None:
            from qdrant_client import AsyncQdrantClient

            self._client = AsyncQdrantClient(url=self._url)
        return self._client

    async def ensure_collection(self) -> None:
        from qdrant_client import models

        client = self._ensure()
        existing = {c.name for c in (await client.get_collections()).collections}
        if self._collection in existing:
            return
        await client.create_collection(
            collection_name=self._collection,
            vectors_config={
                _DENSE: models.VectorParams(size=self._dense_dim, distance=models.Distance.COSINE)
            },
            sparse_vectors_config={
                _SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)
            },
        )
        for field, schema in _INDEXED.items():
            await client.create_payload_index(
                self._collection, field_name=field, field_schema=schema
            )

    async def delete_by_paper(self, paper_id: str) -> None:
        from qdrant_client import models

        await self.ensure_collection()
        await self._ensure().delete(
            collection_name=self._collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="paper_id", match=models.MatchValue(value=paper_id)
                        )
                    ]
                )
            ),
        )

    async def count(self) -> int:
        await self.ensure_collection()
        return int((await self._ensure().count(self._collection)).count)

    async def upsert(
        self, chunks: list[Chunk], vectors: list[tuple[list[float], dict[int, float]]]
    ) -> None:
        from qdrant_client import models

        await self.ensure_collection()
        points = []
        for chunk, (dvec, svec) in zip(chunks, vectors, strict=True):
            points.append(
                models.PointStruct(
                    id=_uuid(chunk.id),
                    vector={
                        _DENSE: dvec,
                        _SPARSE: models.SparseVector(
                            indices=list(svec), values=list(svec.values())
                        ),
                    },
                    payload={
                        "chunk_id": chunk.id,
                        "paper_id": chunk.paper_id,
                        "collection": chunk.collection or "default",
                        "level": int(chunk.level),
                        "kind": chunk.kind,
                        "label": chunk.label,
                        "parent_id": chunk.parent_id,
                        "text": chunk.text,
                        "context_prefix": chunk.context_prefix,
                        "section_path": chunk.section_path,
                        "mentions": chunk.mentions,
                        "elements": chunk.elements,
                        "cites": chunk.cites,
                        "lang": chunk.lang,
                        "tokens": chunk.tokens,
                        "provenance": chunk.provenance.model_dump(),
                    },
                )
            )
        for i in range(0, len(points), _BATCH):
            await self._ensure().upsert(
                collection_name=self._collection, points=points[i : i + _BATCH]
            )

    def _filter(self, filters: dict[str, Any]) -> Any:
        from qdrant_client import models

        conditions: list[Any] = []
        if "paper_id" in filters:
            conditions.append(
                models.FieldCondition(
                    key="paper_id", match=models.MatchValue(value=filters["paper_id"])
                )
            )
        if "paper_ids" in filters:
            conditions.append(
                models.FieldCondition(
                    key="paper_id", match=models.MatchAny(any=filters["paper_ids"])
                )
            )
        if "levels" in filters:
            conditions.append(
                models.FieldCondition(key="level", match=models.MatchAny(any=filters["levels"]))
            )
        if "kinds" in filters:
            conditions.append(
                models.FieldCondition(key="kind", match=models.MatchAny(any=filters["kinds"]))
            )
        if "cites" in filters:  # 正文里引用了这些参考文献条目的切块
            conditions.append(
                models.FieldCondition(key="cites", match=models.MatchAny(any=filters["cites"]))
            )
        if "collection" in filters:
            conditions.append(
                models.FieldCondition(
                    key="collection", match=models.MatchValue(value=filters["collection"])
                )
            )
        must_not: list[Any] = []
        if filters.get("exclude_paper_ids"):  # 第 8 天：拒答阈值标定时构造「库里没有答案」的负例
            must_not.append(
                models.FieldCondition(
                    key="paper_id", match=models.MatchAny(any=filters["exclude_paper_ids"])
                )
            )
        if not conditions and not must_not:
            return None
        return models.Filter(must=conditions or None, must_not=must_not or None)

    def _to_evidence(self, point: Any) -> Evidence:
        p = point.payload
        return Evidence(
            id=p["chunk_id"],
            text=p["text"],
            score=getattr(point, "score", None) or 0.0,
            provenance=Provenance(**p["provenance"]),
            section_path=p.get("section_path", []),
            level=p.get("level"),
            kind=p.get("kind") or "text",
            label=p.get("label"),
            parent_id=p.get("parent_id"),
            mentions=p.get("mentions") or [],
            elements=p.get("elements") or [],
            tokens=p.get("tokens") or 0,
        )

    async def fetch(self, chunk_ids: list[str]) -> list[Evidence]:
        """按 chunk_id 取回切块（提及扩展用），顺序与输入一致，缺失的跳过。"""
        if not chunk_ids:
            return []
        points = await self._ensure().retrieve(
            collection_name=self._collection,
            ids=[_uuid(c) for c in chunk_ids],
            with_payload=True,
        )
        by_id = {p.payload["chunk_id"]: self._to_evidence(p) for p in points}
        return [by_id[c] for c in chunk_ids if c in by_id]

    async def search_dense(
        self, vec: list[float], filters: dict[str, Any], limit: int
    ) -> list[Evidence]:

        res = await self._ensure().query_points(
            collection_name=self._collection,
            query=vec,
            using=_DENSE,
            query_filter=self._filter(filters),
            limit=limit,
            with_payload=True,
        )
        return [self._to_evidence(p) for p in res.points]

    async def search_sparse(
        self, vec: dict[int, float], filters: dict[str, Any], limit: int
    ) -> list[Evidence]:
        from qdrant_client import models

        res = await self._ensure().query_points(
            collection_name=self._collection,
            query=models.SparseVector(indices=list(vec), values=list(vec.values())),
            using=_SPARSE,
            query_filter=self._filter(filters),
            limit=limit,
            with_payload=True,
        )
        return [self._to_evidence(p) for p in res.points]


def _uuid(chunk_id: str) -> str:
    """Qdrant point id 需是 uuid 或 int；用 chunk_id 的确定性 uuid5。"""
    import uuid

    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))
