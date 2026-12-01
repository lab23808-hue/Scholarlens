"""真实引用图 adapter：Neo4j。实现 core.ports.GraphStore。

节点 (:Work {id, title, title_norm, year, in_library})，库内论文 id = paper_id，库外文献 id 见
core.index.references.work_id；边 (:Work)-[:CITES {ref_id, n_contexts}]->(:Work)。

⚠️ 需运行中的 Neo4j（deploy/docker-compose.yml），无法在沙箱里联调。
"""

from __future__ import annotations

from typing import Any

from core.config import settings


class Neo4jGraphStore:
    def __init__(
        self, uri: str | None = None, user: str | None = None, password: str | None = None
    ) -> None:
        self._uri = uri or settings.neo4j_uri
        self._user = user or settings.neo4j_user
        self._password = password or settings.neo4j_password
        self._driver: Any = None

    def _ensure(self) -> Any:
        if self._driver is None:
            from neo4j import AsyncGraphDatabase

            self._driver = AsyncGraphDatabase.driver(self._uri, auth=(self._user, self._password))
        return self._driver

    async def init(self) -> None:
        async with self._ensure().session() as s:
            await s.run(
                "CREATE CONSTRAINT work_id IF NOT EXISTS FOR (w:Work) REQUIRE w.id IS UNIQUE"
            )

    async def upsert_work(
        self,
        work_id: str,
        *,
        title: str = "",
        title_norm: str = "",
        year: int | None = None,
        in_library: bool = True,
    ) -> None:
        # 库内论文一旦标为 in_library 就不会被库外文献的写入覆盖回 false
        async with self._ensure().session() as s:
            await s.run(
                "MERGE (w:Work {id: $id}) "
                "SET w.title = CASE WHEN $title <> '' THEN $title ELSE coalesce(w.title, '') END, "
                "w.title_norm = CASE WHEN $tn <> '' THEN $tn ELSE coalesce(w.title_norm, '') END, "
                "w.year = coalesce($year, w.year), "
                "w.in_library = coalesce(w.in_library, false) OR $lib",
                id=work_id,
                title=title,
                tn=title_norm,
                year=year,
                lib=in_library,
            )

    async def add_citation(
        self, src_paper_id: str, dst_paper_id: str, *, ref_id: str = "", n_contexts: int = 0
    ) -> None:
        async with self._ensure().session() as s:
            await s.run(
                "MERGE (a:Work {id: $src}) ON CREATE SET a.in_library = true "
                "MERGE (b:Work {id: $dst}) ON CREATE SET b.in_library = true "
                "MERGE (a)-[r:CITES]->(b) SET r.ref_id = $ref_id, r.n_contexts = $n",
                src=src_paper_id,
                dst=dst_paper_id,
                ref_id=ref_id,
                n=n_contexts,
            )

    async def delete_citations_from(self, src_paper_id: str) -> None:
        async with self._ensure().session() as s:
            await s.run("MATCH (:Work {id: $src})-[r:CITES]->() DELETE r", src=src_paper_id)

    async def expand(self, seed_papers: list[str], hops: int) -> list[str]:
        # 沿引用/被引任意方向扩展 hops 跳，只返回库内论文，排除种子本身
        query = (
            f"MATCH (p:Work)-[:CITES*1..{int(hops)}]-(n:Work) "
            "WHERE p.id IN $seeds AND NOT n.id IN $seeds AND n.in_library "
            "RETURN DISTINCT n.id AS id"
        )
        async with self._ensure().session() as s:
            res = await s.run(query, seeds=seed_papers)
            return sorted([r["id"] async for r in res])

    async def close(self) -> None:
        if self._driver is not None:
            await self._driver.close()
