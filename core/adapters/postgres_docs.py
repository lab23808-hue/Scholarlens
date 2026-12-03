"""Postgres 文档存储：父块、元素表、参考文献、论文登记。

实现 core.ports 的 ParentStore / ElementStore / ReferenceStore，以及 core.index.registry 的
PaperRegistry。表结构见 _DDL；列表类字段存 JSONB。父块和元素依赖切分方式，按 chunker 区分，
同一篇论文可以同时存 v1、v2 两份（消融对比用）。

Windows 上 psycopg 的异步模式需要 SelectorEventLoop（asyncio.run(..., loop_factory=...)）。
"""

from __future__ import annotations

import builtins
import json
from typing import Any

from core.config import settings
from core.domain import ElementRecord, ParentBlock, ReferenceRecord, label_text
from core.index.references import norm_title
from core.index.registry import PaperMeta
from core.ingest.schema import BBox

_DDL = """
CREATE EXTENSION IF NOT EXISTS pg_trgm;

CREATE TABLE IF NOT EXISTS papers (
    paper_id   TEXT PRIMARY KEY,
    title      TEXT NOT NULL,
    year       INT,
    collection TEXT NOT NULL DEFAULT 'default',
    n_chunks   INT NOT NULL DEFAULT 0,
    aliases    JSONB NOT NULL DEFAULT '[]',
    methods    JSONB NOT NULL DEFAULT '[]',
    datasets   JSONB NOT NULL DEFAULT '[]',
    metrics    JSONB NOT NULL DEFAULT '[]',
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS papers_collection ON papers (collection);

CREATE TABLE IF NOT EXISTS parent_blocks (
    chunker      TEXT NOT NULL,
    id           TEXT NOT NULL,
    paper_id     TEXT NOT NULL,
    section_path JSONB NOT NULL DEFAULT '[]',
    text         TEXT NOT NULL,
    child_ids    JSONB NOT NULL DEFAULT '[]',
    block_ids    JSONB NOT NULL DEFAULT '[]',
    tokens       INT NOT NULL DEFAULT 0,
    PRIMARY KEY (chunker, id)
);
CREATE INDEX IF NOT EXISTS parent_blocks_paper ON parent_blocks (chunker, paper_id);

CREATE TABLE IF NOT EXISTS paper_elements (
    chunker           TEXT NOT NULL,
    block_id          TEXT NOT NULL,
    paper_id          TEXT NOT NULL,
    kind              TEXT NOT NULL,
    label             TEXT,
    label_no          INT,
    section_path      JSONB NOT NULL DEFAULT '[]',
    parent_id         TEXT,
    bboxes            JSONB NOT NULL DEFAULT '[]',
    caption           TEXT NOT NULL DEFAULT '',
    sub_captions      JSONB NOT NULL DEFAULT '[]',
    markdown          TEXT NOT NULL DEFAULT '',
    html              TEXT NOT NULL DEFAULT '',
    latex             TEXT NOT NULL DEFAULT '',
    img_paths         JSONB NOT NULL DEFAULT '[]',
    mention_chunk_ids JSONB NOT NULL DEFAULT '[]',
    text              TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (chunker, block_id)
);
CREATE INDEX IF NOT EXISTS paper_elements_label
    ON paper_elements (chunker, paper_id, kind, label_no);

CREATE TABLE IF NOT EXISTS paper_references (
    ref_id          TEXT PRIMARY KEY,
    paper_id        TEXT NOT NULL,
    idx             INT NOT NULL,
    raw             TEXT NOT NULL,
    authors         JSONB NOT NULL DEFAULT '[]',
    first_author    TEXT NOT NULL DEFAULT '',
    year            INT,
    year_suffix     TEXT NOT NULL DEFAULT '',
    title           TEXT NOT NULL DEFAULT '',
    title_norm      TEXT NOT NULL DEFAULT '',
    arxiv_id        TEXT NOT NULL DEFAULT '',
    doi             TEXT NOT NULL DEFAULT '',
    linked_paper_id TEXT,
    n_contexts      INT NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS paper_references_paper ON paper_references (paper_id);
CREATE INDEX IF NOT EXISTS paper_references_linked ON paper_references (linked_paper_id);
CREATE INDEX IF NOT EXISTS paper_references_title_trgm
    ON paper_references USING gin (title_norm gin_trgm_ops);
"""

_ENGINES: dict[str, Any] = {}


def _engine(dsn: str) -> Any:
    if dsn not in _ENGINES:
        from sqlalchemy.ext.asyncio import create_async_engine

        _ENGINES[dsn] = create_async_engine(dsn)
    return _ENGINES[dsn]


async def init_doc_tables(dsn: str | None = None) -> None:
    """建表（幂等）。"""
    from sqlalchemy import text

    async with _engine(dsn or settings.postgres_dsn).begin() as conn:
        for stmt in (s.strip() for s in _DDL.split(";")):
            if stmt:
                await conn.execute(text(stmt))


def _j(v: Any) -> str:
    return json.dumps(v, ensure_ascii=False)


def _load(v: Any) -> Any:
    return json.loads(v) if isinstance(v, str) else v


class _PgStore:
    def __init__(self, dsn: str | None = None) -> None:
        self._dsn = dsn or settings.postgres_dsn

    async def _exec(self, sql: str, params: Any = None) -> None:
        from sqlalchemy import text

        async with _engine(self._dsn).begin() as conn:
            await conn.execute(text(sql), params or {})

    async def _rows(self, sql: str, params: dict[str, Any]) -> builtins.list[Any]:
        from sqlalchemy import text

        async with _engine(self._dsn).connect() as conn:
            return list((await conn.execute(text(sql), params)).mappings())


class PostgresParentStore(_PgStore):
    async def upsert(self, parents: builtins.list[ParentBlock], *, chunker: str) -> None:
        if not parents:
            return
        await self._exec(
            "INSERT INTO parent_blocks "
            "(chunker,id,paper_id,section_path,text,child_ids,block_ids,tokens) "
            "VALUES (:chunker,:id,:paper_id,CAST(:section_path AS JSONB),:text,"
            "CAST(:child_ids AS JSONB),CAST(:block_ids AS JSONB),:tokens) "
            "ON CONFLICT (chunker,id) DO UPDATE SET paper_id=EXCLUDED.paper_id,"
            "section_path=EXCLUDED.section_path,text=EXCLUDED.text,child_ids=EXCLUDED.child_ids,"
            "block_ids=EXCLUDED.block_ids,tokens=EXCLUDED.tokens",
            [
                {
                    "chunker": chunker,
                    "id": p.id,
                    "paper_id": p.paper_id,
                    "section_path": _j(p.section_path),
                    "text": p.text,
                    "child_ids": _j(p.child_ids),
                    "block_ids": _j(p.block_ids),
                    "tokens": p.tokens,
                }
                for p in parents
            ],
        )

    async def delete_by_paper(self, paper_id: str, *, chunker: str) -> None:
        await self._exec(
            "DELETE FROM parent_blocks WHERE chunker=:c AND paper_id=:p",
            {"c": chunker, "p": paper_id},
        )

    async def get(self, ids: builtins.list[str], *, chunker: str) -> builtins.list[ParentBlock]:
        if not ids:
            return []
        rows = await self._rows(
            "SELECT * FROM parent_blocks WHERE chunker=:c AND id = ANY(:ids)",
            {"c": chunker, "ids": ids},
        )
        by_id = {
            r["id"]: ParentBlock(
                id=r["id"],
                paper_id=r["paper_id"],
                section_path=_load(r["section_path"]),
                text=r["text"],
                child_ids=_load(r["child_ids"]),
                block_ids=_load(r["block_ids"]),
                tokens=r["tokens"],
            )
            for r in rows
        }
        return [by_id[i] for i in ids if i in by_id]


_ELEMENT_COLS = (
    "block_id,paper_id,kind,label,label_no,section_path,parent_id,bboxes,caption,sub_captions,"
    "markdown,html,latex,img_paths,mention_chunk_ids,text"
)
_ELEMENT_JSON = {"section_path", "bboxes", "sub_captions", "img_paths", "mention_chunk_ids"}


def _element(r: Any) -> ElementRecord:
    return ElementRecord(
        block_id=r["block_id"],
        paper_id=r["paper_id"],
        kind=r["kind"],
        label=r["label"],
        label_no=r["label_no"],
        section_path=_load(r["section_path"]),
        parent_id=r["parent_id"],
        bboxes=[BBox(**b) for b in _load(r["bboxes"])],
        caption=r["caption"],
        sub_captions=_load(r["sub_captions"]),
        markdown=r["markdown"],
        html=r["html"],
        latex=r["latex"],
        img_paths=_load(r["img_paths"]),
        mention_chunk_ids=_load(r["mention_chunk_ids"]),
        text=r["text"],
    )


class PostgresElementStore(_PgStore):
    async def upsert(self, elements: builtins.list[ElementRecord], *, chunker: str) -> None:
        if not elements:
            return
        cols = _ELEMENT_COLS.split(",")
        values = ",".join(f"CAST(:{c} AS JSONB)" if c in _ELEMENT_JSON else f":{c}" for c in cols)
        updates = ",".join(f"{c}=EXCLUDED.{c}" for c in cols if c != "block_id")
        params = []
        for e in elements:
            d = e.model_dump()
            row = {c: (_j(d[c]) if c in _ELEMENT_JSON else d[c]) for c in cols}
            row["chunker"] = chunker
            params.append(row)
        await self._exec(
            f"INSERT INTO paper_elements (chunker,{_ELEMENT_COLS}) VALUES (:chunker,{values}) "
            f"ON CONFLICT (chunker,block_id) DO UPDATE SET {updates}",
            params,
        )

    async def delete_by_paper(self, paper_id: str, *, chunker: str) -> None:
        await self._exec(
            "DELETE FROM paper_elements WHERE chunker=:c AND paper_id=:p",
            {"c": chunker, "p": paper_id},
        )

    async def get(
        self, block_ids: builtins.list[str], *, chunker: str
    ) -> builtins.list[ElementRecord]:
        if not block_ids:
            return []
        rows = await self._rows(
            "SELECT * FROM paper_elements WHERE chunker=:c AND block_id = ANY(:ids)",
            {"c": chunker, "ids": block_ids},
        )
        by_id = {r["block_id"]: _element(r) for r in rows}
        return [by_id[b] for b in block_ids if b in by_id]

    async def find(
        self, paper_ids: builtins.list[str], kind: str, label_no: int, *, chunker: str
    ) -> builtins.list[ElementRecord]:
        # 第 3、4 天入库的元素没有写 label_no，按编号文本（Table 2 / Figure 1 / Eq. 4）兜底
        rows = await self._rows(
            "SELECT * FROM paper_elements WHERE chunker=:c AND paper_id = ANY(:p) "
            "AND kind=:k AND (label_no=:n OR label=:l) ORDER BY paper_id",
            {
                "c": chunker,
                "p": paper_ids,
                "k": kind,
                "n": label_no,
                "l": label_text(kind, label_no),
            },
        )
        return [_element(r) for r in rows]


_REF_COLS = (
    "ref_id,paper_id,idx,raw,authors,first_author,year,year_suffix,title,title_norm,"
    "arxiv_id,doi,linked_paper_id,n_contexts"
)


class PostgresReferenceStore(_PgStore):
    async def upsert(self, refs: builtins.list[ReferenceRecord]) -> None:
        if not refs:
            return
        cols = _REF_COLS.split(",")
        values = ",".join("CAST(:authors AS JSONB)" if c == "authors" else f":{c}" for c in cols)
        updates = ",".join(f"{c}=EXCLUDED.{c}" for c in cols if c != "ref_id")
        params = []
        for r in refs:
            d = r.model_dump()
            d["authors"] = _j(d["authors"])
            params.append({c: d[c] for c in cols})
        await self._exec(
            f"INSERT INTO paper_references ({_REF_COLS}) VALUES ({values}) "
            f"ON CONFLICT (ref_id) DO UPDATE SET {updates}",
            params,
        )

    async def delete_by_paper(self, paper_id: str) -> None:
        await self._exec("DELETE FROM paper_references WHERE paper_id=:p", {"p": paper_id})

    async def list_by_paper(self, paper_id: str) -> builtins.list[ReferenceRecord]:
        return await self._refs(
            "SELECT * FROM paper_references WHERE paper_id=:p ORDER BY idx", {"p": paper_id}
        )

    async def cited_by(self, paper_ids: builtins.list[str]) -> builtins.list[ReferenceRecord]:
        if not paper_ids:
            return []
        return await self._refs(
            "SELECT * FROM paper_references WHERE linked_paper_id = ANY(:ids) "
            "ORDER BY paper_id, idx",
            {"ids": paper_ids},
        )

    async def match_titles(self, text: str, limit: int = 20) -> builtins.list[ReferenceRecord]:
        """问题里的工作名（如 Transformer-XL）按词相似度匹配规范化标题。

        只留得分最高的那一档（与最高分差 ≤ 0.05，且最高分 ≥ 0.6）：短名字里的常见词
        （transformer）会让大量标题拿到 0.7–0.8，不能按固定阈值放进来。
        """
        q = norm_title(text)
        if not q:
            return []
        return await self._refs(
            "SELECT * FROM ("
            "  SELECT *, word_similarity(:q, title_norm) AS s,"
            "         max(word_similarity(:q, title_norm)) OVER () AS best"
            "  FROM paper_references"
            "  WHERE title_norm <> '' AND word_similarity(:q, title_norm) >= 0.6"
            ") t WHERE s >= best - 0.05 ORDER BY s DESC, paper_id, idx LIMIT :n",
            {"q": q, "n": limit},
        )

    async def _refs(self, sql: str, params: dict[str, Any]) -> builtins.list[ReferenceRecord]:
        out = []
        for r in await self._rows(sql, params):
            d = {k: v for k, v in dict(r).items() if k not in ("s", "best")}
            d["authors"] = _load(d["authors"])
            out.append(ReferenceRecord(**d))
        return out


_CARD = ("aliases", "methods", "datasets", "metrics")


class PostgresPaperRegistry(_PgStore):
    async def add(self, meta: PaperMeta) -> None:
        await self._exec(
            "INSERT INTO papers "
            "(paper_id,title,year,collection,n_chunks,aliases,methods,datasets,metrics) "
            "VALUES (:paper_id,:title,:year,:collection,:n_chunks,CAST(:aliases AS JSONB),"
            "CAST(:methods AS JSONB),CAST(:datasets AS JSONB),CAST(:metrics AS JSONB)) "
            "ON CONFLICT (paper_id) DO UPDATE SET title=EXCLUDED.title,year=EXCLUDED.year,"
            "collection=EXCLUDED.collection,n_chunks=EXCLUDED.n_chunks,aliases=EXCLUDED.aliases,"
            "methods=EXCLUDED.methods,datasets=EXCLUDED.datasets,metrics=EXCLUDED.metrics,"
            "updated_at=now()",
            {
                "paper_id": meta.paper_id,
                "title": meta.title,
                "year": meta.year,
                "collection": meta.collection,
                "n_chunks": meta.n_chunks,
                **{k: _j(getattr(meta, k)) for k in _CARD},
            },
        )

    @staticmethod
    def _meta(r: Any) -> PaperMeta:
        return PaperMeta(
            paper_id=r["paper_id"],
            title=r["title"],
            collection=r["collection"],
            n_chunks=r["n_chunks"],
            year=r["year"],
            **{k: _load(r[k]) for k in _CARD},
        )

    async def list(self, collection: str | None = None) -> builtins.list[PaperMeta]:
        sql = (
            "SELECT * FROM papers"
            + (" WHERE collection=:c" if collection else "")
            + " ORDER BY title"
        )
        return [self._meta(r) for r in await self._rows(sql, {"c": collection})]

    async def collections(self) -> builtins.list[tuple[str, int]]:
        rows = await self._rows(
            "SELECT collection, count(*) AS n FROM papers GROUP BY collection ORDER BY collection",
            {},
        )
        return [(r["collection"], r["n"]) for r in rows]

    async def get(self, paper_id: str) -> PaperMeta | None:
        rows = await self._rows("SELECT * FROM papers WHERE paper_id=:p", {"p": paper_id})
        return self._meta(rows[0]) if rows else None
