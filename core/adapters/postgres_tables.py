"""真实表格库 adapter：Postgres 存实验结果四元组，支持数值问答检索。

实现 core.ports.TableStore。用 SQLAlchemy 2.0 async。
⚠️ 需运行中的 Postgres，无法在沙箱里联调。
"""

from __future__ import annotations

import json
from typing import Any

from core.config import settings
from core.domain import Evidence, NumericSlots, Query
from core.index.table_extractor import normalize_method
from core.ingest.schema import Provenance, ResultRow

_DDL = """
CREATE TABLE IF NOT EXISTS result_rows (
    id BIGSERIAL PRIMARY KEY,
    method TEXT NOT NULL,
    dataset TEXT NOT NULL,
    metric TEXT NOT NULL,
    value DOUBLE PRECISION NOT NULL,
    paper_id TEXT,
    block_id TEXT
);
ALTER TABLE result_rows ADD COLUMN IF NOT EXISTS element_id TEXT;
ALTER TABLE result_rows ADD COLUMN IF NOT EXISTS conditions JSONB NOT NULL DEFAULT '{}';
CREATE INDEX IF NOT EXISTS result_rows_paper ON result_rows (paper_id);
CREATE EXTENSION IF NOT EXISTS pg_trgm;
CREATE INDEX IF NOT EXISTS result_rows_method_trgm
    ON result_rows USING gin (lower(method) gin_trgm_ops);
CREATE INDEX IF NOT EXISTS result_rows_dataset_trgm
    ON result_rows USING gin (lower(dataset) gin_trgm_ops);
CREATE INDEX IF NOT EXISTS result_rows_metric_trgm
    ON result_rows USING gin (lower(metric) gin_trgm_ops);
"""

# 每个非空槽位平均相似度低于它的行不要
SLOT_MIN = 0.35
METHOD_MIN = 0.5
COND_BONUS = 0.5


def _norm(s: str) -> str:
    return " ".join(s.lower().replace(",", "").split())


def _sim_sql(col: str, param: str) -> str:
    # 两个方向的词相似度取大：槽位短（"lora"）、列长（"llama 2 yarn"）或反过来都能匹配
    return (
        f"GREATEST(similarity(lower({col}), :{param}), word_similarity(:{param}, lower({col})), "
        f"word_similarity(lower({col}), :{param}))"
    )


def condition_bonus(conditions: dict[str, str], wanted: dict[str, str]) -> float:
    """问题里的条件值（如 8、32768、128k）出现在行的条件值里，每个加 COND_BONUS。"""
    values = {_norm(v) for v in conditions.values()}
    return COND_BONUS * sum(1 for v in wanted.values() if v and _norm(v) in values)


class PostgresTableStore:
    def __init__(self, dsn: str | None = None) -> None:
        self._dsn = dsn or settings.postgres_dsn
        self._engine: Any = None

    def _ensure(self) -> Any:
        if self._engine is None:
            from sqlalchemy.ext.asyncio import create_async_engine

            self._engine = create_async_engine(self._dsn)
        return self._engine

    async def init(self) -> None:
        from sqlalchemy import text

        async with self._ensure().begin() as conn:
            for stmt in (x.strip() for x in _DDL.split(";")):
                if stmt:
                    await conn.execute(text(stmt))

    async def insert_rows(self, rows: list[ResultRow]) -> None:
        from sqlalchemy import text

        if not rows:
            return
        async with self._ensure().begin() as conn:
            await conn.execute(
                text(
                    "INSERT INTO result_rows "
                    "(method,dataset,metric,value,paper_id,block_id,element_id,conditions) "
                    "VALUES (:method,:dataset,:metric,:value,:paper_id,:block_id,:block_id,"
                    "CAST(:conditions AS JSONB))"
                ),
                [
                    {
                        "method": r.method,
                        "dataset": r.dataset,
                        "metric": r.metric,
                        "value": r.value,
                        "paper_id": r.source.paper_id if r.source else None,
                        "block_id": r.source.block_id if r.source else None,
                        "conditions": json.dumps(r.conditions, ensure_ascii=False),
                    }
                    for r in rows
                ],
            )

    async def delete_by_paper(self, paper_id: str) -> None:
        from sqlalchemy import text

        async with self._ensure().begin() as conn:
            await conn.execute(
                text("DELETE FROM result_rows WHERE paper_id = :paper_id"),
                {"paper_id": paper_id},
            )

    async def query(self, q: Query) -> list[Evidence]:
        """简单实现：按 method/dataset/metric 的关键词 ILIKE 匹配。

        生产可做更强的 NL→SQL 或结构化槽位抽取；这里给可用基线。
        """
        from sqlalchemy import text

        like = f"%{q.text}%"
        async with self._ensure().connect() as conn:
            res = await conn.execute(
                text(
                    "SELECT method,dataset,metric,value,paper_id,block_id FROM result_rows "
                    "WHERE method ILIKE :q OR dataset ILIKE :q OR metric ILIKE :q LIMIT 50"
                ),
                {"q": like},
            )
            rows = res.fetchall()
        out = []
        for i, r in enumerate(rows):
            out.append(
                Evidence(
                    id=f"table-{i}",
                    text=f"{r.method} on {r.dataset}: {r.metric}={r.value}",
                    score=1.0,
                    provenance=Provenance(
                        paper_id=r.paper_id or "unknown", block_id=r.block_id or "unknown"
                    ),
                )
            )
        return out

    async def search(
        self, slots: NumericSlots, paper_ids: list[str] | None, limit: int = 20
    ) -> list[tuple[ResultRow, float]]:
        """槽位相似度之和打分，取前 100 行，再按条件命中加分后取前 limit 行。"""
        from sqlalchemy import text

        parts: list[str] = []
        params: dict[str, Any] = {}
        for col in ("method", "dataset", "metric"):
            v = getattr(slots, col)
            if v:
                params[col] = _norm(normalize_method(v) if col == "method" else v)
                parts.append(_sim_sql(col, col))
        if not parts:
            return []
        score = " + ".join(parts)
        where = f"({score}) >= :min"
        params["min"] = SLOT_MIN * len(parts)
        if "method" in params:  # 给了方法名就必须对得上，否则数据集、指标相近的别家结果会混进来
            where += f" AND {_sim_sql('method', 'method')} >= :mmin"
            params["mmin"] = METHOD_MIN
        if paper_ids:
            where += " AND paper_id = ANY(:pids)"
            params["pids"] = paper_ids
        sql = (
            "SELECT method,dataset,metric,value,paper_id,block_id,conditions, "
            f"({score}) AS score FROM result_rows WHERE {where} ORDER BY score DESC LIMIT 100"
        )
        async with self._ensure().connect() as conn:
            rows = (await conn.execute(text(sql), params)).fetchall()
        out: list[tuple[ResultRow, float]] = []
        for r in rows:
            cond = r.conditions if isinstance(r.conditions, dict) else json.loads(r.conditions)
            row = ResultRow(
                method=r.method,
                dataset=r.dataset,
                metric=r.metric,
                value=r.value,
                conditions={str(k): str(v) for k, v in cond.items()},
                source=Provenance(
                    paper_id=r.paper_id or "unknown",
                    block_id=r.block_id or "unknown",
                    block_ids=[r.block_id] if r.block_id else [],
                ),
            )
            out.append((row, float(r.score) + condition_bonus(row.conditions, slots.conditions)))
        out.sort(key=lambda x: x[1], reverse=True)
        return out[:limit]
