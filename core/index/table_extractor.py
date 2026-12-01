"""实验结果表格 → 数值行 (method, dataset, metric, value, conditions)（PRD 第 08 章）。

用 LLM 做结构化抽取（输入 Markdown 表，比 HTML 省 token 也更好读），再做方法名归一化
与数值校验（数值必须在原表中出现）。conditions 记下数值依赖的设置（评测长度等）。
"""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from core.index.elements import table_markdown
from core.ingest.schema import Block, PaperIR, Provenance, ResultRow
from core.ports import LLMClient

MAX_ROWS = 60

_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


class _Cond(BaseModel):
    key: str
    value: str


class _RawRow(BaseModel):
    method: str
    dataset: str
    metric: str
    value: float
    conditions: list[_Cond] = Field(default_factory=list)


class _RawRows(BaseModel):
    rows: list[_RawRow] = Field(default_factory=list)


def normalize_method(name: str) -> str:
    """去掉括号里的超参并去空白：'YaRN (s=16)' → 'YaRN'。"""
    return re.sub(r"\s*[（(].*?[)）]\s*", "", name).strip()


def value_in_table(value: float, table_html: str) -> bool:
    """数值反幻觉：抽出的 value 必须在原表文本中出现。"""
    present = set(_NUMBER.findall(table_html))
    # 同时匹配 '3.2' 与 '3.20' 这类写法
    return any(abs(float(p) - value) < 1e-9 for p in present)


class TableExtractor:
    def __init__(self, llm: LLMClient, *, model: str | None = None) -> None:
        self._llm = llm
        self._model = model

    async def extract(self, table: Block, paper: PaperIR) -> list[ResultRow]:
        from core.llm.prompts import TABLE_EXTRACT_PROMPT

        raw: _RawRows = await self._llm.structured(
            TABLE_EXTRACT_PROMPT.format(
                caption=table.caption or "",
                section=" / ".join(table.section_path),
                table=table_markdown(table.content, max_rows=MAX_ROWS),
            ),
            _RawRows,
            model=self._model,
        )
        out: list[ResultRow] = []
        for r in raw.rows:
            if not value_in_table(r.value, table.content):
                continue  # 丢弃原表中不存在的数值
            out.append(
                ResultRow(
                    method=normalize_method(r.method),
                    dataset=r.dataset,
                    metric=r.metric,
                    value=r.value,
                    conditions={c.key: c.value for c in r.conditions if c.key and c.value},
                    source=Provenance(
                        paper_id=paper.paper_id, block_id=table.id, bboxes=table.bboxes
                    ),
                )
            )
        return out
