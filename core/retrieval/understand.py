"""问题理解（LLM，一次调用）：英文检索查询、题型、点名的论文、子查询。

为什么要拆子查询：对比、方法、综述题一个问题包含多个信息需求，用一个查询检索时，
同时谈到所有关键词的概括段落（摘要、引言、相关工作）分数最高，真正的证据各自只回答
一个子需求、排在后面。按需求拆开分别检索，再轮流取，才能让每个需求都进入预算。

预算控制：每题 1 次 deepseek-chat 调用（中文题原本就要翻译，等于没有增加调用），
输入约 600 token、输出上限约 300 token；超时或解析失败返回 None，调用方退回规则路由。
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Literal

from core.domain import CiteSpec, NumericSlots
from core.ports import LLMClient

logger = logging.getLogger(__name__)

Kind = Literal["fact", "numeric", "location", "method", "comparison", "survey", "citation"]
KINDS: tuple[str, ...] = (
    "fact",
    "numeric",
    "location",
    "method",
    "comparison",
    "survey",
    "citation",
)
MAX_SUB = 4

UNDERSTAND_PROMPT = """\
You analyze a question about research papers before retrieval.
Library papers (short names): {papers}

Return ONLY a JSON object:
{{"kind": one of ["fact","numeric","location","method","comparison","survey","citation"],
 "english_query": "the question as an English search query; keep names and acronyms as is",
 "papers": ["short names from the list that the question explicitly refers to"],
 "sub_queries": [{{"query": "English search query", "paper": "short name or null"}}],
 "cite": {{"source": "short name or null", "target": "short name or null", \
"work": "cited work not in the list, or null"}},
 "slots": {{"method": "", "dataset": "", "metric": "", "conditions": {{"setting": "value"}}}}}}

kind (decide by what the ANSWER needs, not by question words like "how"/"why"):
- fact: one specific point (a setting, choice, procedure, definition, formula, \
or a single stated reason) that one passage of one paper states directly;
- numeric: asks for a number/score/count ("how many" counts as numeric);
- location: asks about a numbered table/figure/equation/section;
- method: explains WHY a method works, needing a chain of reasons across several \
passages (phenomenon -> cause -> consequence -> solution);
- comparison: compares two or more papers/methods;
- survey: overview/evolution across several papers; citation: who cites whom.
Test for fact vs method: if one or two sentences from one paragraph can answer it, it is fact.
sub_queries: only for method/comparison/survey, at most {max_sub}, each covering ONE need:
- comparison: one per (paper, compared aspect);
- method: one per step of the mechanism (phenomenon, cause, consequence, solution);
- survey: one per relevant paper or approach.
Leave [] for other kinds. Write sub-queries as statements likely to appear in the paper text.
cite: only for citation, meaning "source cites target"; e.g. "which papers cite X" -> target X; \
"what does A cite" -> source A; "does A cite B" / "relation between A and B" -> \
source A, target B. \
A cited work that is not in the list goes to work (its title or common name). null for other kinds.
slots: only for numeric, in English as written in paper tables (e.g. "perplexity", "PG19"); \
conditions are settings the number depends on (e.g. {{"rank": "8", "context_length": "32768"}}). \
Use empty strings / {{}} for other kinds.

Question: {question}"""


@dataclass
class SubQuery:
    query: str
    paper: str | None = None  # paper_id


@dataclass
class Understanding:
    kind: Kind
    english_query: str
    papers: list[str] = field(default_factory=list)  # paper_id
    sub_queries: list[SubQuery] = field(default_factory=list)
    cite: CiteSpec | None = None  # 引用题：谁引用谁
    slots: NumericSlots | None = None  # 数值题：方法 / 数据集 / 指标 / 条件
    raw: str = ""


def _extract_json(text: str) -> dict[str, Any] | None:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def parse_understanding(raw: str, name_to_id: dict[str, str]) -> Understanding | None:
    """解析 LLM 输出；论文名（简称或别名，大小写不敏感）映射回 paper_id，未知的丢弃。"""
    data = _extract_json(raw)
    if not data:
        return None
    kind = str(data.get("kind", "")).strip().lower()
    query = str(data.get("english_query", "")).strip()
    if kind not in KINDS or not query:
        return None
    lookup = {k.lower(): v for k, v in name_to_id.items()}

    def pid(name: object) -> str | None:
        return lookup.get(str(name).strip().lower()) if name else None

    papers = [p for p in (pid(n) for n in data.get("papers") or []) if p]
    subs: list[SubQuery] = []
    for item in (data.get("sub_queries") or [])[:MAX_SUB]:
        if isinstance(item, dict) and str(item.get("query", "")).strip():
            subs.append(SubQuery(str(item["query"]).strip(), pid(item.get("paper"))))
    if kind not in ("method", "comparison", "survey"):
        subs = []
    cite: CiteSpec | None = None
    c = data.get("cite")
    if kind == "citation" and isinstance(c, dict):
        work = str(c.get("work") or "").strip()
        cite = CiteSpec(
            source=pid(c.get("source")),
            target=pid(c.get("target")),
            work=work if work.lower() not in ("", "null", "none") else None,
        )
        # 工作名其实是库内论文的名字：当作 target
        if cite.work and pid(cite.work) and not cite.target:
            cite.target, cite.work = pid(cite.work), None
    slots: NumericSlots | None = None
    sl = data.get("slots")
    if kind == "numeric" and isinstance(sl, dict):
        conds = sl.get("conditions") if isinstance(sl.get("conditions"), dict) else {}
        slots = NumericSlots(
            method=str(sl.get("method") or "").strip(),
            dataset=str(sl.get("dataset") or "").strip(),
            metric=str(sl.get("metric") or "").strip(),
            conditions={str(k): str(v) for k, v in (conds or {}).items() if str(v).strip()},
        )
    return Understanding(
        kind=kind,  # type: ignore[arg-type]
        english_query=query,
        papers=list(dict.fromkeys(papers)),
        sub_queries=subs,
        cite=cite,
        slots=slots,
        raw=raw,
    )


async def understand(
    question: str,
    llm: LLMClient,
    shorts: list[str],
    name_to_id: dict[str, str],
    *,
    model: str | None = None,
    wait_s: float = 20.0,
) -> Understanding | None:
    """shorts：提示词里列出的论文简称；name_to_id：简称和别名 → paper_id。"""
    prompt = UNDERSTAND_PROMPT.format(
        papers=", ".join(sorted(shorts)), max_sub=MAX_SUB, question=question
    )
    try:
        raw = await asyncio.wait_for(
            llm.complete(prompt, model=model, temperature=0), timeout=wait_s
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("问题理解调用失败，退回规则路由：%s", exc)
        return None
    u = parse_understanding(raw, name_to_id)
    if u is None:
        logger.warning("问题理解输出无法解析，退回规则路由：%s", raw[:200])
    return u
