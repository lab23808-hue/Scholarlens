"""上下文组装（第 8 天，方案 B3 / B4，`eval/docs/第8天方案.md` 第 1、2 节）。

检索结果 → 送进生成模型的证据和 prompt，纯函数：
  1. 阈值拒答：重排第一名 < τ_refuse 且没有结构化命中（编号直取、参考文献、引用段落、
     数值行）→ refused，不调生成模型；
  2. 预算：min(题型预算, 上限 − 系统提示 − 问题 − 回答预留)，token 用注入的计数函数
     （线上、评测按生成模型实际计数；默认估算）；
  3. 按排序装入（父块替换、附件、提及正文的规则与 `pipeline.pack` 相同），每条记状态：
     kept 保留 / merged 并入同一解析块的前一条 / dup 文本被已放入的包含 /
     low_score 重排分数 < τ_keep / over_budget 超预算整条丢 / attach_limit 附件超上限；
     表格超过 30 行只留表头和命中的行（truncated）；
  4. 证据格式 `[e3] 《YaRN》 · p.6`，下一行接正文（章节路径已在子块正文开头）。

快照页见 `snapshot.py`。只依赖 domain、llm.prompts、retrieval.pipeline。
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field

from core.domain import Evidence
from core.llm import prompts
from core.retrieval.pipeline import STRUCTURED_ROLES, PipelineConfig, RetrievalResult, coverage
from core.text.tokens import generation_tokens

TokenCounter = Callable[[str], int]

CONTEXT_CAP = 10000  # 快速问答上下文上限（真实 token；12-04 随预算改真实口径，原 6000 估算）
ANSWER_RESERVE = 1000  # 方案 B4：回答预留
TABLE_MAX_ROWS = 30

_WORD = re.compile(r"[A-Za-z][\w.\-]{2,}|\d+(?:\.\d+)?")


@dataclass
class ContextItem:
    ev: Evidence  # 原始证据（检索结果里的 id）
    status: str  # kept / merged / dup / low_score / over_budget / attach_limit
    tokens: int
    eid: str | None = None  # 保留时的编号；merged 时为并入的那一条
    note: str = ""  # truncated 等补充说明


@dataclass
class ContextPack:
    question: str
    system: str
    prompt: str  # user prompt（含证据）；拒答时为空
    evidence: dict[str, Evidence]  # e0… → 证据（正文已截断 / 合并）
    items: list[ContextItem]
    budget: int  # 本题证据预算
    kind_budget: int  # 题型预算
    cap_budget: int  # 上限公式算出的预算
    used: int  # 证据实际占用（含每条的抬头）
    system_tokens: int
    question_tokens: int
    reserve: int
    cap: int
    refused: bool = False
    refuse_reason: str = ""
    top_score: float = 0.0
    trace: dict[str, object] = field(default_factory=dict)

    @property
    def over_budget(self) -> bool:
        return self.used > self.budget


def header(eid: str, ev: Evidence, titles: dict[str, str]) -> str:
    pid = ev.provenance.paper_id
    head = f"[{eid}] 《{titles.get(pid, pid)}》"
    pages = sorted({b.page for b in ev.provenance.bboxes})
    if pages:
        head += f" · p.{pages[0]}" if len(pages) == 1 else f" · p.{pages[0]}–{pages[-1]}"
    return head


def format_context(evidence: dict[str, Evidence], titles: dict[str, str]) -> str:
    return "\n\n".join(f"{header(eid, ev, titles)}\n{ev.text}" for eid, ev in evidence.items())


def truncate_table(text: str, terms: set[str], max_rows: int = TABLE_MAX_ROWS) -> str | None:
    """Markdown 表格超过 max_rows 行：留表头（含分隔行）和含命中词的行。没超返回 None。"""
    lines = text.split("\n")
    rows = [i for i, ln in enumerate(lines) if ln.lstrip().startswith("|")]
    if len(rows) <= max_rows:
        return None
    head = set(rows[:2])
    hit = [i for i in rows[2:] if terms and any(t in lines[i].lower() for t in terms)]
    keep = head | set(hit[: max_rows - 2])
    out: list[str] = []
    dropped = False
    for i, ln in enumerate(lines):
        if i in rows and i not in keep:
            dropped = True
            continue
        if dropped:
            out.append(f"……（共 {len(rows) - 2} 行，已省略 {len(rows) - len(keep)} 行）")
            dropped = False
        out.append(ln)
    if dropped:
        out.append(f"……（共 {len(rows) - 2} 行，已省略 {len(rows) - len(keep)} 行）")
    return "\n".join(out)


def _terms(result: RetrievalResult) -> set[str]:
    text = " ".join(result.queries.values())
    u = result.understanding
    if u and u.slots:
        s = u.slots
        text += " " + " ".join(
            x for x in (s.method, s.dataset, s.metric, *s.conditions.values()) if x
        )
    return {w.lower() for w in _WORD.findall(text)}


def _norm(t: str) -> str:
    return " ".join(t.split())


def assemble(
    result: RetrievalResult,
    question: str,
    cfg: PipelineConfig,
    *,
    titles: dict[str, str] | None = None,
    count: TokenCounter = generation_tokens,
    cap: int = CONTEXT_CAP,
    reserve: int = ANSWER_RESERVE,
) -> ContextPack:
    titles = titles or {}
    system = prompts.QA_SYSTEM_PROMPT
    sys_t = count(system)
    q_t = count(prompts.QA_PROMPT.format(question=question, evidence=""))
    cap_budget = cap - sys_t - q_t - reserve
    budget = max(0, min(result.budget, cap_budget))
    top = result.top_score
    pack = ContextPack(
        question=question, system=system, prompt="", evidence={}, items=[], budget=budget,
        kind_budget=result.budget, cap_budget=cap_budget, used=0, system_tokens=sys_t,
        question_tokens=q_t, reserve=reserve, cap=cap, top_score=top,
    )  # fmt: skip

    if cfg.refuse_threshold > 0 and not result.structured and top < cfg.refuse_threshold:
        pack.refused = True
        pack.refuse_reason = f"重排第一名 {top:.3f} < τ_refuse {cfg.refuse_threshold:.3f}"
        return pack

    terms = _terms(result)
    kept: list[tuple[str, Evidence]] = []  # (eid, 证据副本)
    by_id: dict[str, str] = {}  # 原 id → eid
    items: list[ContextItem] = []
    n_att = 0
    s = result.route.signals
    strong = s.numeric or s.figure or bool(s.labels)
    use_parent = result.use_parent or (cfg.parent and not cfg.parent_by_kind)

    def cost(eid: str, ev: Evidence) -> int:
        return count(header(eid, ev, titles) + "\n" + ev.text) + 1

    def add(ev: Evidence) -> bool:
        nonlocal n_att
        if ev.id in by_id:
            return False
        if cfg.attach_limit and ev.role == "attachment" and (not strong or n_att >= cfg.attach_max):
            items.append(ContextItem(ev, "attach_limit", count(ev.text)))
            return False
        if (
            cfg.keep_threshold > 0
            and ev.role not in STRUCTURED_ROLES
            and ev.role in ("hit", "parent")
            and ev.score < cfg.keep_threshold
        ):
            items.append(ContextItem(ev, "low_score", count(ev.text)))
            return False
        norm = _norm(ev.text)
        for eid, k in kept:
            if norm and norm in _norm(k.text):
                items.append(ContextItem(ev, "dup", count(ev.text), eid))
                by_id[ev.id] = eid
                return False
        unit = ev.model_copy()
        note = ""
        if unit.kind == "table" or unit.role in ("row_table", "attachment", "label"):
            cut = truncate_table(unit.text, terms)
            if cut is not None:
                unit.text = cut
                note = "truncated"
        # 同一解析块被切成几块：合并到前一条，不另起编号
        if unit.role == "hit" and unit.level == 2:
            for eid, k in kept:
                if k.role == "hit" and k.level == 2 and coverage(k) == coverage(unit):
                    extra = count(unit.text) + 1
                    if pack.used + extra > budget:
                        items.append(ContextItem(ev, "over_budget", extra))
                        return False
                    k.text = f"{k.text}\n{unit.text}"
                    pack.used += extra
                    by_id[ev.id] = eid
                    items.append(ContextItem(ev, "merged", extra, eid))
                    return True
        eid = f"e{len(kept)}"
        t = cost(eid, unit)
        if pack.used + t > budget:
            items.append(ContextItem(ev, "over_budget", t, note=note))
            return False
        unit.id = eid
        kept.append((eid, unit))
        by_id[ev.id] = eid
        pack.used += t
        items.append(ContextItem(ev, "kept", t, eid, note))
        if ev.role == "attachment":
            n_att += 1
        return True

    deferred: list[Evidence] = []
    for ev in result.ranked:
        unit = ev
        if use_parent and ev.parent_id and ev.level == 2 and ev.parent_id in result.parents:
            par = result.parents[ev.parent_id]
            if par.id in by_id:
                continue
            if pack.used + cost(f"e{len(kept)}", par) <= budget:
                par = par.model_copy()
                par.score = ev.score  # 父块沿用命中子块的重排分数（τ_keep 看它）
                unit = par
        if ev.id in by_id or not add(unit):
            continue
        extra: list[Evidence] = []
        if cfg.attachments:
            extra += result.attachments.get(ev.id, [])
        if cfg.reverse_mention:
            extra += result.mention_chunks.get(ev.id, [])
        if strong:
            for a in extra:
                add(a)
        else:
            deferred += extra
    for a in deferred:
        add(a)

    pack.items = items
    pack.evidence = dict(kept)
    pack.prompt = prompts.QA_PROMPT.format(
        question=question, evidence=format_context(pack.evidence, titles)
    )
    pack.trace = {
        "budget": budget,
        "used": pack.used,
        "kept": len(kept),
        "dropped": {
            st: sum(1 for i in items if i.status == st)
            for st in ("dup", "low_score", "over_budget", "attach_limit")
        },
    }
    return pack
