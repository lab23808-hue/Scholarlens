# ruff: noqa: E501  提示词和题型说明是中文长句，不折行
"""Q1：基于 20 篇的解析结果生成候选题（8 种题型，每种约 5 道，供用户挑 2 道）。

    uv run python -m eval.questions.generate            # 生成（已有结果的题型跳过）
    uv run python -m eval.questions.generate --force    # 全部重新生成

输出：eval/reports/questions/candidates.jsonl（候选题）、candidates.md（挑选清单）。

做法：每种题型由代码挑论文和材料（正文块 / 表格 / 图表公式 / 摘要 / 库内引用关系），
deepseek-chat 出题并给出证据的块 id 和逐字引用；代码核对每条引用确实出现在对应块里，
核对不过的题丢弃。证据锚定到解析块（block_id），不锚定切分块，改切分后标注仍然有效。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from core.ingest.schema import Block, PaperIR
from core.llm.catalog import cheap_id

EVAL = Path(__file__).resolve().parent.parent
CORPUS = EVAL / "corpus"
OUT = EVAL / "reports" / "questions"
MODEL = cheap_id()  # 模型目录的默认小模型
MATERIAL_LIMIT = 30000  # 每次调用给的材料最多多少字符
TEXT_BLOCK_LIMIT = 600
TABLE_ROW_LIMIT = 1800

_TAG = re.compile(r"<[^>]+>")
_ROW_END = re.compile(r"</tr\s*>", re.I)
_CELL_END = re.compile(r"</t[dh]\s*>", re.I)


# --------------------------------------------------------------------------- #
# 材料
# --------------------------------------------------------------------------- #


@dataclass
class Paper:
    pid: str
    short: str
    role: str
    ir: PaperIR


def load_papers() -> dict[str, Paper]:
    out = {}
    for m in json.loads((CORPUS / "manifest.json").read_text("utf-8")):
        ir = PaperIR.model_validate_json(
            (CORPUS / "ir" / f"{m['paper_id']}.json").read_text("utf-8")
        )
        out[m["short"]] = Paper(m["paper_id"], m["short"], m.get("role", ""), ir)
    return out


def table_text(html: str) -> str:
    text = _CELL_END.sub(" | ", _ROW_END.sub("\n", html))
    rows = [" ".join(_TAG.sub(" ", r).split()) for r in text.split("\n")]
    return "\n".join(r for r in rows if r.strip(" |"))


def block_text(b: Block) -> str:
    """块的完整可读文本，核对引用时以它为准。"""
    if b.type == "table":
        return f"{b.caption or ''}\n{table_text(b.content)}".strip()
    if b.type == "figure":
        return " ".join(x for x in (b.caption or "", *b.sub_captions) if x)
    if b.type == "equation":
        return f"{b.label or ''} {b.content}".strip()
    return b.content


class Material:
    """给 LLM 看的材料：每条带短 id（b12 / abstract / ref3），并记下完整文本供核对。"""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.full: dict[str, tuple[str, str, str | None]] = {}  # 短 id → (paper_id, 文本, 元素编号)
        self.size = 0

    def add(self, sid: str, pid: str, head: str, text: str, label: str | None, limit: int) -> bool:
        if sid in self.full:
            return True
        shown = text if len(text) <= limit else text[:limit] + "…"
        line = f"[{sid}] {head}\n{shown}"
        if self.size + len(line) > MATERIAL_LIMIT:
            return False
        self.lines.append(line)
        self.full[sid] = (pid, text, label)
        self.size += len(line)
        return True

    def add_blocks(self, p: Paper, blocks: list[Block], prefix: str = "") -> None:
        for b in blocks:
            sid = prefix + b.id.split(":")[-1]
            where = " > ".join(b.section_path[-2:]) or "（无章节）"
            kind = {"text": "正文", "table": "表格", "figure": "图", "equation": "公式"}[b.type]
            head = f"{kind}{(' ' + b.label) if b.label else ''}｜{p.short}｜{where}"
            limit = TABLE_ROW_LIMIT if b.type == "table" else TEXT_BLOCK_LIMIT
            if not self.add(sid, p.pid, head, block_text(b), b.label, limit):
                break

    def add_abstract(self, p: Paper, prefix: str = "") -> None:
        self.add(
            f"{prefix}abstract", p.pid, f"摘要｜{p.short}｜{p.ir.title}", p.ir.abstract, None, 1500
        )

    def render(self) -> str:
        return "\n\n".join(self.lines)


def body(p: Paper) -> list[Block]:
    return [b for b in p.ir.blocks if b.type == "text"]


def visuals(p: Paper) -> list[Block]:
    return [b for b in p.ir.blocks if b.type in ("table", "figure", "equation") and b.label]


def mentions(p: Paper, label: str) -> list[Block]:
    """正文里提到某个编号的块（"Table 2" / "Figure 1" / "Eq. (4)"）。"""
    kind, _, no = label.partition(" ")
    pat = {"Table": r"Tab(?:le|\.)", "Figure": r"Fig(?:ure|\.)", "Eq.": r"(?:Eq(?:uation|\.)?)"}[
        kind
    ]
    rx = re.compile(rf"{pat}\s*\(?{re.escape(no)}\)?(?!\d)")
    return [b for b in body(p) if rx.search(b.content)][:3]


def citation_edges(papers: dict[str, Paper]) -> list[tuple[str, str, int]]:
    """库内引用关系：(引用方, 被引方, 参考文献序号)，按标题在参考文献条目里出现来判断。"""

    def norm(s: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()

    titles = {k: norm(p.ir.title)[:60] for k, p in papers.items()}
    edges = []
    for a, pa in papers.items():
        for i, ref in enumerate(pa.ir.references):
            raw = norm(ref.raw)
            for b, t in titles.items():
                if b != a and len(t) > 15 and t in raw:
                    edges.append((a, b, i))
    return edges


# --------------------------------------------------------------------------- #
# LLM 出题
# --------------------------------------------------------------------------- #


class Evidence(BaseModel):
    id: str = Field(description="材料里方括号中的 id，如 b12、abstract、ref3、PI:b8")
    quote: str = Field(
        description="从该条材料里逐字复制的连续片段，10–200 字符，不改写、不加省略号"
    )


class Candidate(BaseModel):
    question_zh: str
    question_en: str
    answerable: bool = True
    gold_answer: str = Field(description="简洁的参考答案（中文）")
    key_points: list[str] = Field(description="答案要点 2–4 条（中文）")
    evidence: list[Evidence]
    tests: str = Field(description="这道题考察什么（一句话）")


class _Out(BaseModel):
    candidates: list[Candidate]


_COMMON = """你在为一个学术论文 RAG 系统构建评测题。题目会用来测试系统能否从论文库里检索到正确证据并回答。

总要求：
- 问题要像研究人员真实会问的，不要照抄原文句子，不要在问题里泄露答案；
- 除「不可答」题型外，答案必须能完全由下面的材料支持，不要用外部知识；
- question_zh 是自然的中文问法，question_en 是同一问题的英文版本；论文名、方法名、数据集名保持英文原名；
- evidence：给出支撑答案的材料 id 和逐字引用（从该条材料原样复制连续片段，不要改写、不要省略号、不要跨条拼接）；
- 题目之间不要重复考同一个知识点。

本题型：{type_name}
{type_rule}

请出 {n} 道题。

【材料】
{material}"""

TYPES: dict[str, dict[str, str]] = {
    "fact": {
        "name": "事实",
        "intent": "factoid",
        "rule": "考一个明确的事实（方法的设定、某个设计选择、某个结论），答案在一段正文里就能找到。",
    },
    "numeric": {
        "name": "数值（表格）",
        "intent": "numeric",
        "rule": "考表格里的一个具体数值：问题要指明方法/模型、数据集或设置、指标，使答案唯一。"
        "证据必须引用表格里包含该数值的那一行（逐字复制该行的一段）。gold_answer 写出数值和单位。",
    },
    "location": {
        "name": "指定位置（图、表、公式编号）",
        "intent": "paper_specific",
        "rule": "问题里必须点名论文和编号（如「YaRN 论文的图 1」「PI 论文公式 (4)」「Table 2」），"
        "问它展示/说明了什么或某个符号的含义。证据引用该图表公式本身，以及正文里提到它的句子。",
    },
    "citation": {
        "name": "引用关系",
        "intent": "paper_specific",
        "rule": "考库内论文之间的引用关系：「库里哪些论文引用了 X」「A 是否引用了 B、两者是什么关系」。"
        "下面给出了由参考文献计算出的库内引用关系表（这是确定的事实），以及相关论文的摘要。"
        "证据引用参考文献条目（ref 开头的 id）和摘要。",
    },
    "method": {
        "name": "方法原理",
        "intent": "factoid",
        "rule": "考方法为什么有效、机制是什么（「为什么」「如何」），答案需要综合 2 段以上的正文。",
    },
    "comparison": {
        "name": "对比",
        "intent": "factoid",
        "rule": "对比给出的两篇论文在某个具体方面的异同（训练步数、做法、适用场景、结论等），"
        "两篇论文都必须有证据。材料 id 前缀表示论文（如 PI:b8）。",
    },
    "survey": {
        "name": "综述与演进",
        "intent": "survey",
        "rule": "考多篇论文之间的脉络：某类方法的演进、某个问题的不同解法、整体趋势。"
        "答案至少涉及 3 篇论文，证据引用各篇的摘要。",
    },
    "unanswerable": {
        "name": "不可答",
        "intent": "factoid",
        "rule": "出看起来合理、但材料里没有答案的题：问论文没有报告的数据集/指标/设置，"
        "或问库外论文的细节。answerable 设为 false，gold_answer 写「论文中没有报告……」并说明论文实际做了什么；"
        "evidence 引用能说明「没有报告」的材料（如实验设置、表格表头）。",
    },
}

# 每种题型调用几次、每次用哪些论文、出几道（多出几道供挑选，自检时会丢掉一些）
PLAN: dict[str, list[tuple[list[str], int]]] = {
    "fact": [
        (["PI"], 1),
        (["RoFormer"], 1),
        (["StreamingLLM"], 1),
        (["LostInTheMiddle"], 1),
        (["RingAttention"], 1),
    ],
    "numeric": [
        (["YaRN"], 1),
        (["LongLoRA"], 1),
        (["RULER"], 1),
        (["LongBench"], 1),
        (["ALiBi"], 1),
    ],
    "location": [
        (["YaRN"], 1),
        (["PI"], 1),
        (["LongRoPE"], 1),
        (["RoFormer"], 1),
        (["StreamingLLM"], 1),
    ],
    "method": [
        (["YaRN"], 1),
        (["ALiBi"], 1),
        (["LongLoRA"], 1),
        (["StreamingLLM"], 1),
        (["RAG"], 1),
    ],
    "comparison": [
        (["PI", "YaRN"], 1),
        (["RAG", "CAG"], 1),
        (["LongBench", "RULER"], 1),
        (["LongLoRA", "LongLlama2"], 1),
        (["ALiBi", "RoFormer"], 1),
    ],
    "survey": [([], 5)],
    "citation": [([], 5)],
    "unanswerable": [
        (["LongRoPE"], 1),
        (["CAG"], 1),
        (["RetrievalMeetsLC"], 1),
        (["YaRN"], 1),
        ([], 1),
    ],
}


def build_material(kind: str, names: list[str], papers: dict[str, Paper]) -> Material:
    m = Material()
    core = [p for p in papers.values() if p.role == "core"]
    if kind in ("fact", "method"):
        m.add_blocks(papers[names[0]], body(papers[names[0]]))
    elif kind == "numeric":
        p = papers[names[0]]
        m.add_blocks(p, [b for b in p.ir.blocks if b.type == "table"])
    elif kind == "location":
        p = papers[names[0]]
        for v in visuals(p):
            m.add_blocks(p, [v, *mentions(p, v.label or "")])
    elif kind == "comparison":
        for n in names:
            p = papers[n]
            m.add_abstract(p, prefix=f"{n}:")
            m.add_blocks(p, body(p)[:22], prefix=f"{n}:")
    elif kind == "survey":
        for p in core:
            m.add_abstract(p, prefix=f"{p.short}:")
    elif kind == "citation":
        edges = citation_edges(papers)
        table = "\n".join(f"- {a} 引用了 {b}（{a}:ref{i}）" for a, b, i in edges)
        m.lines.append(f"【库内引用关系表】\n{table}")
        for a, _, i in edges:
            ref = papers[a].ir.references[i]
            m.add(f"{a}:ref{i}", papers[a].pid, f"参考文献｜{a}", ref.raw, None, 400)
        for p in core:
            m.add_abstract(p, prefix=f"{p.short}:")
    elif kind == "unanswerable":
        if names:
            p = papers[names[0]]
            m.add_abstract(p)
            m.add_blocks(p, [b for b in p.ir.blocks if b.type == "table"][:6])
        else:  # 库外论文：只给库内论文标题，问库外的
            m.lines.append(
                "库内只有这些论文：\n" + "\n".join(f"- {p.ir.title}" for p in papers.values())
            )
            m.lines.append(
                "请出一道问库外论文（如 Mamba、FlashAttention、Longformer）具体细节的题，evidence 留空。"
            )
    return m


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("$", "")).strip().lower()


def check(c: Candidate, m: Material) -> tuple[list[dict[str, Any]], list[str]]:
    """核对证据：id 存在且引用逐字出现在该块里。返回 (证据, 问题)。"""
    ev, problems = [], []
    for e in c.evidence:
        hit = m.full.get(e.id.strip("[] "))
        if hit is None:
            problems.append(f"证据 id 不存在：{e.id}")
            continue
        pid, text, label = hit
        quote = e.quote.strip().strip("…").strip()
        if _norm(quote) not in _norm(text):
            problems.append(f"引用不在 {e.id} 里：{quote[:60]}")
            continue
        block_id = f"{pid}:{e.id.split(':')[-1]}"
        ev.append(
            {"paper_id": pid, "block_id": block_id, "element": label, "quote": quote, "grade": 2}
        )
    if c.answerable and not ev:
        problems.append("可答题没有通过核对的证据")
    return ev, problems


async def run_one(
    llm: Any, kind: str, names: list[str], n: int, papers: dict[str, Paper]
) -> list[dict[str, Any]]:
    t = TYPES[kind]
    m = build_material(kind, names, papers)
    prompt = _COMMON.format(type_name=t["name"], type_rule=t["rule"], n=n, material=m.render())
    out: _Out | None = None
    for _ in range(2):
        try:
            out = await llm.structured(prompt, _Out, model=MODEL)
            break
        except Exception as exc:  # noqa: BLE001
            print(f"  [{kind} {names}] 调用失败：{type(exc).__name__}: {str(exc)[:120]}")
    if out is None:
        return []
    rows = []
    for c in out.candidates:
        ev, problems = check(c, m)
        if kind == "unanswerable":
            c.answerable = False
        rows.append(
            {
                "type": kind,
                "type_name": t["name"],
                "intent": t["intent"],
                "signals": {
                    "labels": sorted({e["element"] for e in ev if e["element"]})
                    if kind == "location"
                    else [],
                    "numeric": kind == "numeric",
                    "figure": any((e["element"] or "").startswith("Figure") for e in ev),
                    "citation": kind == "citation",
                },
                "papers": names,
                "question_zh": c.question_zh,
                "question_en": c.question_en,
                "collection": "eval-longctx",
                "answerable": c.answerable,
                "gold_answer": c.gold_answer,
                "key_points": c.key_points,
                "gold_evidence": ev,
                "tests": c.tests,
                "check": "ok" if not problems else "; ".join(problems),
            }
        )
    return rows


async def generate(force: bool) -> list[dict[str, Any]]:
    from core.adapters.multi_llm import MultiGatewayLLM

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "candidates.jsonl"
    old = (
        []
        if force or not path.exists()
        else [json.loads(x) for x in path.read_text("utf-8").splitlines()]
    )
    done = {r["type"] for r in old}
    papers = load_papers()
    llm = MultiGatewayLLM()
    sem = asyncio.Semaphore(6)

    async def job(kind: str, names: list[str], n: int) -> list[dict[str, Any]]:
        async with sem:
            return await run_one(llm, kind, names, n, papers)

    jobs = [job(k, names, n) for k, plan in PLAN.items() if k not in done for names, n in plan]
    rows = old + [r for batch in await asyncio.gather(*jobs) for r in batch]
    order = list(PLAN)
    rows.sort(key=lambda r: order.index(r["type"]))
    counter: dict[str, int] = {}
    for r in rows:
        counter[r["type"]] = counter.get(r["type"], 0) + 1
        r["qid"] = f"{r['type']}-{counter[r['type']]:02d}"
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8", newline="\n"
    )
    return rows


def write_review(rows: list[dict[str, Any]], papers: dict[str, Paper]) -> Path:
    """挑选清单：按题型列出候选题，标出自检结果。"""
    names = {p.pid: p.short for p in papers.values()}
    lines = [
        "# 候选题（Q1）",
        "",
        "每种题型挑 2 道（可以改写，也可以自己出）。自检一栏不是 ok 的题，证据引用没核对上，慎选。",
        "",
    ]
    for kind, t in TYPES.items():
        group = [r for r in rows if r["type"] == kind]
        ok = sum(r["check"] == "ok" for r in group)
        lines += [f"## {t['name']}（{len(group)} 道，自检通过 {ok} 道）", ""]
        for r in group:
            lines += [
                f"### {r['qid']}　{r['question_zh']}",
                "",
                f"- 英文：{r['question_en']}",
                f"- 考察：{r['tests']}",
                f"- 参考答案：{r['gold_answer']}",
                f"- 要点：{'；'.join(r['key_points'])}",
            ]
            for e in r["gold_evidence"]:
                el = f" {e['element']}" if e["element"] else ""
                lines.append(
                    f"- 证据：{names.get(e['paper_id'], e['paper_id'])}{el}（`{e['block_id']}`）「{e['quote']}」"
                )
            lines += [f"- 自检：{r['check']}", ""]
    path = OUT / "candidates.md"
    path.write_text("\n".join(lines), "utf-8", newline="\n")
    return path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    rows = asyncio.run(generate(args.force))
    path = write_review(rows, load_papers())
    for kind, t in TYPES.items():
        g = [r for r in rows if r["type"] == kind]
        print(f"{t['name']:<16} {len(g)} 道，自检通过 {sum(r['check'] == 'ok' for r in g)}")
    print(f"挑选清单：{path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
