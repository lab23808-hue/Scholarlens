# ruff: noqa: E501  提示词是中文长句，不折行
"""第 9 天 9.5：留出集（只在最终验收时跑一次，不拿来调参）。

    uv run python -m eval.questions.holdout            # 生成候选 + 核对 + 抽取（候选已有则只重新抽取）
    uv run python -m eval.questions.holdout --force    # 重新生成候选

为什么要留出集：前 8 天的调参和验收都用同一批 38 道题，改动可能只对这批题有效。

与 Q1 的区别（用户 12-03 定：用户不挑题，代码核对后随机抽）：
- 提示词不同（换了出题视角，并列出已有题要求避开）；同题型换论文；
- 补三个空白：① 库里完全没有的题（第 8 天发现现有不可答题都是「某篇没报告某项」）；
  ② 不点名论文的相关工作题（模式 B 从未被测到）；③ 每种主要题型各 1 道；
- 核对：证据逐字在解析块里；与 38 道调参题不共用证据块、英文问法不相近；
  库里完全没有的题，给出的关键词在 20 篇的任何解析块里都搜不到；不点名题里不出现论文名或别名；
- 抽取：按层固定数量、固定随机种子，写进输出文件，可复现。

输出：eval/reports/questions/holdout_candidates.jsonl（全部候选与核对结果）、holdout.jsonl（抽中的题）。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
from typing import Any

from pydantic import BaseModel, Field

from eval.questions.generate import (
    MODEL,
    OUT,
    TYPES,
    Candidate,
    Material,
    Paper,
    block_text,
    build_material,
    check,
    load_papers,
)

SEED = 20261203
CAND = OUT / "holdout_candidates.jsonl"
FINAL = OUT / "holdout.jsonl"

# 层 → 抽几道（共 12 道）
STRATA: dict[str, int] = {
    "absent": 2,
    "related": 2,
    "fact": 1,
    "numeric": 1,
    "location": 1,
    "method": 1,
    "comparison": 1,
    "citation": 1,
    "any": 2,  # 剩下的候选里再随机抽 2 道（不含 absent / related）
}

# 同题型换论文（Q1 用过的论文尽量不用）
PLAN: dict[str, list[tuple[list[str], int]]] = {
    "fact": [(["YaRN"], 1), (["LongRoPE"], 1), (["CAG"], 1)],
    "numeric": [(["PI"], 1), (["LongLlama2"], 1), (["StreamingLLM"], 1)],
    "location": [(["ALiBi"], 1), (["LongLoRA"], 1), (["RULER"], 1)],
    "method": [(["PI"], 1), (["RingAttention"], 1), (["LostInTheMiddle"], 1)],
    "comparison": [
        (["StreamingLLM", "LongLoRA"], 1),
        (["RetrievalMeetsLC", "RAG"], 1),
        (["RoFormer", "YaRN"], 1),
    ],
    "citation": [([], 3)],
    "related": [([], 3)],
    "absent": [([], 3)],
}

_HEAD = """你是一位长上下文大模型方向的研究者，正在审阅一个论文问答系统，想用自己在读论文时真正会冒出来的问题去考它。
这些题会作为「留出集」，用来检验系统在没见过的问题上是否同样可靠，所以请避开下面已有题考过的知识点，选论文里别的内容。

【已有题（不要重复这些知识点）】
{existing}

出题要求：
- 问题自然、具体，像读论文时的疑问；不要照抄原文句子，不要在问题里泄露答案；
- 除特别说明外，答案必须完全由下面的材料支持，不要用外部知识；
- question_zh 是自然的中文问法，question_en 是同一问题的英文版本；论文名、方法名、数据集名保持英文原名；
- evidence：支撑答案的材料 id 和逐字引用（从该条材料原样复制连续片段，10–200 字符，不改写、不加省略号、不跨条拼接）；
- key_points 2–4 条，每条是判分时要检查的一个要点。

本题型：{type_name}
{type_rule}

请出 {n} 道题。

【材料】
{material}"""

RELATED_RULE = (
    "相关工作题：问题里**不能出现任何论文名、方法名或作者名**，只描述研究问题"
    "（例如「有哪些工作研究了训练长度之外的位置外推」），答案是库里研究了这个问题的 2–3 篇论文各自的做法。"
    "证据引用这些论文的摘要。"
)

ABSENT_RULE = (
    "库外题：出一道和长上下文 / RAG / 位置编码相关、听起来合理，但下面这个论文库里**完全没有涉及**的问题"
    "（话题本身在库里找不到，而不是某篇论文少报告了一项）。answerable 设为 false；"
    "gold_answer 写「论文库中没有涉及……」；evidence 留空；absent_terms 给出 2–4 个能代表这个话题的英文关键词"
    '（专有名词或术语，例如 "Mamba"、"speculative decoding"），代码会核对它们在库里确实搜不到。'
)


class AbsentCandidate(Candidate):
    absent_terms: list[str] = Field(default_factory=list)


class _AbsentOut(BaseModel):
    candidates: list[AbsentCandidate]


class _Out(BaseModel):
    candidates: list[Candidate]


# --------------------------------------------------------------------------- #


def _existing() -> list[dict[str, Any]]:
    return [
        json.loads(x)
        for x in (OUT / "candidates.jsonl").read_text("utf-8").splitlines()
        if x.strip()
    ]


def _material(kind: str, names: list[str], papers: dict[str, Paper]) -> Material:
    if kind == "related":
        return build_material("survey", [], papers)
    if kind == "absent":
        m = Material()
        m.lines.append(
            "论文库里只有这些论文：\n" + "\n".join(f"- {p.ir.title}" for p in papers.values())
        )
        return m
    return build_material(kind, names, papers)


def _words(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", s.lower())) - _STOP


_STOP = set(
    "the a an of in on for to and or is are what how does do which with by from as at its it "
    "this that these paper papers library please their they".split()
)


def _similar(q: str, olds: list[str]) -> float:
    w = _words(q)
    return max((len(w & _words(o)) / len(w | _words(o)) for o in olds if w), default=0.0)


def _corpus_text(papers: dict[str, Paper]) -> str:
    parts = []
    for p in papers.values():
        parts += [p.ir.title, p.ir.abstract]
        parts += [block_text(b) for b in p.ir.blocks]
        parts += [r.raw for r in p.ir.references]
    return "\n".join(parts).lower()


def _names(papers: dict[str, Paper]) -> list[str]:
    from eval.common.library import fetch_aliases

    names = set(papers)
    try:
        for pid_aliases in fetch_aliases().values():
            names.update(pid_aliases)
    except Exception as exc:  # noqa: BLE001 - 没有数据库时只用简称
        print(f"[提示] 读不到论文别名，只按简称核对：{exc}")
    return sorted((n for n in names if len(n) >= 3), key=len, reverse=True)


def extra_checks(
    row: dict[str, Any],
    olds: list[dict[str, Any]],
    corpus: str,
    names: list[str],
) -> list[str]:
    problems: list[str] = []
    old_blocks = {e["block_id"] for o in olds for e in o.get("gold_evidence") or []}
    blocks = {e["block_id"] for e in row["gold_evidence"]}
    shared = sorted(blocks & old_blocks)
    # 共用证据块占一半及以上才算重复（比较题涉及两篇论文，碰到一个共用块不算重复考点）
    if shared and len(shared) * 2 >= len(blocks) and row["type"] not in ("citation", "survey"):
        problems.append(f"与调参题共用证据块 {len(shared)}/{len(blocks)}：{', '.join(shared)}")
    sim = _similar(row["question_en"], [o["question_en"] for o in olds])
    if sim >= 0.5:
        problems.append(f"英文问法与调参题相近（Jaccard {sim:.2f}）")
    if row["holdout_kind"] == "absent":
        terms = row.get("absent_terms") or []
        if not terms:
            problems.append("没有给关键词")
        found = [t for t in terms if t.lower() in corpus]
        if found:
            problems.append(f"关键词在库里能搜到：{', '.join(found)}")
    if row["holdout_kind"] == "related":
        text = f"{row['question_zh']} {row['question_en']}"
        hit = [
            n for n in names if re.search(rf"(?<![A-Za-z]){re.escape(n)}(?![A-Za-z])", text, re.I)
        ]
        if hit:
            problems.append(f"问题里出现了论文名或别名：{', '.join(hit[:3])}")
        if len({e["paper_id"] for e in row["gold_evidence"]}) < 2:
            problems.append("证据少于 2 篇论文")
    return problems


async def run_one(
    llm: Any,
    kind: str,
    names: list[str],
    n: int,
    papers: dict[str, Paper],
    olds: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    base = {"related": "survey", "absent": "unanswerable"}.get(kind, kind)
    t = TYPES[base]
    rule = {"related": RELATED_RULE, "absent": ABSENT_RULE}.get(kind, t["rule"])
    m = _material(kind, names, papers)
    existing = "\n".join(
        f"- {o['question_zh']}" for o in olds if o["type"] == base or kind in ("related", "absent")
    )
    prompt = _HEAD.format(
        existing=existing, type_name=t["name"], type_rule=rule, n=n, material=m.render()
    )
    schema = _AbsentOut if kind == "absent" else _Out
    out: Any = None
    for _ in range(2):
        try:
            out = await llm.structured(prompt, schema, model=MODEL)
            break
        except Exception as exc:  # noqa: BLE001
            print(f"  [{kind} {names}] 调用失败：{type(exc).__name__}: {str(exc)[:120]}")
    if out is None:
        return []
    rows = []
    for c in out.candidates:
        if kind == "absent":
            c.answerable = False
            ev, problems = [], []
        else:
            ev, problems = check(c, m)
        rows.append(
            {
                "type": base,
                "type_name": t["name"],
                "holdout_kind": kind,
                "intent": t["intent"],
                "papers": names,
                "question_zh": c.question_zh,
                "question_en": c.question_en,
                "collection": "eval-longctx",
                "answerable": c.answerable if kind != "absent" else False,
                "gold_answer": c.gold_answer,
                "key_points": c.key_points,
                "gold_evidence": ev,
                "absent_terms": getattr(c, "absent_terms", []),
                "tests": c.tests,
                "problems": problems,
            }
        )
    return rows


async def generate(names: list[str]) -> list[dict[str, Any]]:
    from core.adapters.multi_llm import MultiGatewayLLM

    papers = load_papers()
    olds = _existing()
    llm = MultiGatewayLLM()
    sem = asyncio.Semaphore(6)

    async def job(kind: str, names: list[str], n: int) -> list[dict[str, Any]]:
        async with sem:
            return await run_one(llm, kind, names, n, papers, olds)

    batches = await asyncio.gather(
        *(job(k, names, n) for k, plan in PLAN.items() for names, n in plan)
    )
    rows = [r for b in batches for r in b]
    for i, r in enumerate(rows):
        r["gen_problems"] = list(r["problems"])
        r["cand_id"] = f"c{i:02d}"
    recheck(rows, papers, names)
    return rows


_GEN_PROBLEMS = ("引用不在", "证据 id 不存在", "可答题没有")


def recheck(rows: list[dict[str, Any]], papers: dict[str, Paper], names: list[str]) -> None:
    """重新跑代码核对（核对规则改了不必重新出题），写回候选文件。"""
    olds, corpus = _existing(), _corpus_text(papers)
    for r in rows:
        gen = r.get("gen_problems")
        if gen is None:  # 旧文件没分开存：按前缀认出出题时的核对问题
            gen = [x for x in r["problems"] if x.startswith(_GEN_PROBLEMS)]
        r["gen_problems"] = gen
        r["problems"] = gen + extra_checks(r, olds, corpus, names)
        r["check"] = "ok" if not r["problems"] else "; ".join(r["problems"])
    CAND.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8", newline="\n"
    )


def select(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """按层固定数量随机抽；某层不够时有多少抽多少，缺口记在输出里。"""
    rng = random.Random(SEED)
    ok = [r for r in rows if r["check"] == "ok"]
    picked: list[dict[str, Any]] = []
    for layer, k in STRATA.items():
        if layer == "any":
            pool = [
                r for r in ok if r not in picked and r["holdout_kind"] not in ("absent", "related")
            ]
        else:
            pool = [r for r in ok if r["holdout_kind"] == layer]
        pool.sort(key=lambda r: r["cand_id"])
        got = rng.sample(pool, min(k, len(pool)))
        if len(got) < k:
            print(f"[提示] {layer} 层只有 {len(pool)} 道通过核对，要 {k} 道")
        picked += got
    counter: dict[str, int] = {}
    out = []
    for r in picked:
        counter[r["holdout_kind"]] = counter.get(r["holdout_kind"], 0) + 1
        out.append({**r, "qid": f"h-{r['holdout_kind']}-{counter[r['holdout_kind']]:02d}"})
    head = {"_meta": {"seed": SEED, "strata": STRATA, "candidates": len(rows), "passed": len(ok)}}
    FINAL.write_text(
        json.dumps(head, ensure_ascii=False)
        + "\n"
        + "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out),
        "utf-8",
        newline="\n",
    )
    return out


def main() -> int:
    import sys

    ap = argparse.ArgumentParser(description="留出集：生成、核对、分层随机抽取")
    ap.add_argument("--force", action="store_true", help="重新生成候选")
    args = ap.parse_args()
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    if args.force or not CAND.exists():
        rows = asyncio.run(generate(_names(load_papers())))
    else:
        rows = [json.loads(x) for x in CAND.read_text("utf-8").splitlines() if x.strip()]
        papers = load_papers()
        recheck(rows, papers, _names(papers))
    ok = sum(r["check"] == "ok" for r in rows)
    print(f"候选 {len(rows)} 道，核对通过 {ok} 道")
    for r in rows:
        if r["check"] != "ok":
            print(f"  ✗ {r['cand_id']} {r['holdout_kind']}: {r['check'][:100]}")
    picked = select(rows)
    print(f"抽中 {len(picked)} 道 → {FINAL}")
    for r in picked:
        print(f"  {r['qid']:<18} {r['question_zh'][:60]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
