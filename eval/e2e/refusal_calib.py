"""第 8 天 8.1：拒答阈值标定（方案 B3，`eval/docs/第8天方案.md` 第 1 节）。

正例：可答题按原样检索，记重排第一名的分数。
负例：同样的问题，检索时排除标准证据所在的论文（`exclude_paper_ids`），
     相当于「库里没有答案」，记第一名分数。
另记不可答题的第一名分数（它们的问题和论文强相关，阈值多半拦不住）。

输出 `eval/reports/refusal/calib_<日期>.md`：两组分布 + 各候选阈值下的误拒率 /
负例拦截率，并给出「误拒 ≤ 10% 的最高阈值」作为 τ_refuse 建议。

    python -m eval.e2e.refusal_calib
    python -m eval.e2e.refusal_calib --config day8   # 用当前默认方案（含第 8 天阈值）重算
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import date
from statistics import quantiles
from typing import Any

from core.adapters.multi_llm import MultiGatewayLLM
from core.adapters.qdrant_store import QdrantVectorStore
from core.adapters.siliconflow import SiliconFlowEmbedder, SiliconFlowReranker
from core.llm.catalog import judge_id, prompt_model
from core.retrieval.pipeline import PipelineConfig, RetrievalPipeline
from eval.common.dataset import RetrievalExample, load_candidates
from eval.common.frozen import FrozenUnderstandingLLM
from eval.common.library import fetch_aliases
from eval.common.paths import EVAL_DIR
from eval.retrieval.retrieval_ablation import CachedLLM, load_pg_stores
from eval.retrieval.retrieval_eval import (
    CACHE,
    CORPUS_COLLECTION,
    QUESTIONS,
    CachedEmbedder,
    RecordingReranker,
    collection_name,
)

OUT = EVAL_DIR / "reports" / "refusal"
FALSE_REFUSE_MAX = 0.10  # 可答题误拒率上限（方案 B3）


def gold_papers(ex: RetrievalExample) -> list[str]:
    return sorted({bid.split(":")[0] for bid in (*ex.gold, *ex.unreachable)})


def quantile(vals: list[float], q: float) -> float:
    if not vals:
        return float("nan")
    if len(vals) < 3:
        return sorted(vals)[min(len(vals) - 1, int(q * len(vals)))]
    return quantiles(vals, n=100)[min(98, int(q * 100) - 1)]


async def scores(pipe: RetrievalPipeline, ex: RetrievalExample, lang: str) -> dict[str, Any]:
    question = ex.question_zh if lang == "zh" else ex.question_en
    base: dict[str, Any] = {"collection": CORPUS_COLLECTION}
    pos = await pipe.retrieve(question, base)
    neg = await pipe.retrieve(question, {**base, "exclude_paper_ids": gold_papers(ex)})
    return {
        "qid": ex.qid,
        "lang": lang,
        "answerable": ex.answerable,
        "pos": pos.top_score,
        "neg": neg.top_score,
        "structured": pos.structured,
        "kind": pos.kind,
    }


def sweep(rows: list[dict[str, Any]]) -> list[tuple[float, float, float]]:
    """候选阈值 → (误拒率, 负例拦截率, 不可答题拦截率)。"""
    pos = [r["pos"] for r in rows if r["answerable"] and not r["structured"]]
    neg = [r["neg"] for r in rows if r["answerable"] and not r["structured"]]
    una = [r["pos"] for r in rows if not r["answerable"]]
    out = []
    for t in [round(0.05 * i, 2) for i in range(2, 20)]:
        fr = sum(1 for p in pos if p < t) / max(1, len(pos))
        nr = sum(1 for n in neg if n < t) / max(1, len(neg))
        ur = sum(1 for u in una if u < t) / max(1, len(una))
        out.append((t, fr, nr, ur))
    return out


def render(rows: list[dict[str, Any]]) -> str:
    pos = [r["pos"] for r in rows if r["answerable"] and not r["structured"]]
    neg = [r["neg"] for r in rows if r["answerable"] and not r["structured"]]
    una = [(r["qid"], r["lang"], r["pos"]) for r in rows if not r["answerable"]]
    table = sweep(rows)
    ok = [t for t, fr, _, _ in table if fr <= FALSE_REFUSE_MAX]
    pick = max(ok) if ok else min(t for t, *_ in table)
    row = next((x for x in table if x[0] == pick), (pick, 0.0, 0.0, 0.0))
    out = [
        f"# 拒答阈值标定（{date.today()}）",
        f"\n生成模型 `{prompt_model()}`，问题理解 `{judge_id(prompt_model())}`；"
        "分数是重排第一名的 relevance_score（0–1），主查询与子查询取最高。",
        f"\n正例 {len(pos)} 条（可答题，未触发结构化命中），负例 {len(neg)} 条"
        "（同题排除标准证据所在论文），不可答题 " + str(len(una)) + " 条。",
        "\n## 1. 分布\n",
        "| 组 | 25% | 50% | 75% | 90% | 最低 | 最高 |\n|---|---|---|---|---|---|---|",
    ]
    for name, vals in (("正例", pos), ("负例", neg)):
        if not vals:
            continue
        out.append(
            f"| {name} | {quantile(vals, 0.25):.3f} | {quantile(vals, 0.5):.3f} | "
            f"{quantile(vals, 0.75):.3f} | {quantile(vals, 0.9):.3f} | "
            f"{min(vals):.3f} | {max(vals):.3f} |"
        )
    out.append("\n## 2. 阈值扫描\n")
    out.append("| 阈值 | 可答题误拒率 | 负例拦截率 | 不可答题拦截率 |\n|---|---|---|---|")
    for t, fr, nr, ur in table:
        mark = " ←建议" if t == pick else ""
        out.append(f"| {t:.2f}{mark} | {fr:.0%} | {nr:.0%} | {ur:.0%} |")
    out.append(
        f"\n**建议 τ_refuse = {pick:.2f}**（误拒 {row[1]:.0%} ≤ {FALSE_REFUSE_MAX:.0%} 的最高值），"
        f"负例拦截率 {row[2]:.0%}，不可答题拦截率 {row[3]:.0%}。"
        f"τ_keep 建议取一半：{pick / 2:.2f}（先做成开关，消融后再进默认方案）。"
    )
    out.append("\n## 3. 不可答题\n")
    out.append("| 题 | 语言 | 第一名分数 | 会被阈值拦下 |\n|---|---|---|---|")
    for qid, lang, s in una:
        out.append(f"| {qid} | {lang} | {s:.3f} | {'是' if s < pick else '否'} |")
    out.append("\n## 4. 逐题\n")
    out.append("| 题 | 语言 | 题型 | 正例 | 负例 | 结构化命中 |\n|---|---|---|---|---|---|")
    for r in sorted(rows, key=lambda x: (x["qid"], x["lang"])):
        out.append(
            f"| {r['qid']} | {r['lang']} | {r['kind']} | {r['pos']:.3f} | "
            f"{r['neg']:.3f} | {'是' if r['structured'] else ''} |"
        )
    return "\n".join(out) + "\n"


async def main_async(config: str, qids: list[str] | None) -> int:
    examples = [e for e in load_candidates(QUESTIONS) if not qids or e.qid in qids]
    llm = FrozenUnderstandingLLM(
        CachedLLM(MultiGatewayLLM(default_id=judge_id(prompt_model())), CACHE / "e2e_llm.json")
    )
    parents, elements = await load_pg_stores()
    from core.adapters.neo4j_graph import Neo4jGraphStore
    from core.adapters.postgres_docs import PostgresReferenceStore
    from core.adapters.postgres_tables import PostgresTableStore

    cfg = {
        "day7": PipelineConfig.final,
        "day8": PipelineConfig.final,
    }[config](translate_model=judge_id(prompt_model()), understand_model=judge_id(prompt_model()))
    pipe = RetrievalPipeline(
        embedder=CachedEmbedder(SiliconFlowEmbedder(), CACHE / "embed.json"),
        vector_store=QdrantVectorStore(collection=collection_name("v2")),
        reranker=RecordingReranker(SiliconFlowReranker(), CACHE / "rerank.json"),
        config=cfg,
        llm=llm,  # type: ignore[arg-type]
        parent_store=parents,
        element_store=elements,
        chunk_fetcher=QdrantVectorStore(collection=collection_name("v2")),
        chunker="v2",
        paper_aliases=ALIASES,
        reference_store=PostgresReferenceStore(),
        table_store=PostgresTableStore(),
        graph_store=Neo4jGraphStore(),
    )
    rows: list[dict[str, Any]] = []

    async def one(ex: RetrievalExample, lang: str) -> None:
        try:
            r = await scores(pipe, ex, lang)
        except Exception as exc:  # noqa: BLE001
            print(f"[失败] {ex.qid} {lang}: {exc}", flush=True)
            return
        rows.append(r)
        print(f"{ex.qid:<16} {lang} 正 {r['pos']:.3f} 负 {r['neg']:.3f}", flush=True)

    sem = asyncio.Semaphore(4)

    async def task(ex: RetrievalExample, lang: str) -> None:
        async with sem:
            await one(ex, lang)

    await asyncio.gather(*(task(ex, lg) for ex in examples for lg in ("zh", "en")))
    rows.sort(key=lambda r: (r["qid"], r["lang"]))
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "smoke" if qids else str(date.today())
    (OUT / f"calib_{tag}.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1), "utf-8", newline="\n"
    )
    md = OUT / f"calib_{tag}.md"
    md.write_text(render(rows), "utf-8", newline="\n")
    print(f"报告：{md}")
    return 0


ALIASES: dict[str, list[str]] = {}


def main() -> int:
    ap = argparse.ArgumentParser(description="拒答阈值标定（第 8 天 8.1）")
    ap.add_argument("--config", choices=["day7", "day8"], default="day7")
    ap.add_argument("--qids", nargs="*")
    args = ap.parse_args()
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    ALIASES.update(fetch_aliases())
    kw: dict[str, Any] = {}
    if sys.platform == "win32":
        kw["loop_factory"] = asyncio.SelectorEventLoop
    return asyncio.run(main_async(args.config, args.qids), **kw)


if __name__ == "__main__":
    raise SystemExit(main())
