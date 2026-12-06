"""端到端批量评测：检索 → 生成 → 引用校验 → 要点判分 / 拒答判定。

    python -m eval.e2e.e2e_eval                         # 三组配置 × 全部题 × 中英
    python -m eval.e2e.e2e_eval --configs new --qids method-04 unanswerable-03

配置：
- day6_base：第 6 天流水线开关全关（等同 MVP 原检索），按题型预算
- day6_best：第 6 天最好的组合（全开 − 父块）
- new：第 6 天续方案（问题理解、只用英文、点名论文限定、子查询、父块按题型、附件上限）

判分（deepseek-chat 判官）：
- 可答题：按标准要点逐条判「覆盖 1 / 部分 0.5 / 未覆盖 0」，取平均；同时判是否误拒答
- 不可答题：回答是否明确说明论文没有报告 / 资料里找不到（正确拒答）
unanswerable-01 出题时人工核对已判定不成立（论文其实报告了 MMLU），不计入拒答。
生成、校验、判分都有本地缓存。只读 Qdrant / Postgres，不写存储。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any

from core.adapters.llm_nli import LLMJudgeNLI
from core.adapters.multi_llm import MultiGatewayLLM
from core.adapters.qdrant_store import QdrantVectorStore
from core.adapters.siliconflow import SiliconFlowEmbedder, SiliconFlowReranker
from core.llm import prompts, usage
from core.llm.catalog import judge_id, prompt_model
from core.qa import generate
from core.retrieval.context import ANSWER_RESERVE, CONTEXT_CAP, assemble
from core.retrieval.pipeline import PipelineConfig, RetrievalPipeline, pack
from core.retrieval.snapshot import render_snapshot
from core.verify.citation import CitationVerifier
from eval.common import metrics
from eval.common.dataset import RetrievalExample, load_candidates
from eval.common.final_config import load_final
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
    _key,
    collection_name,
    load_cache,
    load_coverage,
    save_cache,
)

OUT = EVAL_DIR / "reports" / "e2e"
SNAP = EVAL_DIR / "reports" / "context"  # 第 8 天：每题上下文快照
GEN_MODEL = prompt_model()  # 快速问答生成（第 8 天起按 SL_QA_MODEL，默认 Opus）
JUDGE_MODEL = judge_id(GEN_MODEL)  # 判分 / 校验 / 问题理解；与生成不同厂商
INVALID_UNANSWERABLE = {"unanswerable-01"}
LANGS: tuple[str, ...] = ("zh", "en")

KP_JUDGE_VERSION = "kp-v3"  # 改提示词要升版本，并在同一批人工样本上重算一致率（judge_v1.md）
JUDGE_PROMPT = """你是严格的阅卷人。根据「标准要点」判断「回答」覆盖了哪些要点，
并判断回答是否表示资料中没有答案。

问题：{question}

标准要点：
{points}

回答：
{answer}

只输出 JSON：
{{"points": [每个要点一个，取值 "covered" / "partial" / "missing"],
 "not_available": true 或 false}}
- covered：回答明确给出了该要点的内容。
  措辞、详细程度不同不影响，要点的每个部分在回答里都有对应内容就是 covered；
  数字必须一致，但等价写法算一致（例如回答写「256 + 128」，要点写合计 384）；
  参考文献编号「第 N 条」与「refN-1」是同一条（第 3 条 = ref2）；
- partial：只在要点由几部分组成、回答明确缺了其中一部分，或者缺了要点里的关键数字、条件时才用；
  回答写得更细、换了说法、把要点内容分散在几处说，都不降为 partial；
- missing：没提到，或说错（数字不对、结论相反）。回答里多出的内容不扣分。
- not_available：回答的主要结论是「论文没有报告 / 证据里找不到 / 无法回答」时为 true。"""


def configs() -> dict[str, PipelineConfig]:
    kw: dict[str, Any] = {"translate_model": JUDGE_MODEL, "understand_model": JUDGE_MODEL}
    return {
        "day6_base": PipelineConfig(**kw),
        "day6_best": PipelineConfig.day6_best(**kw),
        "day6b": PipelineConfig.day6b(**kw),  # 第 6 天续方案（不含第 7 天的引用检索、数值行）
        "new": PipelineConfig.final(**kw),  # 当前方案（第 7 天）
        "day8": PipelineConfig.day8(**kw),  # 第 8 天：组装 + 新提示词（拒答阈值默认关）
        "final": load_final(**kw),  # 第 10 天定稿 eval/configs/final.yaml（= day8）
    }


async def judge(llm: Any, ex: RetrievalExample, question: str, answer: str) -> dict[str, Any]:
    points = ex.key_points or [ex.gold_answer]
    raw = await llm.complete(
        JUDGE_PROMPT.format(
            question=question,
            points="\n".join(f"{i + 1}. {p}" for i, p in enumerate(points)),
            answer=answer,
        ),
        model=JUDGE_MODEL,
        temperature=0,  # 第 9 天：判分固定 temperature=0（KP_JUDGE_VERSION）
    )
    data: dict[str, Any] = {}
    try:
        data = json.loads(raw[raw.index("{") : raw.rindex("}") + 1])
    except ValueError:
        pass
    verdicts = [str(v) for v in data.get("points") or []][: len(points)]
    verdicts += ["missing"] * (len(points) - len(verdicts))
    score = {"covered": 1.0, "partial": 0.5}
    return {
        "verdicts": verdicts,
        "coverage": metrics.mean([score.get(v, 0.0) for v in verdicts]),
        "not_available": bool(data.get("not_available", False)),
    }


async def run_one(
    name: str,
    pipe: RetrievalPipeline,
    ex: RetrievalExample,
    lang: str,
    llm: Any,
    verifier: CitationVerifier,
    coverage: dict[str, set[str]],
    gen_llm: Any = None,
    tokens: dict[str, int] | None = None,
) -> dict[str, Any]:
    """llm：问题理解、判分、校验（带缓存）；gen_llm：生成（`--run N` 时是第 N 次运行的缓存）；
    tokens：生成请求的实际输入 token（网关返回的 usage），按提示词缓存，命中缓存的回答也能查到。"""
    gen_llm = gen_llm or llm
    tokens = tokens if tokens is not None else {}
    question = ex.question_zh if lang == "zh" else ex.question_en
    t0 = time.perf_counter()
    res = await pipe.retrieve(question, {"collection": CORPUS_COLLECTION})
    if name.split("@")[0] in ("day8", "final"):  # 第 8 天：阈值 + 新组装 + 新提示词 + 快照
        cp = assemble(res, question, pipe.cfg, titles=pipe.short_names)
        budget = cp.budget
        # 召回指标按原始证据（e0… 之前的 id）算；并入的同块切块也算放进去了
        packed = [i.ev for i in cp.items if i.status in ("kept", "merged")]
        evidence = cp.evidence
        user_prompt = cp.prompt or ""
        SNAP.mkdir(parents=True, exist_ok=True)
        (SNAP / f"{ex.qid}_{lang}.html").write_text(
            render_snapshot(cp, f"{ex.qid} {lang}"), "utf-8", newline="\n"
        )
        acc = usage.start()
        answer, fallback = (
            (prompts.REFUSAL_TEXT, False)
            if cp.refused
            else await generate(gen_llm, user_prompt, cp.system, GEN_MODEL)
        )
        _record_tokens(tokens, acc, cp.system, user_prompt)
        refused = cp.refused or prompts.is_refusal(answer)
        sys_prompt = cp.system
    else:
        budget = res.budget
        packed = pack(res, budget, pipe.cfg)
        evidence = {}
        for i, e in enumerate(packed):
            c = e.model_copy()
            c.id = f"e{i}"
            evidence[c.id] = c
        user_prompt = prompts.QA_PROMPT_V1.format(
            question=question, evidence=prompts.format_evidence(evidence)
        )
        acc = usage.start()
        answer = await gen_llm.complete(
            user_prompt, model=GEN_MODEL, system=prompts.QA_SYSTEM_PROMPT_V1
        )
        _record_tokens(tokens, acc, prompts.QA_SYSTEM_PROMPT_V1, user_prompt)
        refused = prompts.is_refusal(answer)
        sys_prompt = prompts.QA_SYSTEM_PROMPT_V1
        fallback = False
    ctx = "\n".join(e.text for e in packed)
    verified = await verifier.verify(answer, evidence)
    j = await judge(llm, ex, question, answer)
    # D3：改写回写后的答案再判一次要点，看改写会不会吃掉要点
    j2 = await judge(llm, ex, question, verified.answer) if verified.answer_raw else j
    actual = tokens.get(_key(GEN_MODEL, sys_prompt, user_prompt))
    cov = [coverage.get(e.id) or set(e.provenance.block_ids or [e.provenance.block_id])
           for e in packed]  # fmt: skip
    import litellm

    return {
        "config": name,
        "qid": ex.qid,
        "type": ex.qtype,
        "lang": lang,
        "answerable": ex.answerable,
        "kind": res.kind,
        "budget": budget,
        "n_evidence": len(evidence),
        "input_tokens": int(
            litellm.token_counter(model="deepseek/deepseek-chat", text=sys_prompt + user_prompt)
        ),
        "block_recall": metrics.covered_recall(cov, set(ex.gold), None) if ex.gold else None,
        "quote_recall": metrics.quote_recall(ex.quotes, ctx) if ex.quotes else None,
        "actual_input_tokens": actual,  # 网关返回的实际输入 token；没有记录为 None
        "over_cap": None if actual is None else actual > CONTEXT_CAP - ANSWER_RESERVE,
        "answer": answer,
        "answer_verified": verified.answer,
        "rewritten": verified.answer_raw is not None,
        "coverage_rewritten": j2["coverage"],
        "trust": verified.trust,
        "trust_cited": verified.trust_cited,
        "missing_citation": verified.missing_citation,
        "invalid_citations": verified.invalid_citations,
        "claims": [
            c.model_dump(
                include={
                    "text",
                    "eids",
                    "score",
                    "label",
                    "numbers_ok",
                    "raw",
                    "best_eid",
                    "invalid_eids",
                    "supported",
                }
            )
            for c in verified.claims
        ],  # fmt: skip
        "evidence": {
            eid: {
                "paper": pipe.short_names.get(ev.provenance.paper_id, ev.provenance.paper_id),
                "text": ev.text,
            }
            for eid, ev in evidence.items()
        },  # fmt: skip
        "coverage": j["coverage"],
        "verdicts": j["verdicts"],
        "not_available": j["not_available"],
        "refused": refused,
        "fallback": fallback,  # 生成为空（content_filter）后用旧系统提示词重试
        "seconds": round(time.perf_counter() - t0, 1),
    }


def _record_tokens(tokens: dict[str, int], acc: Any, system: str, prompt: str) -> None:
    """本次真的调用了网关（没命中缓存）时，记下实际输入 token。"""
    n = sum(e.input_tokens for e in acc.entries)
    if n:
        tokens[_key(GEN_MODEL, system, prompt)] = n


def _mean(rows: list[dict[str, Any]], key: str) -> float:
    vals = [float(r[key]) for r in rows if r.get(key) is not None]
    return metrics.mean(vals) if vals else float("nan")


def render(rows: list[dict[str, Any]]) -> str:
    names = list(dict.fromkeys(r["config"] for r in rows))
    ans = [r for r in rows if r["answerable"]]
    una = [r for r in rows if not r["answerable"] and r["qid"] not in INVALID_UNANSWERABLE]
    out = [
        f"# 端到端评测（{date.today()}）",
        f"\n生成 `{GEN_MODEL}`；判分 deepseek-chat。要点覆盖：覆盖 1 / 部分 0.5 / 未覆盖 0 取平均。"
        "拒答正确率：不可答题里回答说明「没有报告 / 找不到」的比例"
        "（判官判断，允许同时说明相关内容）；"
        "误拒率：可答题里这样回答的比例。"
        "系统拒答：`refused` 字段为真（阈值拒答或只输出拒答文案），分「不可答 / 可答」两组看。"
        "原文召回：标准证据的引文出现在上下文里的比例；解析块召回：按解析块覆盖计。"
        "每格「中 / 英」。",
        "\n## 1. 总表\n",
        "| 配置 | 要点覆盖 | 拒答正确率 | 误拒率 | 系统拒答（不可答） | 系统拒答（可答） | "
        "引用可信度 | 原文召回 | 解析块召回 | 输入 token | 证据条数 |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for n in names:
        cells = []
        for key, src in (
            ("coverage", ans),
            ("not_available", una),
            ("not_available", ans),
            ("refused", una),
            ("refused", ans),
            ("trust", ans),
            ("quote_recall", ans),
            ("block_recall", ans),
            ("input_tokens", ans),
            ("n_evidence", ans),
        ):
            vals = []
            for lang in LANGS:
                v = _mean([r for r in src if r["config"] == n and r["lang"] == lang], key)
                vals.append(f"{v:.0f}" if key in ("input_tokens",) else f"{v:.2f}")
            cells.append(" / ".join(vals))
        out.append(f"| {n} | " + " | ".join(cells) + " |")
    out.append("\n## 2. 按题型：要点覆盖（中 / 英）\n")
    types = list(dict.fromkeys(r["type"] for r in ans))
    out.append("| 配置 | " + " | ".join(types) + " |\n|" + "---|" * (len(types) + 1))
    for n in names:
        cells = []
        for t in types:
            sub = [r for r in ans if r["config"] == n and r["type"] == t]
            cells.append(
                " / ".join(
                    f"{_mean([r for r in sub if r['lang'] == lg], 'coverage'):.2f}" for lg in LANGS
                )
            )
        out.append(f"| {n} | " + " | ".join(cells) + " |")
    out.append("\n## 3. 按题型：原文召回（中 / 英）\n")
    out.append("| 配置 | " + " | ".join(types) + " |\n|" + "---|" * (len(types) + 1))
    for n in names:
        cells = []
        for t in types:
            sub = [r for r in ans if r["config"] == n and r["type"] == t]
            cells.append(
                " / ".join(
                    f"{_mean([r for r in sub if r['lang'] == lg], 'quote_recall'):.2f}"
                    for lg in LANGS
                )
            )
        out.append(f"| {n} | " + " | ".join(cells) + " |")
    out.append("\n## 4. 不可答题\n")
    out.append("| 题 | 语言 | " + " | ".join(names) + " |\n|" + "---|" * (len(names) + 2))
    for qid in dict.fromkeys(r["qid"] for r in rows if not r["answerable"]):
        for lang in LANGS:
            cells = []
            for n in names:
                r = next(
                    (x for x in rows if x["qid"] == qid and x["lang"] == lang and x["config"] == n),
                    None,
                )
                cells.append(
                    "—"
                    if r is None
                    else ("✅ 说明没有" if r["not_available"] else "❌ 作答")
                    + ("（系统拒答）" if r.get("refused") else "")
                )
            note = "（题目不成立，不计）" if qid in INVALID_UNANSWERABLE else ""
            out.append(f"| {qid}{note} | {lang} | " + " | ".join(cells) + " |")
    out.append("\n## 5. 逐题（要点覆盖 / 原文召回 / 题型判断 / 预算）\n")
    out.append("| 题 | 语言 | " + " | ".join(names) + " |\n|" + "---|" * (len(names) + 2))
    for qid in dict.fromkeys(r["qid"] for r in ans):
        for lang in LANGS:
            cells = []
            for n in names:
                r = next(
                    (x for x in ans if x["qid"] == qid and x["lang"] == lang and x["config"] == n),
                    None,
                )
                if r is None:
                    cells.append("—")
                    continue
                qr = "-" if r["quote_recall"] is None else f"{r['quote_recall']:.2f}"
                cells.append(f"{r['coverage']:.2f} / {qr} / {r['kind']} / {r['budget']}")
            out.append(f"| {qid} | {lang} | " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def _variant_parts(variant: str) -> tuple[dict[str, Any], dict[str, set[str]]]:
    """`day8@<变体>`：X0 v1 切分（集合 eval_v1_bgem3），或第 10 天检索消融的变体
    （`eval.retrieval.ablation_day10.VARIANTS`，以及重排 qwen3rr / norr）。
    父块、元素表读本地切分文件。"""
    from eval.retrieval import ablation_day10 as ab

    rr: Any = RecordingReranker(SiliconFlowReranker(), CACHE / "rerank.json")
    emb: Any = CachedEmbedder(SiliconFlowEmbedder(), CACHE / "embed.json")
    if variant == "v1":
        d, coll = "v1", collection_name("v1")
    elif variant in ("qwen3rr", "norr"):
        d, coll = "v2", collection_name("v2")
        rr = (
            ab.NoReranker()
            if variant == "norr"
            else RecordingReranker(SiliconFlowReranker(model=ab.QWEN_RR), CACHE / "rerank.json")
        )
    else:
        v = ab.VARIANTS[variant]
        d, coll = v["dir"], ab.collection_of(variant)
        if d != "v2":
            rr = RecordingReranker(SiliconFlowReranker(), CACHE / "rerank.json", namespace=d)
        if v["emb"] == ab.QWEN_EMB:
            qwen = SiliconFlowEmbedder(model=ab.QWEN_EMB, dimensions=ab.QWEN_DIMS)
            inner = ab.InstructEmbedder(qwen)
            emb = CachedEmbedder(inner, CACHE / "embed.json")  # type: ignore[arg-type]
    vs = QdrantVectorStore(collection=coll)
    parents, elements = ab._local_stores(d)
    kw = {
        "embedder": emb,
        "vector_store": vs,
        "reranker": rr,
        "parent_store": parents,
        "element_store": elements,
        "chunk_fetcher": vs,
        "chunker": d,
    }
    return kw, load_coverage(d)


async def main_async(
    names: list[str],
    qids: list[str] | None,
    concurrency: int,
    *,
    questions: Path = QUESTIONS,
    run: int = 0,
    tag: str | None = None,
) -> int:
    examples = [e for e in load_candidates(questions) if not qids or e.qid in qids]
    # 没指定模型的调用（引用校验里改写句子等）固定用 deepseek-chat，批量判断用便宜模型
    base_llm = MultiGatewayLLM(default_id=JUDGE_MODEL)
    llm = FrozenUnderstandingLLM(CachedLLM(base_llm, CACHE / "e2e_llm.json"))
    verifier = CitationVerifier(LLMJudgeNLI(llm, model=JUDGE_MODEL), llm)  # type: ignore[arg-type]
    # 第 N 次运行的生成单独缓存（run 0 沿用原来的缓存），用于多次运行取均值
    gen_llm = llm if run == 0 else CachedLLM(base_llm, CACHE / f"e2e_gen_run{run}.json")
    tok_path = CACHE / "e2e_gen_tokens.json"
    tokens: dict[str, int] = load_cache(tok_path)
    parents, elements = await load_pg_stores()
    from core.adapters.neo4j_graph import Neo4jGraphStore
    from core.adapters.postgres_docs import PostgresReferenceStore
    from core.adapters.postgres_tables import PostgresTableStore

    refs, tables, graph = PostgresReferenceStore(), PostgresTableStore(), Neo4jGraphStore()
    vs = QdrantVectorStore(collection=collection_name("v2"))
    coverage = load_coverage("v2")
    embedder = CachedEmbedder(SiliconFlowEmbedder(), CACHE / "embed.json")
    reranker = RecordingReranker(SiliconFlowReranker(), CACHE / "rerank.json")
    all_cfg = configs()
    covs: dict[str, dict[str, set[str]]] = {}
    pipes: dict[str, RetrievalPipeline] = {}
    for n in names:
        base_name, _, variant = n.partition("@")
        kw: dict[str, Any] = {
            "embedder": embedder,
            "vector_store": vs,
            "reranker": reranker,
            "parent_store": parents,
            "element_store": elements,
            "chunk_fetcher": vs,
            "chunker": "v2",
        }
        covs[n] = coverage
        if variant:  # 第 10 天消融候选：换切分 / 集合 / 模型，其余同 base_name
            kw, covs[n] = _variant_parts(variant)
        pipes[n] = RetrievalPipeline(
            config=all_cfg[base_name],
            llm=llm,
            paper_aliases=ALIASES,
            reference_store=refs,
            table_store=tables,
            graph_store=graph,
            **kw,
        )
    sem = asyncio.Semaphore(concurrency)
    rows: list[dict[str, Any]] = []

    async def task(n: str, ex: RetrievalExample, lang: str) -> None:
        async with sem:
            try:
                r = await run_one(n, pipes[n], ex, lang, llm, verifier, covs[n], gen_llm, tokens)
                r["run"] = run
            except Exception as exc:  # noqa: BLE001
                print(f"[失败] {n} {ex.qid} {lang}: {exc}", flush=True)
                return
            rows.append(r)
            print(
                f"[{len(rows):>3}] {n:<9} {ex.qid:<16} {lang} 要点 {r['coverage']:.2f} "
                f"拒答 {r['not_available']} {r['seconds']}s",
                flush=True,
            )

    await asyncio.gather(*(task(n, ex, lg) for n in names for ex in examples for lg in LANGS))
    rows.sort(key=lambda r: (names.index(r["config"]), r["qid"], r["lang"]))
    save_cache(tok_path, tokens)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = tag or ("smoke" if qids else str(date.today()))
    (OUT / f"batch_{tag}.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1), "utf-8", newline="\n"
    )
    md = OUT / f"batch_{tag}.md"
    md.write_text(render(rows), "utf-8", newline="\n")
    print(f"报告：{md}")
    return 0


ALIASES: dict[str, list[str]] = {}


def main() -> int:
    ap = argparse.ArgumentParser(description="端到端批量评测")
    ap.add_argument("--configs", nargs="*", default=["day6_base", "day6_best", "new"])
    ap.add_argument("--qids", nargs="*")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument(
        "--questions", type=Path, default=QUESTIONS, help="题目文件（留出集 holdout.jsonl）"
    )
    ap.add_argument("--run", type=int, default=0, help="第几次生成：0 沿用原缓存，1/2/3 各自独立")
    ap.add_argument("--tag", help="报告文件名后缀，默认日期")
    ap.add_argument("--langs", nargs="+", choices=["zh", "en"], default=["zh", "en"])
    args = ap.parse_args()
    global LANGS
    LANGS = tuple(args.langs)  # 报告与运行都只用这些语言（第 10 天 R0/R7 只跑英文）
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    ALIASES.update(fetch_aliases())
    kw: dict[str, Any] = {}
    if sys.platform == "win32":
        kw["loop_factory"] = asyncio.SelectorEventLoop  # psycopg 异步需要
    return asyncio.run(
        main_async(
            args.configs,
            args.qids,
            args.concurrency,
            questions=args.questions,
            run=args.run,
            tag=args.tag,
        ),
        **kw,
    )


if __name__ == "__main__":
    raise SystemExit(main())
