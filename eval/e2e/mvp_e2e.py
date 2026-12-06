"""R0 = 真正的 MVP（提交 3dca452）端到端，用现在的判官打分（同一把尺子）。

    python -m eval.e2e.mvp_e2e                 # 调参集 + 留出集，英文

检索在 MVP 代码上重放（`../mvp_3dca452/mvp_replay.py`），
结果在 eval/reports/mvp/evidence_*_en.json：
旧 IR → v1 多粒度切分 + LLM 上下文前缀 → 哈希稀疏 + bge-m3 → RRF → 重排取前 10，无预算、无组装。
这里只做：MVP 提示词（= QA_PROMPT_V1 / QA_SYSTEM_PROMPT_V1）+ Opus 生成
→ 引用校验 V1–V6 → 要点判官 kp-v3。
解析块召回不算（MVP 的旧 IR 块编号与现在的不同），原文召回照算（按引文文本，与切分无关）。
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from typing import Any

from core.adapters.llm_nli import LLMJudgeNLI
from core.adapters.multi_llm import MultiGatewayLLM
from core.domain import Evidence
from core.ingest.schema import Provenance
from core.llm import prompts, usage
from core.verify.citation import CitationVerifier
from eval.common import metrics
from eval.common.dataset import RetrievalExample, load_candidates
from eval.common.paths import EVAL_DIR
from eval.e2e.e2e_eval import (
    GEN_MODEL,
    JUDGE_MODEL,
    OUT,
    _record_tokens,
    judge,
    render,
)
from eval.retrieval.retrieval_ablation import CachedLLM
from eval.retrieval.retrieval_eval import CACHE, QUESTIONS, _key, load_cache, save_cache

MVP = EVAL_DIR / "reports" / "mvp"
HOLDOUT = EVAL_DIR / "reports" / "questions" / "holdout.jsonl"


def _evidence(items: list[dict[str, Any]]) -> dict[str, Evidence]:
    return {
        it["eid"]: Evidence(
            id=it["eid"],
            text=it["text"],
            score=it["score"],
            provenance=Provenance(paper_id=it["paper_id"], block_id=it["block_id"]),
            section_path=it.get("section_path") or [],
        )
        for it in items
    }


async def run_one(
    ex: RetrievalExample,
    items: list[dict[str, Any]],
    llm: Any,
    gen_llm: Any,
    verifier: CitationVerifier,
    tokens: dict[str, int],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    question = ex.question_en
    evidence = _evidence(items)
    user_prompt = prompts.QA_PROMPT_V1.format(
        question=question, evidence=prompts.format_evidence(evidence)
    )
    system = prompts.QA_SYSTEM_PROMPT_V1
    acc = usage.start()
    answer = await gen_llm.complete(user_prompt, model=GEN_MODEL, system=system)
    _record_tokens(tokens, acc, system, user_prompt)
    fallback = False
    if not answer.strip():
        # 网关 content_filter：MVP 旧系统提示词放在 system 角色 + 长证据时稳定触发（12-04 实测，
        # 同样的文字放进用户消息就正常）。与 final 的兜底同类：只挪位置，措辞一字不改。
        fallback = True
        merged = system + "\n\n" + user_prompt
        acc = usage.start()
        answer = await gen_llm.complete(merged, model=GEN_MODEL)
        _record_tokens(tokens, acc, "", merged)
    ctx = "\n".join(e.text for e in evidence.values())
    verified = await verifier.verify(answer, evidence)
    j = await judge(llm, ex, question, answer)
    j2 = await judge(llm, ex, question, verified.answer) if verified.answer_raw else j
    actual = tokens.get(_key(GEN_MODEL, system, user_prompt))
    if fallback:
        actual = tokens.get(_key(GEN_MODEL, "", system + "\n\n" + user_prompt))
    return {
        "config": "mvp",
        "qid": ex.qid,
        "type": ex.qtype,
        "lang": "en",
        "answerable": ex.answerable,
        "kind": "-",
        "budget": 0,
        "n_evidence": len(evidence),
        "input_tokens": None,
        "block_recall": None,
        "quote_recall": metrics.quote_recall(ex.quotes, ctx) if ex.quotes else None,
        "actual_input_tokens": actual,
        "over_cap": None,
        "answer": answer,
        "answer_verified": verified.answer,
        "rewritten": verified.answer_raw is not None,
        "coverage_rewritten": j2["coverage"],
        "trust": verified.trust,
        "trust_cited": verified.trust_cited,
        "missing_citation": verified.missing_citation,
        "invalid_citations": verified.invalid_citations,
        "claims": [
            c.model_dump(include={"text", "eids", "score", "label", "numbers_ok", "supported"})
            for c in verified.claims
        ],
        "evidence": {
            eid: {"paper": ev.provenance.paper_id, "text": ev.text} for eid, ev in evidence.items()
        },  # fmt: skip
        "coverage": j["coverage"],
        "verdicts": j["verdicts"],
        "not_available": j["not_available"],
        "refused": prompts.is_refusal(answer),
        "fallback": fallback,
        "seconds": round(time.perf_counter() - t0, 1),
        "run": 1,
    }


async def main_async() -> int:
    base_llm = MultiGatewayLLM(default_id=JUDGE_MODEL)
    llm = CachedLLM(base_llm, CACHE / "e2e_llm.json")
    gen_llm = CachedLLM(base_llm, CACHE / "e2e_gen_run1.json")
    verifier = CitationVerifier(LLMJudgeNLI(llm, model=JUDGE_MODEL), llm)  # type: ignore[arg-type]
    tok_path = CACHE / "e2e_gen_tokens.json"
    tokens: dict[str, int] = load_cache(tok_path)
    sem = asyncio.Semaphore(4)
    for name, qpath, tag in (("tune", QUESTIONS, "r0_en"), ("holdout", HOLDOUT, "r0_en_holdout")):
        ev = json.loads((MVP / f"evidence_{name}_en.json").read_text("utf-8"))
        examples = load_candidates(qpath)
        rows: list[dict[str, Any]] = []

        async def task(
            ex: RetrievalExample, ev: dict[str, Any] = ev, rows: list[dict[str, Any]] = rows
        ) -> None:
            async with sem:
                try:
                    r = await run_one(ex, ev[ex.qid], llm, gen_llm, verifier, tokens)
                except Exception as exc:  # noqa: BLE001
                    print(f"[失败] mvp {ex.qid}: {exc}", flush=True)
                    return
                rows.append(r)
                print(f"[{len(rows):>3}] mvp {ex.qid:<16} 要点 {r['coverage']:.2f}", flush=True)

        await asyncio.gather(*(task(ex) for ex in examples))
        rows.sort(key=lambda r: r["qid"])
        save_cache(tok_path, tokens)
        (OUT / f"batch_{tag}.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=1), "utf-8", newline="\n"
        )
        (OUT / f"batch_{tag}.md").write_text(render(rows), "utf-8", newline="\n")
        print(f"报告：{OUT / f'batch_{tag}.md'}")
    return 0


def main() -> int:
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    import eval.e2e.e2e_eval as e2e

    e2e.LANGS = ("en",)  # 报告只出英文列
    return asyncio.run(main_async())


if __name__ == "__main__":
    raise SystemExit(main())
