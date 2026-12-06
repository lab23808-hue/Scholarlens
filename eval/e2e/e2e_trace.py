"""单题端到端追踪：在线流程每一步做了什么、产出什么、各占多少 token。

    python -m eval.e2e.e2e_trace                                   # 默认 comparison-01 中文
    python -m eval.e2e.e2e_trace --qid location-03 --lang en
    python -m eval.e2e.e2e_trace --budget 3000
        # 指定证据预算（默认按方案 B4 计算）

流程：路由 → 查询翻译 → 各路召回 → RRF 融合 → 重排 → 去重 / 多论文配额 / 编号直取 →
预取父块、附件、提及正文 → 按预算装入 → 组装提示词 → 生成（默认强模型）→
引用校验（deepseek-chat 判官）。
检索用第 6 天流水线（默认「全开 − 父块替换」）；预算扫描给出不同 token 预算下装进去的内容和召回，
用来决定证据预算。token 同时给估算值（项目的 estimate_tokens）和 litellm 计数。
输出 eval/reports/e2e/<qid>_<lang>.md / .json。只读 Qdrant，不写存储。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

from core.adapters.llm_nli import LLMJudgeNLI
from core.adapters.multi_llm import MultiGatewayLLM
from core.adapters.qdrant_store import QdrantVectorStore
from core.adapters.siliconflow import SiliconFlowEmbedder, SiliconFlowReranker
from core.domain import Evidence
from core.llm import prompts
from core.llm.catalog import cheap_id, strong_id
from core.retrieval.pipeline import PipelineConfig, RetrievalPipeline, pack
from core.text.tokens import estimate_tokens
from core.verify.citation import CitationVerifier
from eval.common import metrics
from eval.common.dataset import load_candidates
from eval.common.frozen import FrozenUnderstandingLLM
from eval.common.library import fetch_aliases, short_names
from eval.common.paths import EVAL_DIR
from eval.retrieval.retrieval_ablation import CachedLLM, load_stores
from eval.retrieval.retrieval_eval import (
    CACHE,
    CORPUS_COLLECTION,
    QUESTIONS,
    CachedEmbedder,
    RecordingReranker,
    collection_name,
    load_coverage,
)

OUT = EVAL_DIR / "reports" / "e2e"
GEN_MODEL = strong_id()  # 与线上一致：模型目录的默认强模型
JUDGE_MODEL = cheap_id()  # 模型目录的默认小模型
CAP = 6000  # 方案 B4：快速问答上下文上限
ANSWER_RESERVE = 1000  # 方案 B4：回答预留
SWEEP = (1000, 2000, 3000, 4000, 5000, 6000, 8000)


def real_tokens(text: str) -> int:
    import litellm

    return int(litellm.token_counter(model="deepseek/deepseek-chat", text=text))


def cov(ev: Evidence, coverage: dict[str, set[str]]) -> set[str]:
    return coverage.get(ev.id) or set(ev.provenance.block_ids or [ev.provenance.block_id])


def short(ev: Evidence, names: dict[str, str]) -> str:
    return (
        f"{names.get(ev.provenance.paper_id, ev.provenance.paper_id[:6])}:{ev.id.split(':', 1)[-1]}"
    )


def snippet(text: str, n: int = 90) -> str:
    t = " ".join(text.split())
    return (t[:n] + "…") if len(t) > n else t


def md_table(head: list[str], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c).replace("|", "\\|") for c in r) + " |" for r in rows]
    return "\n".join(out)


async def run(qid: str, lang: str, budget_arg: int | None, no_parent: bool) -> Path:
    ex = next(e for e in load_candidates(QUESTIONS) if e.qid == qid)
    raw = next(json.loads(x) for x in QUESTIONS.read_text("utf-8").splitlines() if f'"{qid}"' in x)
    question = ex.question_zh if lang == "zh" else ex.question_en
    gold = set(ex.gold)
    names = short_names()
    coverage = load_coverage("v2")
    parents, elements = load_stores("v2")
    vs = QdrantVectorStore(collection=collection_name("v2"))
    base_llm = MultiGatewayLLM(default_id=JUDGE_MODEL)
    cfg = PipelineConfig.all_on(translate_model=JUDGE_MODEL)
    if no_parent:
        cfg = replace(cfg, parent=False)
    pipe = RetrievalPipeline(
        embedder=CachedEmbedder(SiliconFlowEmbedder(), CACHE / "embed.json"),
        vector_store=vs,
        reranker=RecordingReranker(SiliconFlowReranker(), CACHE / "rerank.json"),
        config=cfg,
        llm=FrozenUnderstandingLLM(CachedLLM(base_llm, CACHE / "translate.json")),
        parent_store=parents,
        element_store=elements,
        chunk_fetcher=vs,
        chunker="v2",
        paper_aliases=ALIASES,
    )

    def is_gold(ev: Evidence) -> str:
        hit = cov(ev, coverage) & gold
        return "✅ " + ",".join(sorted(b.split(":")[1] for b in hit)) if hit else ""

    md: list[str] = []
    data: dict[str, Any] = {"qid": qid, "lang": lang, "question": question}
    md.append(f"# 端到端追踪：{qid}（{'中文' if lang == 'zh' else '英文'}）")
    md.append(
        f"\n生成：{datetime.now():%Y-%m-%d %H:%M}；检索配置："
        f"{'全开 − 父块替换' if no_parent else '全开'}；集合 `eval_v2_bgem3`；"
        f"生成模型 `{GEN_MODEL}`；校验判官 `{JUDGE_MODEL}`。"
    )
    md.append(f"\n**问题**：{question}")
    md.append(f"\n**标准答案**：{raw.get('gold_answer', '')}")
    md.append("\n**要点**：" + "；".join(raw.get("key_points", [])))
    md.append(
        "\n**标准证据**（" + str(len(gold)) + " 条）：\n"
        + "\n".join(
            f"- `{b}`（{names.get(b.split(':')[0], '')}）：{snippet(ex.quotes.get(b, ''), 160)}"
            for b in ex.gold
        )
    )  # fmt: skip

    # ---- 1–7 检索 ----
    t0 = time.perf_counter()
    res = await pipe.retrieve(question, {"collection": CORPUS_COLLECTION})
    t_ret = time.perf_counter() - t0
    s = res.route.signals

    md.append("\n## 1. 路由（core/retrieval/signals.py，纯规则，0 token）\n")
    md.append(
        md_table(
            ["项", "结果"],
            [
                ["意图", res.route.intent],
                ["编号", ", ".join(x.label for x in s.labels) or "—"],
                ["数值 / 图表 / 引用", f"{s.numeric} / {s.figure} / {s.citation}"],
                ["提到的论文", ", ".join(names.get(p, p) for p in s.papers) or "—"],
                ["语言", s.lang],
                ["命中的规则片段", "；".join(f"{a}「{b}」" for a, b in s.matched) or "—"],
            ],
        )
    )

    md.append("\n## 2. 查询准备（查询翻译，deepseek-chat）\n")
    tr_in = real_tokens(question) + 80 if "en" in res.queries else 0
    md.append(
        md_table(
            ["查询", "内容", "token"],
            [[k, v, real_tokens(v)] for k, v in res.queries.items()],
        )
    )
    md.append(f"\n翻译调用约 {tr_in} 输入 token（含提示词）" if tr_in else "\n英文问题，不翻译。")

    md.append("\n## 3. 各路召回（Qdrant，每路取 100）\n")
    md.append(f"检索层级：{res.trace.get('levels') or '全部'}。各路前 5 条：\n")
    for name, hits in res.paths.items():
        golds = [i + 1 for i, e in enumerate(hits) if cov(e, coverage) & gold]
        md.append(f"\n**{name}**：{len(hits)} 条；命中标准证据的排名：{golds[:8] or '无'}\n")
        md.append(
            md_table(
                ["#", "切块", "分数", "token(估)", "标准证据", "内容"],
                [
                    [i + 1, short(e, names), f"{e.score:.4f}", estimate_tokens(e.text),
                     is_gold(e), snippet(e.text)]
                    for i, e in enumerate(hits[:5])
                ],
            )
        )  # fmt: skip

    md.append(f"\n## 4. RRF 融合（k=60）→ 取前 {cfg.fuse_top} 条送重排\n")
    cand = res.candidates
    cand_tok = sum(estimate_tokens(e.text) for e in cand)
    pool = metrics.covered_recall([cov(e, coverage) for e in cand], gold, None)
    md.append(
        f"候选 {len(cand)} 条，合计约 {cand_tok} token（估算）；候选池召回 {pool:.2f}；"
        f"标准证据在融合排序中的位置："
        f"{[i + 1 for i, e in enumerate(cand) if cov(e, coverage) & gold] or '无'}"
    )

    md.append("\n## 5. 重排（bge-reranker-v2-m3，用原问题）\n")
    rr = res.reranked
    md.append(
        "标准证据在重排后的位置："
        f"{[i + 1 for i, e in enumerate(rr) if cov(e, coverage) & gold] or '无'}。前 10 条：\n"
    )
    md.append(
        md_table(
            ["#", "切块", "重排分", "token(估)", "标准证据", "内容"],
            [[i + 1, short(e, names), f"{e.score:.4f}", estimate_tokens(e.text), is_gold(e),
              snippet(e.text)] for i, e in enumerate(rr[:10])],
        )
    )  # fmt: skip

    md.append("\n## 6. 去重 / 多论文配额 / 编号直取\n")
    md.append(
        f"去重后 {len([e for e in res.ranked if e.role != 'label'])} 条（重排后 {len(rr)} 条）；"
        f"编号直取：{res.trace.get('labels') or '无'}。最终排序前 10 条：\n"
    )
    md.append(
        md_table(
            ["#", "角色", "切块", "token(估)", "标准证据", "内容"],
            [[i + 1, e.role, short(e, names), estimate_tokens(e.text), is_gold(e),
              snippet(e.text)] for i, e in enumerate(res.ranked[:10])],
        )
    )  # fmt: skip

    md.append("\n## 7. 预取扩展（父块 / 图表附件 / 提及正文）\n")
    md.append(
        f"父块 {len(res.parents)} 个（{'已关闭替换' if not cfg.parent else '开启'}）；"
        f"附件挂在 {len(res.attachments)} 条命中上，共 "
        f"{sum(len(v) for v in res.attachments.values())} 个；"
        f"提及正文挂在 {len(res.mention_chunks)} 条命中上，共 "
        f"{sum(len(v) for v in res.mention_chunks.values())} 个。"
        f"检索 1–7 步合计耗时 {t_ret:.1f}s（向量、重排、翻译有缓存时更快）。"
    )

    # ---- 8 预算扫描 ----
    q_tok = real_tokens(question)
    sys_tok = real_tokens(prompts.QA_SYSTEM_PROMPT)
    tmpl_tok = real_tokens(prompts.QA_PROMPT.format(question="", evidence=""))
    plan_budget = CAP - sys_tok - tmpl_tok - q_tok - ANSWER_RESERVE
    budget = budget_arg or plan_budget

    md.append("\n## 8. 按 token 预算装入：预算扫描\n")
    md.append(
        "按最终排序依次放入，放不下的跳过；附件和提及正文在有编号/数值/图表信号时紧跟命中放。"
        "「估算」是项目的 estimate_tokens（中文 1 字 1 token、英文 4 字符 1 token），"
        "「实际」是 litellm 计数。\n"
    )
    sweep_rows = []
    for b in SWEEP:
        p = pack(res, b, cfg)
        est = sum(estimate_tokens(e.text) for e in p)
        real = sum(real_tokens(e.text) for e in p)
        rc = metrics.covered_recall([cov(e, coverage) for e in p], gold, None)
        roles: dict[str, int] = {}
        for e in p:
            roles[e.role] = roles.get(e.role, 0) + 1
        papers = len({e.provenance.paper_id for e in p})
        sweep_rows.append(
            [b, len(p), est, real, f"{real / max(est, 1):.2f}", f"{rc:.2f}", papers,
             ", ".join(f"{k}{v}" for k, v in roles.items())]
        )  # fmt: skip
    md.append(
        md_table(
            ["预算(估)", "条数", "估算 token", "实际 token", "实际/估算", "召回", "论文数", "角色"],
            sweep_rows,
        )
    )
    md.append(
        f"\n**方案 B4 的证据预算**：上限 {CAP} − 系统提示 {sys_tok} − 模板 {tmpl_tok} − "
        f"问题 {q_tok} − 回答预留 {ANSWER_RESERVE} = **{plan_budget}**（实际 token）。"
        f"本次生成使用的预算：**{budget}**"
        + ("（按方案计算）" if not budget_arg else "（命令行指定）")
        + "。注意装入时用的是估算值，见上表「实际/估算」比例。"
    )

    # 逐条累计
    packed = pack(res, budget, cfg)
    acc_est = acc_real = 0
    rows = []
    for i, e in enumerate(packed):
        te, tr = estimate_tokens(e.text), real_tokens(e.text)
        acc_est += te
        acc_real += tr
        rows.append([f"e{i}", e.role, short(e, names), te, tr, acc_est, acc_real, is_gold(e),
                     snippet(e.text, 70)])  # fmt: skip
    md.append(f"\n**预算 {budget} 实际装入的证据**（即送进生成模型的证据，编号 e0…）：\n")
    md.append(
        md_table(
            ["eid", "角色", "切块", "估算", "实际", "累计估算", "累计实际", "标准证据", "内容"],
            rows,
        )
    )
    ctx_recall = metrics.covered_recall([cov(e, coverage) for e in packed], gold, None)
    md.append(f"\n上下文里覆盖的标准证据：{ctx_recall:.2f}")

    # ---- 9 组装提示词 ----
    evidence: dict[str, Evidence] = {}
    for i, e in enumerate(packed):
        c = e.model_copy()
        c.id = f"e{i}"
        evidence[c.id] = c
    ev_text = prompts.format_evidence(evidence)
    user_prompt = prompts.QA_PROMPT.format(question=question, evidence=ev_text)
    p_tok = real_tokens(user_prompt)
    md.append("\n## 9. 组装提示词（core/llm/prompts.py 的 QA_PROMPT）\n")
    md.append(
        md_table(
            ["部分", "实际 token"],
            [
                ["系统提示", sys_tok],
                ["问题", q_tok],
                ["证据（格式化后，含 [eid] 和论文 id）", real_tokens(ev_text)],
                ["模板其余文字", tmpl_tok],
                ["**输入合计**", f"**{sys_tok + p_tok}**"],
            ],
        )
    )
    md.append(
        "\n<details><summary>完整提示词</summary>\n\n```text\n[system]\n"
        + prompts.QA_SYSTEM_PROMPT
        + "\n\n[user]\n"
        + user_prompt
        + "\n```\n</details>"
    )

    # ---- 10 生成 ----
    t0 = time.perf_counter()
    answer = await base_llm.complete(user_prompt, model=GEN_MODEL, system=prompts.QA_SYSTEM_PROMPT)
    t_gen = time.perf_counter() - t0
    a_tok = real_tokens(answer)
    md.append(f"\n## 10. 生成（{GEN_MODEL}）\n")
    md.append(f"耗时 {t_gen:.1f}s；输出 {a_tok} token（回答预留 {ANSWER_RESERVE}）。\n")
    md.append("```text\n" + answer.strip() + "\n```")

    # ---- 11 引用校验 ----
    verifier = CitationVerifier(LLMJudgeNLI(base_llm, model=JUDGE_MODEL), base_llm)
    t0 = time.perf_counter()
    verified = await verifier.verify(answer, evidence)
    t_ver = time.perf_counter() - t0
    md.append("\n## 11. 引用校验（逐句 NLI 判官 + 数字检查，不通过的句子重写一次）\n")
    md.append(
        f"耗时 {t_ver:.1f}s；论断 {len(verified.claims)} 句，"
        f"带引用 {sum(1 for c in verified.claims if c.eids)} 句；"
        f"可信度 trust = {verified.trust:.2f}。\n"
    )
    md.append(
        md_table(
            ["#", "论断", "引用", "最佳证据", "通过", "最佳证据是标准证据"],
            [
                [i + 1, snippet(c.text, 80), ",".join(c.eids) or "—", c.best_eid or "—",
                 "✅" if c.supported else "❌",
                 is_gold(evidence[c.best_eid]) if c.best_eid in evidence else ""]
                for i, c in enumerate(verified.claims)
            ],
        )
    )  # fmt: skip

    # ---- 汇总 ----
    md.append("\n## 12. 汇总\n")
    md.append(
        md_table(
            ["环节", "数据"],
            [
                ["候选池召回 / 上下文召回", f"{pool:.2f} / {ctx_recall:.2f}"],
                ["证据条数 / 证据实际 token", f"{len(packed)} / {real_tokens(ev_text)}"],
                ["生成输入 / 输出 token", f"{sys_tok + p_tok} / {a_tok}"],
                ["引用可信度", f"{verified.trust:.2f}"],
                ["耗时 检索 / 生成 / 校验", f"{t_ret:.1f}s / {t_gen:.1f}s / {t_ver:.1f}s"],
            ],
        )
    )
    md.append("\n答案是否正确需要对照上面的标准答案和要点人工判断（第 9 天再做自动判分）。")

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{qid}_{lang}{'' if no_parent else '_parent'}.md"
    path.write_text("\n".join(md) + "\n", "utf-8", newline="\n")
    data.update(
        {
            "queries": res.queries,
            "packed": [{"eid": f"e{i}", "role": e.role, "id": e.id} for i, e in enumerate(packed)],
            "budget": budget,
            "plan_budget": plan_budget,
            "sweep": sweep_rows,
            "answer": answer,
            "claims": [c.model_dump() for c in verified.claims],
            "trust": verified.trust,
        }
    )
    path.with_suffix(".json").write_text(
        json.dumps(data, ensure_ascii=False, indent=1, default=str), "utf-8", newline="\n"
    )
    return path


ALIASES: dict[str, list[str]] = {}


def main() -> int:
    ap = argparse.ArgumentParser(description="单题端到端追踪")
    ap.add_argument("--qid", default="comparison-01")
    ap.add_argument("--lang", choices=["zh", "en"], default="zh")
    ap.add_argument("--budget", type=int, help="证据预算（估算 token）；默认按方案 B4 计算")
    ap.add_argument("--with-parent", action="store_true", help="打开父块替换（默认关）")
    args = ap.parse_args()
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    ALIASES.update(fetch_aliases())
    path = asyncio.run(run(args.qid, args.lang, args.budget, not args.with_parent))
    print(f"报告：{path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
