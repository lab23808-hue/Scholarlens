"""检索消融：第 6 天续（问题理解、只用英文、点名论文限定、子查询、父块按题型、附件上限）
+ 第 7 天（引用检索、数值行、模式 B）。

    python -m eval.retrieval.retrieval_ablation2
    python -m eval.retrieval.retrieval_ablation2 --qids citation-01 numeric-02 --configs day6b final

与第 6 天消融的区别：
- 证据预算按题型（事实/数值/位置/引用 3500，方法/对比/综述 5000），另附 3500、5000 固定预算；
- 主口径改为「原文召回」：标准证据的引文出现在上下文里即算（解析块口径并列）；
- 父块、元素表、参考文献、数值行读 Postgres，引用图读 Neo4j（生产路径）；
  删去 location-01、citation-02。
- 第 7 天起参考文献条目算可达（标准证据 `:refN` 对应入库的 `:rN`），引用题全部计分。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections import Counter
from dataclasses import replace
from datetime import date
from typing import Any

from core.adapters.multi_llm import MultiGatewayLLM
from core.adapters.qdrant_store import QdrantVectorStore
from core.adapters.siliconflow import SiliconFlowEmbedder, SiliconFlowReranker
from core.llm.catalog import cheap_id
from core.retrieval.pipeline import (
    DAY7_SWITCHES,
    NEW_SWITCHES,
    PipelineConfig,
    RetrievalPipeline,
    RetrievalResult,
    pack,
)
from core.text.tokens import estimate_tokens
from eval.common import metrics
from eval.common.dataset import RetrievalExample, load_candidates
from eval.common.frozen import FrozenUnderstandingLLM
from eval.common.library import fetch_aliases
from eval.retrieval.retrieval_ablation import CachedLLM, _cov, load_pg_stores
from eval.retrieval.retrieval_eval import (
    CACHE,
    CORPUS_COLLECTION,
    OUT,
    QUESTIONS,
    CachedEmbedder,
    RecordingReranker,
    collection_name,
    load_coverage,
)

LANGS = ("zh", "en")
# 「只算命中」：检索直接取回的（不含父块替换以外的扩展：附件、提及正文、数值行所在整表）
HIT_ROLES = {"hit", "label", "parent", "reference", "citing", "row"}
FRONT_ROLES = {"label", "reference", "citing", "row", "row_table"}  # 不经重排、直接排前的
NAMES = {
    "understand": "问题理解",
    "english_only": "只用英文",
    "paper_scope": "点名论文限定",
    "sub_queries": "子查询",
    "parent_by_kind": "父块按题型",
    "attach_limit": "附件上限",
    "citation_graph": "引用检索",
    "numeric_rows": "数值行",
    "citation_expand": "模式 B（引用图扩展）",
}


def configs() -> list[tuple[str, str, PipelineConfig]]:
    kw: dict[str, Any] = {"translate_model": cheap_id(), "understand_model": cheap_id()}
    base = PipelineConfig(**kw)
    best = PipelineConfig.day6_best(**kw)
    day6b = PipelineConfig.day6b(**kw)
    final = PipelineConfig.final(**kw)
    out = [("base", "第 6 天基线（全关）", base), ("day6_best", "第 6 天最佳（全开 − 父块）", best)]
    step = best
    for name in ("understand", "english_only", "paper_scope", "sub_queries"):
        step = replace(step, **{name: True})
        out.append((f"+{name}", f"＋{NAMES[name]}", step))
    step = replace(step, parent=True, parent_by_kind=True)
    out.append(("+parent_by_kind", "＋父块（按题型）", step))
    out.append(("day6b", "＋附件上限（= 第 6 天续方案）", day6b))
    out.append(("+citation_graph", "＋引用检索", replace(day6b, citation_graph=True)))
    out.append(("final", "＋数值行（= 第 7 天方案）", final))
    for name in (*NEW_SWITCHES, *DAY7_SWITCHES):
        off = replace(final, **{name: False})
        if name == "parent_by_kind":
            off = replace(final, parent=False, parent_by_kind=False)
            out.append((f"final-{name}", "第 7 天方案 − 父块", off))
            off2 = replace(final, parent_by_kind=False)
            out.append(("final-parent_all", "第 7 天方案，父块用于所有题型", off2))
            continue
        out.append((f"final-{name}", f"第 7 天方案 − {NAMES[name]}", off))
    out.append(
        ("final+citation_expand", "第 7 天方案 ＋ 模式 B", replace(final, citation_expand=True))
    )
    return out


def score(
    ex: RetrievalExample, res: RetrievalResult, cfg: PipelineConfig, coverage: dict[str, set[str]]
) -> dict[str, Any]:
    gold = set(ex.gold)
    m: dict[str, Any] = {"kind": res.kind, "budget": res.budget}
    front = [_cov(e, coverage) for e in res.ranked if e.role in FRONT_ROLES]
    pool = [_cov(e, coverage) for e in res.candidates] + front
    for sub in res.sub_ranked.values():
        pool += [_cov(e, coverage) for e in sub]
    m["pool"] = metrics.covered_recall(pool, gold, None)
    for tag, b in (("", res.budget), ("@3500", 3500), ("@5000", 5000)):
        packed = pack(res, b, cfg)
        ctx = "\n".join(e.text for e in packed)
        hit_ctx = "\n".join(e.text for e in packed if e.role in HIT_ROLES)
        m[f"Q{tag}"] = metrics.quote_recall(ex.quotes, ctx)
        m[f"B{tag}"] = metrics.covered_recall([_cov(e, coverage) for e in packed], gold, None)
        if not tag:
            m["Qhit"] = metrics.quote_recall(ex.quotes, hit_ctx)
            m["n"] = len(packed)
            m["tokens"] = sum(estimate_tokens(e.text) for e in packed)
            m["roles"] = dict(Counter(e.role for e in packed))
            m["papers"] = len({e.provenance.paper_id for e in packed})
    return m


async def run_config(
    cfg: PipelineConfig, examples: list[RetrievalExample], shared: dict[str, Any]
) -> list[dict[str, Any]]:
    pipe = RetrievalPipeline(
        embedder=shared["embedder"],
        vector_store=shared["vs"],
        reranker=shared["reranker"],
        config=cfg,
        llm=shared["llm"],
        parent_store=shared["parents"],
        element_store=shared["elements"],
        chunk_fetcher=shared["vs"],
        chunker="v2",
        paper_aliases=shared["aliases"],
        reference_store=shared["refs"],
        table_store=shared["tables"],
        graph_store=shared["graph"],
    )
    rows = []
    for ex in examples:
        row: dict[str, Any] = {"qid": ex.qid, "type": ex.qtype}
        for lang in LANGS:
            text = ex.question_zh if lang == "zh" else ex.question_en
            res = await pipe.retrieve(text, {"collection": CORPUS_COLLECTION})
            row[lang] = score(ex, res, cfg, shared["coverage"])
            row[f"{lang}_trace"] = {
                **res.trace,
                "queries": res.queries,
                "packed": [f"{e.role}:{e.id}" for e in pack(res, res.budget, cfg)],
            }
        rows.append(row)
    return rows


COLS = [
    ("Q", "原文召回（按题型预算）"),
    ("Qhit", "原文召回（只算命中）"),
    ("B", "解析块召回"),
    ("Q@3500", "原文召回 @3500"),
    ("Q@5000", "原文召回 @5000"),
    ("pool", "候选池召回"),
    ("n", "条数"),
    ("papers", "论文数"),
]


def agg(rows: list[dict[str, Any]], lang: str, col: str) -> float:
    return metrics.mean([float(r[lang][col]) for r in rows])


def render(results: dict[str, list[dict[str, Any]]], labels: dict[str, str], n: int) -> str:
    base = results.get("day6b") or next(iter(results.values()))
    head = "| 配置 | " + " | ".join(c[1] for c in COLS) + " |\n|" + "---|" * (len(COLS) + 1)
    out = [
        f"# 第 7 天：检索消融（{date.today()}）",
        f"\n计分 {n} 道可答题（删去 location-01、citation-02；第 7 天起参考文献条目可达，"
        "引用题全部计分，所以总分与第 6 天续报告不能直接比），"
        "中、英两个问法，每格「中 / 英」；第二行是相对「第 6 天续方案」的变化。",
        "\n- **原文召回**：标准证据的引文（8 词片段 ≥ 60%）出现在送进模型的证据里即算；"
        "**解析块召回**：按切块覆盖的解析块计（参考文献条目按 ref_id 计）。",
        "- **按题型预算**：问题理解判出的题型（没开问题理解时按规则推断），"
        "事实/数值/位置/引用 3500、方法/对比/综述 5000（估算 token）。",
        "- 父块、元素表、参考文献、数值行读 Postgres，引用图读 Neo4j；"
        "检索只读 Qdrant 集合 `eval_v2_bgem3`。",
        "\n## 1. 逐步叠加\n",
        head,
    ]
    for key, rows in results.items():
        if key.startswith("final") and key != "final":
            continue
        out.append(_row(labels[key], rows, base if key != "day6b" else None))
    out += ["\n## 2. 第 7 天方案逐项关闭 / 打开\n", head]
    for key, rows in results.items():
        if key.startswith("final"):
            out.append(_row(labels[key], rows, base))
    out.append("\n## 3. 按题型：原文召回（按题型预算），中 / 英\n")
    types = list(dict.fromkeys(r["type"] for r in base))
    out.append("| 配置 | " + " | ".join(types) + " |\n|" + "---|" * (len(types) + 1))
    for key, rows in results.items():
        if key.startswith("final") and key not in ("final", "final+citation_expand"):
            continue
        cells = []
        for t in types:
            qs = [r for r in rows if r["type"] == t]
            cells.append(f"{agg(qs, 'zh', 'Q'):.2f} / {agg(qs, 'en', 'Q'):.2f}")
        out.append(f"| {labels[key]} | " + " | ".join(cells) + " |")
    if "final" in results:
        out.append("\n## 4. 第 7 天方案：问题理解判出的题型（按出题题型统计，中 / 英）\n")
        rows = results["final"]
        out.append("| 出题题型 | 判为 |\n|---|---|")
        for t in types:
            c = Counter(r[lang]["kind"] for r in rows if r["type"] == t for lang in LANGS)
            out.append(f"| {t} | " + "，".join(f"{k} {v}" for k, v in c.most_common()) + " |")
        out += _detail(rows)
    return "\n".join(out) + "\n"


def _detail(rows: list[dict[str, Any]]) -> list[str]:
    """引用题、数值题逐题：这一路有没有触发、走哪种情况、有没有降级、标准证据是否进了上下文。"""
    out = [
        "\n## 5. 第 7 天方案：引用题、数值题逐题\n",
        "| 题 | 语言 | 题型 | 这一路 | 条目/行 | 引用段落/整表 | 原文召回 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        if r["type"] not in ("citation", "numeric"):
            continue
        for lang in LANGS:
            tr, m = r[f"{lang}_trace"], r[lang]
            roles = m.get("roles", {})
            if r["type"] == "citation":
                c = tr.get("citation") or {}
                runs = c.get("runs") or [c]
                how = (
                    "；".join(
                        x.get("case", "")
                        + (f"（跳过：{x['skipped']}）" if x.get("skipped") else "")
                        + (
                            f"（库外：{'、'.join(x['missing_works'])}）"
                            if x.get("missing_works")
                            else ""
                        )
                        for x in runs
                    )
                    or "未触发"
                )
                a, b = roles.get("reference", 0), roles.get("citing", 0)
            else:
                rt = tr.get("rows") or {}
                how = (
                    f"跳过：{rt['skipped']}"
                    if rt.get("skipped")
                    else (
                        "、".join(t for t in rt.get("tables", []) if t)
                        or ("命中" if rt else "未触发")
                    )
                )
                a, b = roles.get("row", 0), roles.get("row_table", 0)
            out.append(f"| {r['qid']} | {lang} | {m['kind']} | {how} | {a} | {b} | {m['Q']:.2f} |")
    return out


def _row(name: str, rows: list[dict[str, Any]], base: list[dict[str, Any]] | None) -> str:
    cells = [name]
    for col, _ in COLS:
        zh, en = agg(rows, "zh", col), agg(rows, "en", col)
        fmt = "{:.1f}" if col in ("n", "papers") else "{:.3f}"
        cell = f"{fmt.format(zh)} / {fmt.format(en)}"
        if base is not None and col in ("Q", "B"):
            cell += (
                f"<br><small>{zh - agg(base, 'zh', col):+.3f} / "
                f"{en - agg(base, 'en', col):+.3f}</small>"
            )
        cells.append(cell)
    return "| " + " | ".join(cells) + " |"


async def main_async(qids: list[str] | None, only: list[str] | None) -> int:
    examples = [
        e
        for e in load_candidates(QUESTIONS)
        if e.answerable and e.gold and (not qids or e.qid in qids)
    ]
    CACHE.mkdir(parents=True, exist_ok=True)
    parents, elements = await load_pg_stores()
    from core.adapters.neo4j_graph import Neo4jGraphStore
    from core.adapters.postgres_docs import PostgresReferenceStore
    from core.adapters.postgres_tables import PostgresTableStore

    shared: dict[str, Any] = {
        "embedder": CachedEmbedder(SiliconFlowEmbedder(), CACHE / "embed.json"),
        "reranker": RecordingReranker(SiliconFlowReranker(), CACHE / "rerank.json"),
        "llm": FrozenUnderstandingLLM(CachedLLM(MultiGatewayLLM(), CACHE / "translate.json")),
        "aliases": ALIASES,
        "vs": QdrantVectorStore(collection=collection_name("v2")),
        "parents": parents,
        "elements": elements,
        "refs": PostgresReferenceStore(),
        "tables": PostgresTableStore(),
        "graph": Neo4jGraphStore(),
        "coverage": load_coverage("v2"),
    }
    results: dict[str, list[dict[str, Any]]] = {}
    labels: dict[str, str] = {}
    for key, name, cfg in configs():
        if only and key not in only:
            continue
        rows = await run_config(cfg, examples, shared)
        results[key], labels[key] = rows, name
        print(
            f"{key:<22} 原文召回 zh {agg(rows, 'zh', 'Q'):.3f} en {agg(rows, 'en', 'Q'):.3f}  "
            f"解析块 zh {agg(rows, 'zh', 'B'):.3f} en {agg(rows, 'en', 'B'):.3f}",
            flush=True,
        )
    tag = "smoke" if qids or only else str(date.today())
    (OUT / f"day7_ablation_{tag}.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=1), "utf-8", newline="\n"
    )
    md = OUT / f"day7_ablation_{tag}.md"
    md.write_text(render(results, labels, len(examples)), "utf-8", newline="\n")
    print(f"报告：{md}")
    return 0


ALIASES: dict[str, list[str]] = {}


def main() -> int:
    ap = argparse.ArgumentParser(description="检索消融（第 6 天续 + 第 7 天）")
    ap.add_argument("--qids", nargs="*")
    ap.add_argument("--configs", nargs="*")
    args = ap.parse_args()
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    ALIASES.update(fetch_aliases())
    kw: dict[str, Any] = {}
    if sys.platform == "win32":
        kw["loop_factory"] = asyncio.SelectorEventLoop  # psycopg 异步需要
    return asyncio.run(main_async(args.qids, args.configs), **kw)


if __name__ == "__main__":
    raise SystemExit(main())
