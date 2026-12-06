"""第 6 天检索消融：新检索流水线（core/retrieval/pipeline.py）在不同开关下的召回。

    python -m eval.retrieval.retrieval_ablation
        # v2 基线、逐项单开、全开、全开逐项关闭；v1 基线、全开
    python -m eval.retrieval.retrieval_ablation --qids fact-01 location-03 --configs base all
        # 冒烟

判定沿用第 5 天：切块覆盖了标准证据所在的解析块即算召回；同 token 预算（1000 / 2000）比较。
两个口径：「全部」= 预算内所有内容（含父块、附件、提及正文）；「只算命中」= 去掉附件和提及正文。
父块、元素表读本地切分结果（与入库同一份）；查询向量、重排、翻译都有本地缓存。只读 Qdrant。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections import Counter
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

from core.adapters.fakes import FakeElementStore, FakeParentStore
from core.adapters.multi_llm import MultiGatewayLLM
from core.adapters.qdrant_store import QdrantVectorStore
from core.adapters.siliconflow import SiliconFlowEmbedder, SiliconFlowReranker
from core.domain import ChunkSet, Evidence
from core.llm.catalog import cheap_id
from core.retrieval.pipeline import SWITCHES, PipelineConfig, RetrievalPipeline, pack
from eval.common import metrics
from eval.common.dataset import RetrievalExample, load_candidates
from eval.common.library import fetch_aliases
from eval.retrieval.retrieval_eval import (
    CACHE,
    CHUNKS,
    CORPUS_COLLECTION,
    OUT,
    QUESTIONS,
    CachedEmbedder,
    RecordingReranker,
    _key,
    collection_name,
    load_cache,
    load_coverage,
    save_cache,
)

BUDGETS = (1000, 2000)
LANGS = ("zh", "en")
HIT_ROLES = {"hit", "label", "parent"}
NAMES = {
    "translate": "查询翻译",
    "label_lookup": "编号直取",
    "l3_path": "L3 专用检索",
    "level_control": "层级控制",
    "dedupe": "去重",
    "paper_quota": "多论文配额",
    "parent": "父块替换",
    "attachments": "图表附件",
    "reverse_mention": "反向提及",
}


def ablation_configs() -> list[tuple[str, str, PipelineConfig]]:
    """(切分器, 名称, 配置)。v2 跑完整消融，v1 只跑基线和全开作参照。"""
    base = PipelineConfig(translate_model=cheap_id())
    allon = PipelineConfig.all_on(translate_model=cheap_id())
    out = [("v2", "base", base)]
    out += [("v2", f"+{s}", replace(base, **{s: True})) for s in SWITCHES]
    out.append(("v2", "all", allon))
    out += [("v2", f"all-{s}", replace(allon, **{s: False})) for s in SWITCHES]
    out += [("v1", "base", base), ("v1", "all", allon)]
    return out


class CachedLLM:
    """翻译调用按（模型, 提示词）缓存。"""

    def __init__(self, inner: Any, path: Path) -> None:
        self._inner = inner
        self._path = path
        self._cache: dict[str, str] = load_cache(path)

    async def complete(
        self,
        prompt: str,
        *,
        model: str | None = None,
        system: str | None = None,
        temperature: float | None = None,
    ) -> str:
        # 不传 temperature 时键与旧缓存一致
        parts = [model or "", system or "", prompt]
        if temperature is not None:
            parts.append(f"t={temperature}")
        k = _key(*parts)
        if not self._cache.get(k, "").strip():  # 空回答（网关偶发）不缓存，下次重试
            out = await self._inner.complete(
                prompt, model=model, system=system, temperature=temperature
            )
            if not out.strip():
                return out
            self._cache[k] = out
            save_cache(self._path, self._cache)
        return self._cache[k]


def load_stores(chunker: str) -> tuple[FakeParentStore, FakeElementStore]:
    """父块、元素表的内存版，读本地切分结果（与 Postgres 入库内容是同一份）。"""
    parents, elements = FakeParentStore(), FakeElementStore()
    for f in sorted((CHUNKS / chunker).glob("*.json")):
        cs = ChunkSet.model_validate_json(f.read_text("utf-8"))
        for p in cs.parents:
            parents.items[(chunker, p.id)] = p
        for e in cs.elements:
            elements.items[(chunker, e.block_id)] = e
    return parents, elements


async def load_pg_stores() -> tuple[Any, Any]:
    """父块、元素表的 Postgres 版（生产路径）。Windows 上需要 SelectorEventLoop。"""
    from core.adapters.postgres_docs import PostgresElementStore, PostgresParentStore

    return PostgresParentStore(), PostgresElementStore()


def _cov(ev: Evidence, coverage: dict[str, set[str]]) -> set[str]:
    return coverage.get(ev.id) or set(ev.provenance.block_ids or [ev.provenance.block_id])


def score(
    ex: RetrievalExample, res: Any, cfg: PipelineConfig, coverage: dict[str, set[str]]
) -> dict[str, Any]:
    gold = set(ex.gold)
    ranked = [_cov(e, coverage) for e in res.ranked]
    labels = [_cov(e, coverage) for e in res.ranked if e.role == "label"]
    pool = [_cov(e, coverage) for e in res.candidates] + labels
    m: dict[str, Any] = {
        "R@10": metrics.covered_recall(ranked, gold, 10),
        "MRR": metrics.covered_mrr(ranked, gold),
        "nDCG@10": metrics.covered_ndcg(ranked, ex.gold, 10),
        "pool": metrics.covered_recall(pool, gold, None),
    }
    for b in BUDGETS:
        packed = pack(res, b, cfg)
        cov = [_cov(e, coverage) for e in packed]
        hit = [_cov(e, coverage) for e in packed if e.role in HIT_ROLES]
        m[f"R@{b}t"] = metrics.covered_recall(cov, gold, None)
        m[f"Rhit@{b}t"] = metrics.covered_recall(hit, gold, None)
        m[f"n@{b}t"] = len(packed)
        m[f"roles@{b}t"] = dict(Counter(e.role for e in packed))
    return m


async def run_config(
    chunker: str,
    cfg: PipelineConfig,
    examples: list[RetrievalExample],
    shared: dict[str, Any],
) -> list[dict[str, Any]]:
    pipe = RetrievalPipeline(
        embedder=shared["embedder"],
        vector_store=shared[f"vs:{chunker}"],
        reranker=shared["reranker"],
        config=cfg,
        llm=shared["llm"],
        parent_store=shared[f"parents:{chunker}"],
        element_store=shared[f"elements:{chunker}"],
        chunk_fetcher=shared[f"vs:{chunker}"],
        chunker=chunker,
        paper_aliases=shared["aliases"],
    )
    coverage = shared[f"coverage:{chunker}"]
    rows = []
    for ex in examples:
        row: dict[str, Any] = {"qid": ex.qid, "type": ex.qtype}
        for lang in LANGS:
            text = ex.question_zh if lang == "zh" else ex.question_en
            res = await pipe.retrieve(text, {"collection": CORPUS_COLLECTION})
            row[lang] = score(ex, res, cfg, coverage)
            row[f"{lang}_trace"] = {
                "intent": res.route.intent,
                "queries": res.queries,
                **res.trace,
                "top5": [f"{e.role}:{e.id}" for e in res.ranked[:5]],
                "packed2000": [f"{e.role}:{e.id}" for e in pack(res, 2000, cfg)],
            }
        rows.append(row)
    return rows


# --------------------------------------------------------------------------- #
# 报告
# --------------------------------------------------------------------------- #

COLS = ["R@2000t", "Rhit@2000t", "R@1000t", "R@10", "MRR", "nDCG@10", "pool", "n@2000t"]


def agg(rows: list[dict[str, Any]], lang: str, col: str) -> float:
    return metrics.mean([float(r[lang][col]) for r in rows])


def _row(name: str, rows: list[dict[str, Any]], base: list[dict[str, Any]] | None) -> str:
    cells = [name]
    for col in COLS:
        zh, en = agg(rows, "zh", col), agg(rows, "en", col)
        fmt = "{:.1f}" if col.startswith("n@") else "{:.3f}"
        cell = f"{fmt.format(zh)} / {fmt.format(en)}"
        if base is not None and col in ("R@2000t", "Rhit@2000t"):
            dz, de = zh - agg(base, "zh", col), en - agg(base, "en", col)
            cell += f"<br><small>{dz:+.3f} / {de:+.3f}</small>"
        cells.append(cell)
    return "| " + " | ".join(cells) + " |"


def label(name: str) -> str:
    if name in ("base", "all"):
        return {"base": "基线（全关）", "all": "全开"}[name]
    sign, sw = name[0] if name[0] == "+" else "-", name.lstrip("+").removeprefix("all-")
    return f"＋{NAMES[sw]}" if sign == "+" else f"全开 − {NAMES[sw]}"


def render(results: dict[tuple[str, str], list[dict[str, Any]]], n: int) -> str:
    head = (
        "| 配置 | 2000t 召回（全部） | 2000t 召回（只算命中） | 1000t 召回 | R@10 | MRR | "
        "nDCG@10 | 候选池召回 | 2000t 内条数 |\n|" + "---|" * (len(COLS) + 1)
    )
    base = results[("v2", "base")]
    parts = [
        f"# 第 6 天检索消融报告（{date.today()}）",
        f"\n题库 `{QUESTIONS.name}`，计分 {n} 道可答题（证据全是参考文献条目的 3 道引用题不计），"
        "中、英两个问法；每格为「中 / 英」，第二行是相对基线的变化。",
        "\n- **2000t 召回（全部）**：2000 token 预算内所有内容"
        "（命中、编号直取、父块、附件、提及正文）"
        "覆盖到的标准证据占比；**只算命中**：去掉附件和提及正文。",
        "- **R@10 / MRR / nDCG@10**：最终排序（编号直取在最前）；**候选池召回**：送进重排的 50 条"
        "加编号直取，代表召回上限。",
        "- 父块、元素表读本地切分结果；检索只读 Qdrant 集合 `eval_v2_bgem3` / `eval_v1_bgem3`。",
        "\n## 1. 逐项单开（v2，在基线上只打开一项）\n",
        head,
        _row(label("base"), base, None),
    ]
    for s in SWITCHES:
        parts.append(_row(label(f"+{s}"), results[("v2", f"+{s}")], base))
    parts.append(_row(label("all"), results[("v2", "all")], base))
    parts += ["\n## 2. 全开后逐项关闭（看每项在组合里的贡献）\n", head]
    parts.append(_row(label("all"), results[("v2", "all")], base))
    for s in SWITCHES:
        parts.append(_row(label(f"all-{s}"), results[("v2", f"all-{s}")], base))
    parts += ["\n## 3. 切分 v1 作参照\n", head]
    v1b = results[("v1", "base")]
    parts.append(_row("v1 基线", v1b, None))
    parts.append(_row("v1 全开", results[("v1", "all")], v1b))
    parts.append(_row("v2 基线", base, v1b))
    parts.append(_row("v2 全开", results[("v2", "all")], v1b))

    parts.append("\n## 4. 按题型：2000t 召回（全部），中 / 英\n")
    show = ["base"] + [f"+{s}" for s in SWITCHES] + ["all"]
    types = list(dict.fromkeys(r["type"] for r in base))
    parts.append("| 配置 | " + " | ".join(types) + " |\n|" + "---|" * (len(types) + 1))
    for name in show:
        rows = results[("v2", name)]
        cells = []
        for t in types:
            qs = [r for r in rows if r["type"] == t]
            cells.append(f"{agg(qs, 'zh', 'R@2000t'):.2f} / {agg(qs, 'en', 'R@2000t'):.2f}")
        parts.append(f"| {label(name)} | " + " | ".join(cells) + " |")

    parts.append("\n## 5. 全开时 2000t 预算内的内容构成（平均条数，中 / 英）\n")
    allrows = results[("v2", "all")]
    roles = sorted({k for r in allrows for lang in LANGS for k in r[lang]["roles@2000t"]})
    parts.append("| 角色 | 中 | 英 |\n|---|---|---|")
    for role in roles:
        zh = metrics.mean([r["zh"]["roles@2000t"].get(role, 0) for r in allrows])
        en = metrics.mean([r["en"]["roles@2000t"].get(role, 0) for r in allrows])
        parts.append(f"| {role} | {zh:.2f} | {en:.2f} |")
    return "\n".join(parts) + "\n"


async def main_async(qids: list[str] | None, only: list[str] | None) -> int:
    examples = [
        e
        for e in load_candidates(QUESTIONS)
        if e.answerable and e.gold and (not qids or e.qid in qids)
    ]
    CACHE.mkdir(parents=True, exist_ok=True)
    aliases = shared_aliases()
    shared: dict[str, Any] = {
        "embedder": CachedEmbedder(SiliconFlowEmbedder(), CACHE / "embed.json"),
        "reranker": RecordingReranker(SiliconFlowReranker(), CACHE / "rerank.json"),
        "llm": CachedLLM(MultiGatewayLLM(), CACHE / "translate.json"),
        "aliases": aliases,
    }
    for ch in ("v1", "v2"):
        shared[f"vs:{ch}"] = QdrantVectorStore(collection=collection_name(ch))
        shared[f"parents:{ch}"], shared[f"elements:{ch}"] = load_stores(ch)
        shared[f"coverage:{ch}"] = load_coverage(ch)
    results: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for ch, name, cfg in ablation_configs():
        if only and name not in only:
            continue
        rows = await run_config(ch, cfg, examples, shared)
        results[(ch, name)] = rows
        print(
            f"[{ch}] {name:<22} 2000t 召回 zh {agg(rows, 'zh', 'R@2000t'):.3f} "
            f"en {agg(rows, 'en', 'R@2000t'):.3f}",
            flush=True,
        )
    tag = "smoke" if qids or only else str(date.today())
    raw = OUT / f"day6_ablation_{tag}.json"
    raw.write_text(
        json.dumps({f"{c}:{n}": r for (c, n), r in results.items()}, ensure_ascii=False, indent=1),
        "utf-8",
        newline="\n",
    )
    if not (qids or only):
        md = OUT / f"day6_ablation_{tag}.md"
        md.write_text(render(results, len(examples)), "utf-8", newline="\n")
        print(f"报告：{md}")
    print(f"明细：{raw}")
    return 0


_ALIASES: dict[str, list[str]] = {}


def shared_aliases() -> dict[str, list[str]]:
    return _ALIASES


def main() -> int:
    ap = argparse.ArgumentParser(description="第 6 天检索消融")
    ap.add_argument("--qids", nargs="*")
    ap.add_argument("--configs", nargs="*", help="只跑这些配置名（base、all、+translate…）")
    args = ap.parse_args()
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    _ALIASES.update(fetch_aliases())  # 先在 Selector 事件循环里读 Postgres 别名
    return asyncio.run(main_async(args.qids, args.configs))


if __name__ == "__main__":
    raise SystemExit(main())
