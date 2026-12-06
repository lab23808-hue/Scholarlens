"""检索评测（第 5 天 5.1/5.2）：按解析块判定召回，v1/v2 切分在同一 token 预算下比较。

    python -m eval.retrieval.retrieval_eval                       # v1、v2 两个集合全量 + 对比表
    python -m eval.retrieval.retrieval_eval --chunkers v2 --qids fact-01 numeric-02   # 冒烟

流程：每道可答题的中、英两个问法各走一次 core 的 HybridRetriever（稠密 + 稀疏 → RRF →
bge-reranker 重排；数值行、引用图两路不开），同时记下重排前（融合后前 50）和重排后的排序。
每个切块覆盖的解析块从本地切分结果读取（`eval/corpus/chunks/<v>/`，与入库时同一份），
命中标准证据块即算召回。查询向量与重排结果有本地缓存，重跑不再计费。只读 Qdrant，不写存储。
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from core.adapters.bm25_sparse import LexicalSparseEncoder
from core.adapters.qdrant_store import QdrantVectorStore
from core.adapters.siliconflow import SiliconFlowEmbedder, SiliconFlowReranker
from core.config import settings
from core.domain import Evidence, Query
from core.ingest.schema import PaperIR
from core.retrieval.hybrid import HybridRetriever
from core.text.tokens import estimate_tokens
from eval.common import metrics
from eval.common.dataset import RetrievalExample, load_candidates
from eval.common.paths import EVAL_DIR
from eval.corpus_tools.corpus_cli import collection_name as corpus_collection_name

ROOT = EVAL_DIR
QUESTIONS = ROOT / "reports" / "questions" / "candidates.jsonl"
CHUNKS = ROOT / "corpus" / "chunks"
IR = ROOT / "corpus" / "ir"
OUT = ROOT / "reports" / "retrieval"
CACHE = OUT / ".cache"
CORPUS_COLLECTION = "eval-longctx"  # payload 里的文献库名
FUSE_TOP = 50
BUDGETS = (1000, 2000)
STAGES = ("pre", "post")  # 重排前 / 重排后
LANGS = ("zh", "en")


def collection_name(chunker: str) -> str:
    return corpus_collection_name(chunker, settings.embedding_model)


def _key(*parts: str) -> str:
    return hashlib.sha1("\x1f".join(parts).encode("utf-8")).hexdigest()


def save_cache(path: Path, data: Any) -> None:
    """先写临时文件再替换，进程中途被结束也不会留下半截 JSON。

    Windows 上并发任务同时替换同一个文件会偶发「拒绝访问」，短暂等待后重试。
    """
    import time

    tmp = path.with_suffix(f"{path.suffix}.{id(data)}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), "utf-8", newline="\n")
    for attempt in range(10):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            time.sleep(0.05 * (attempt + 1))
    tmp.unlink(missing_ok=True)  # 这次没写成，下次写缓存时会带上


def load_cache(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text("utf-8"))
    except json.JSONDecodeError:
        print(f"[提示] 缓存 {path.name} 损坏，重新开始", file=sys.stderr)
        return {}
    return data if isinstance(data, dict) else {}


# --------------------------------------------------------------------------- #
# 切块 → 覆盖的解析块
# --------------------------------------------------------------------------- #


def _v1_section_blocks(paper: PaperIR) -> dict[str, set[str]]:
    """v1 的整节块（L1）只记了第一个来源块；按 v1 切分器同样的分组还原它覆盖的全部块。"""
    by_section: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for b in paper.blocks:
        if b.type in ("text", "caption"):
            by_section[tuple(b.section_path)].append(b.id)
    return {
        f"{paper.paper_id}:L1:{i}": set(ids)
        for i, (path, ids) in enumerate(by_section.items())
        if path
    }


def load_coverage(chunker: str) -> dict[str, set[str]]:
    """chunk_id → 它覆盖的解析块。L0（标题 + 摘要）记为 `<paper>:abstract`。"""
    cov: dict[str, set[str]] = {}
    for f in sorted((CHUNKS / chunker).glob("*.json")):
        d = json.loads(f.read_text("utf-8"))
        pid = d["paper_id"]
        for c in d["chunks"]:
            prov = c["provenance"]
            blocks = set(prov.get("block_ids") or []) | {prov["block_id"]}
            if "__paper__" in blocks:
                blocks = {f"{pid}:abstract"}
            cov[c["id"]] = blocks
        if chunker == "v1":
            paper = PaperIR.model_validate_json((IR / f"{pid}.json").read_text("utf-8"))
            cov.update(_v1_section_blocks(paper))
    return cov


# --------------------------------------------------------------------------- #
# 带缓存的嵌入器 / 记录重排前排序的重排器（只包装 core 的实现）
# --------------------------------------------------------------------------- #


class CachedEmbedder:
    """稠密向量按（模型, 文本）缓存；稀疏向量是本地词法编码，直接重算。"""

    def __init__(self, inner: SiliconFlowEmbedder, path: Path) -> None:
        self._inner = inner
        self._path = path
        self._cache: dict[str, list[float]] = load_cache(path)
        self._sparse = LexicalSparseEncoder()  # 与 SiliconFlowEmbedder 同一个本地编码器，不计费
        # 缓存键用实际模型（第 10 天换模型消融）；默认模型的键与以前一致
        self._model = getattr(inner, "_model", settings.embedding_model)

    async def embed(self, texts: list[str]) -> list[tuple[list[float], dict[int, float]]]:
        keys = [_key(self._model, t) for t in texts]
        todo = [t for t, k in zip(texts, keys, strict=True) if k not in self._cache]
        if todo:
            fresh = await self._inner.embed(todo)
            for t, (dense, _) in zip(todo, fresh, strict=True):
                self._cache[_key(self._model, t)] = dense
            save_cache(self._path, self._cache)
        return [(self._cache[k], self._sparse.encode(t)) for t, k in zip(texts, keys, strict=True)]


class RecordingReranker:
    """记下送进重排的候选（即重排前排序），重排结果按（模型, 查询, 候选）缓存。"""

    def __init__(self, inner: SiliconFlowReranker, path: Path, namespace: str = "") -> None:
        self._inner = inner
        self._path = path
        self._cache: dict[str, list[list[float]]] = load_cache(path)
        self.last_candidates: list[Evidence] = []
        # 键 = 实际模型 + 命名空间（换切分的集合里块 id 相同但内容不同）；默认与以前一致
        model = getattr(inner, "_model", settings.reranker_model)
        self._ns = f"{namespace}|{model}" if namespace else model

    async def rerank(self, query: str, candidates: list[Evidence], top_k: int) -> list[Evidence]:
        self.last_candidates = [c.model_copy() for c in candidates]
        k = _key(self._ns, query, *(c.id for c in candidates), str(top_k))
        if k not in self._cache:
            pos = {id(c): i for i, c in enumerate(candidates)}
            ranked = await self._inner.rerank(query, list(candidates), top_k)
            self._cache[k] = [[pos[id(e)], e.score] for e in ranked]
            save_cache(self._path, self._cache)
        out: list[Evidence] = []
        for idx, score in self._cache[k]:
            ev = candidates[int(idx)].model_copy()
            ev.score = float(score)
            out.append(ev)
        return out


# --------------------------------------------------------------------------- #
# 单次排序的指标
# --------------------------------------------------------------------------- #


@dataclass
class Ranking:
    ids: list[str]
    covered: list[set[str]]
    tokens: list[int]
    texts: list[str]
    scores: list[float]


def _ranking(evs: list[Evidence], coverage: dict[str, set[str]]) -> Ranking:
    return Ranking(
        ids=[e.id for e in evs],
        covered=[
            coverage.get(e.id) or set(e.provenance.block_ids or [e.provenance.block_id])
            for e in evs
        ],
        tokens=[estimate_tokens(e.text) for e in evs],
        texts=[e.text for e in evs],
        scores=[e.score for e in evs],
    )


def score_ranking(r: Ranking, ex: RetrievalExample) -> dict[str, Any]:
    gold = set(ex.gold)
    m: dict[str, Any] = {
        "R@5": metrics.covered_recall(r.covered, gold, 5),
        "R@10": metrics.covered_recall(r.covered, gold, 10),
        "Hit@5": metrics.covered_hit(r.covered, gold, 5),
        "MRR": metrics.covered_mrr(r.covered, gold),
        "nDCG@10": metrics.covered_ndcg(r.covered, ex.gold, 10),
        "first_hit": metrics.first_hit_rank(r.covered, gold),
        "R@50": metrics.covered_recall(r.covered, gold, None),
    }
    for b in BUDGETS:
        kept = metrics.budget_cut(r.tokens, b)
        cov = [r.covered[i] for i in kept]
        m[f"R@{b}t"] = metrics.covered_recall(cov, gold, None)
        m[f"Red@{b}t"] = metrics.redundancy(cov)
        m[f"n@{b}t"] = len(kept)
    return m


METRIC_COLS = [
    "R@5",
    "R@10",
    "Hit@5",
    "MRR",
    "nDCG@10",
    "R@1000t",
    "R@2000t",
    "Red@1000t",
    "Red@2000t",
    "n@1000t",
    "n@2000t",
    "R@50",
]


# --------------------------------------------------------------------------- #
# 跑一个集合
# --------------------------------------------------------------------------- #


@dataclass
class RunResult:
    chunker: str
    collection: str
    per_question: list[dict[str, Any]] = field(default_factory=list)


async def run_collection(chunker: str, examples: list[RetrievalExample]) -> RunResult:
    CACHE.mkdir(parents=True, exist_ok=True)
    collection = collection_name(chunker)
    coverage = load_coverage(chunker)
    all_blocks = set().union(*coverage.values()) if coverage else set()
    reranker = RecordingReranker(SiliconFlowReranker(), CACHE / "rerank.json")
    retriever = HybridRetriever(
        embedder=CachedEmbedder(SiliconFlowEmbedder(), CACHE / "embed.json"),
        vector_store=QdrantVectorStore(collection=collection),
        reranker=reranker,
        recall_limit=100,
        fuse_top=FUSE_TOP,
    )
    res = RunResult(chunker=chunker, collection=collection)
    for ex in examples:
        row: dict[str, Any] = {
            "qid": ex.qid,
            "type": ex.qtype,
            "answerable": ex.answerable,
            "gold": ex.gold,
            "unreachable": ex.unreachable,
            "missing_in_chunks": sorted(b for b in ex.gold if b not in all_blocks),
        }
        for lang in LANGS:
            text = ex.question_zh if lang == "zh" else ex.question_en
            post = await retriever.retrieve(
                Query(text=text, filters={"collection": CORPUS_COLLECTION}, top_k=FUSE_TOP)
            )
            pre = reranker.last_candidates
            for stage, evs in (("pre", pre), ("post", post)):
                r = _ranking(evs, coverage)
                entry: dict[str, Any] = {
                    "top": [
                        {
                            "id": i,
                            "score": round(s, 4),
                            "covered": sorted(c),
                            "tokens": t,
                            "text": x[:300],
                        }
                        for i, s, c, t, x in zip(
                            r.ids, r.scores, r.covered, r.tokens, r.texts, strict=True
                        )
                    ],
                }
                if ex.answerable and ex.gold:
                    entry["metrics"] = score_ranking(r, ex)
                row[f"{lang}_{stage}"] = entry
        res.per_question.append(row)
        print(
            f"  [{chunker}] {ex.qid:<16} "
            + "  ".join(
                f"{lang}:R@10={row[f'{lang}_post'].get('metrics', {}).get('R@10', '-')}"
                for lang in LANGS
            ),
            flush=True,
        )
    return res


# --------------------------------------------------------------------------- #
# 汇总与报告
# --------------------------------------------------------------------------- #


def scored(res: RunResult) -> list[dict[str, Any]]:
    return [q for q in res.per_question if "metrics" in q.get("zh_post", {})]


def aggregate(rows: list[dict[str, Any]], lang: str, stage: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for col in METRIC_COLS:
        out[col] = metrics.mean([float(q[f"{lang}_{stage}"]["metrics"][col]) for q in rows])
    return out


def _fmt(v: float, col: str) -> str:
    return f"{v:.1f}" if col.startswith("n@") else f"{v:.3f}"


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def render_report(res: RunResult, examples: dict[str, RetrievalExample]) -> str:
    rows = scored(res)
    excluded = [q for q in res.per_question if q["answerable"] and "metrics" not in q["zh_post"]]
    parts = [
        f"# 检索基线：{res.chunker}（集合 `{res.collection}`）",
        f"\n生成：{date.today()}；题库 `{QUESTIONS.relative_to(ROOT.parent)}`；"
        f"计分题 {len(rows)} 道"
        f"（可答且有可达证据）。稠密 + 稀疏 → RRF 前 {FUSE_TOP} → bge-reranker 重排。",
        "\n口径：R@k 按条数；R@1000t / R@2000t 为同 token 预算（按排序放入，放不下的跳过）；"
        "Red 为预算内冗余率；n 为预算内切块数；R@50 为重排前的召回上限。",
        "\n## 1. 总表\n",
        _table(
            ["语言", "阶段"] + METRIC_COLS,
            [
                [lang, {"pre": "重排前", "post": "重排后"}[stage]]
                + [_fmt(v, c) for c, v in aggregate(rows, lang, stage).items()]
                for lang in LANGS
                for stage in STAGES
            ],
        ),
        "\n## 2. 按题型（重排后）\n",
    ]
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for q in rows:
        by_type[q["type"]].append(q)
    type_cols = ["R@10", "MRR", "R@1000t", "R@2000t"]
    parts.append(
        _table(
            ["题型", "题数"] + [f"{lang} {c}" for lang in LANGS for c in type_cols],
            [
                [t, str(len(qs))]
                + [f"{aggregate(qs, lang, 'post')[c]:.3f}" for lang in LANGS for c in type_cols]
                for t, qs in by_type.items()
            ],
        )
    )
    parts.append("\n## 3. 每题明细（重排后；首中 = 第一个命中证据的排名，括号内为重排前）\n")
    detail = []
    for q in rows:
        cells = [q["qid"], str(len(q["gold"]))]
        for lang in LANGS:
            m, mp = q[f"{lang}_post"]["metrics"], q[f"{lang}_pre"]["metrics"]
            cells += [
                f"{m['R@10']:.2f}",
                f"{m['R@2000t']:.2f}",
                f"{m['first_hit'] or '-'}（{mp['first_hit'] or '-'}）",
            ]
        detail.append(cells)
    parts.append(
        _table(
            [
                "题",
                "证据数",
                "zh R@10",
                "zh R@2000t",
                "zh 首中",
                "en R@10",
                "en R@2000t",
                "en 首中",
            ],
            detail,
        )
    )
    if excluded:
        parts.append(
            "\n不计分的可答题（标准证据全是参考文献条目，归第 7 天引用图）："
            + "、".join(q["qid"] for q in excluded)
        )
    missing = [q for q in res.per_question if q["missing_in_chunks"]]
    if missing:
        parts.append("\n标准证据块不在任何切块里（切分丢了或标注 id 有误）：")
        parts += [f"- {q['qid']}：{', '.join(q['missing_in_chunks'])}" for q in missing]
    parts.append("\n## 4. 失败清单（重排后 2000 token 预算内仍有证据没召回）\n")
    for q in rows:
        for lang in LANGS:
            post = q[f"{lang}_post"]
            if post["metrics"]["R@2000t"] >= 1.0:
                continue
            ex = examples[q["qid"]]
            got: set[str] = set()
            kept = metrics.budget_cut([t["tokens"] for t in post["top"]], 2000)
            for i in kept:
                got |= set(post["top"][i]["covered"])
            miss = [b for b in q["gold"] if b not in got]
            pre_rank = q[f"{lang}_pre"]["metrics"]["first_hit"]
            q_text = ex.question_zh if lang == "zh" else ex.question_en
            top1 = post["top"][0] if post["top"] else None
            parts.append(f"### {q['qid']}（{lang}）\n\n- 问题：{q_text}")
            parts.append(
                f"- 重排前首中：{pre_rank or '前 50 内没有'}；"
                f"重排后首中：{post['metrics']['first_hit'] or '没有'}"
            )
            for b in miss:
                parts.append(f"- 未召回 `{b}`：{ex.quotes.get(b, '')[:300]}")
            if top1:
                parts.append(f"- 重排后第 1：`{top1['id']}` {top1['text'][:200]!r}")
            parts.append("")
    return "\n".join(parts) + "\n"


def render_compare(results: list[RunResult]) -> str:
    parts = [
        f"# 检索基线对比：{' vs '.join(r.chunker for r in results)}",
        f"\n生成：{date.today()}；两个集合用同一题库、同一检索流程、同一 token 预算。\n",
    ]
    for stage in STAGES:
        parts.append(f"\n## {'重排后' if stage == 'post' else '重排前'}\n")
        parts.append(
            _table(
                ["切分", "语言"] + METRIC_COLS,
                [
                    [r.chunker, lang]
                    + [_fmt(v, c) for c, v in aggregate(scored(r), lang, stage).items()]
                    for lang in LANGS
                    for r in results
                ],
            )
        )
    parts.append("\n## 按题型（重排后，R@2000t，zh / en）\n")
    types = list(dict.fromkeys(q["type"] for q in scored(results[0])))
    rows = []
    for t in types:
        cells = [t]
        for r in results:
            qs = [q for q in scored(r) if q["type"] == t]
            cells.append(
                " / ".join(f"{aggregate(qs, lang, 'post')['R@2000t']:.3f}" for lang in LANGS)
            )
        rows.append(cells)
    parts.append(_table(["题型"] + [r.chunker for r in results], rows))
    return "\n".join(parts) + "\n"


async def main_async(chunkers: list[str], qids: list[str] | None) -> int:
    examples = load_candidates(QUESTIONS)
    if qids:
        examples = [e for e in examples if e.qid in set(qids)]
    by_id = {e.qid: e for e in examples}
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "smoke" if qids else str(date.today())
    results: list[RunResult] = []
    for ch in chunkers:
        print(f"== {ch}（{collection_name(ch)}）{len(examples)} 题", flush=True)
        res = await run_collection(ch, examples)
        results.append(res)
        stem = OUT / f"{ch}_{tag}"
        stem.with_suffix(".json").write_text(
            json.dumps(res.per_question, ensure_ascii=False, indent=1), "utf-8", newline="\n"
        )
        stem.with_suffix(".md").write_text(render_report(res, by_id), "utf-8", newline="\n")
        print(f"报告：{stem.with_suffix('.md')}")
    if len(results) > 1:
        cmp = OUT / f"compare_{'_'.join(chunkers)}_{tag}.md"
        cmp.write_text(render_compare(results), "utf-8", newline="\n")
        print(f"对比：{cmp}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="检索评测：按解析块判定召回")
    ap.add_argument("--chunkers", nargs="+", default=["v1", "v2"])
    ap.add_argument("--qids", nargs="*", help="只跑这些题（冒烟用）")
    args = ap.parse_args()
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    return asyncio.run(main_async(args.chunkers, args.qids))


if __name__ == "__main__":
    raise SystemExit(main())
