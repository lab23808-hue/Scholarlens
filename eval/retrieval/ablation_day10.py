"""第 10 天消融（方案 10.1）：只评检索，冻结问题理解 → 确定性。

    python -m eval.retrieval.ablation_day10 chunks
        # X2：按 250 / 350 / 450 重切；另有当前代码重切
    python -m eval.retrieval.ablation_day10 check          # 默认尺寸重切的正文块 = 现有 v2
    python -m eval.retrieval.ablation_day10 prefix
        # X4：v2 子块加 LLM 英文上下文前缀（有缓存）
    python -m eval.retrieval.ablation_day10 index t250 ...
        # 建向量集合（只写 Qdrant，不动 Postgres / Neo4j）
    python -m eval.retrieval.ablation_day10 run [--only ...] [--qids ...]

- 所有配置都用 `PipelineConfig.day8()`，只换一个因素：切分（X2）、前缀（X4）、稠密模型（X6）、
  重排（X7），预算倍数（X8）在同一次检索结果上按 0.7 / 1.0 / 1.3 倍预算装箱。
- 父块、元素表读**本地切分文件**（每个变体一份，基线 v2 也读本地，口径一致）；
  参考文献、数值行、引用图读 Postgres / Neo4j（与切分无关）。
- 入库只写向量：Indexer 不给 LLM、父块和元素表，参考文献从库里读出来只用于给块标 cites。
- 采纳规则（方案 10.1，事先定）：原文召回中英都 +0.02 以上，且变差的题数 ≤ 变好的一半。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

from core.adapters.fakes import FakeElementStore, FakeParentStore
from core.adapters.multi_llm import MultiGatewayLLM
from core.adapters.qdrant_store import QdrantVectorStore
from core.adapters.siliconflow import SiliconFlowEmbedder, SiliconFlowReranker
from core.config import settings
from core.domain import ChunkSet, Evidence, Granularity
from core.llm.catalog import cheap_id
from core.retrieval.pipeline import PipelineConfig, RetrievalPipeline, RetrievalResult, pack
from core.text.tokens import estimate_tokens
from eval.common import metrics
from eval.common.dataset import RetrievalExample, load_candidates
from eval.common.frozen import FrozenUnderstandingLLM
from eval.common.library import fetch_aliases
from eval.corpus_tools.corpus_cli import COLLECTION, load_ir
from eval.corpus_tools.corpus_cli import collection_name as corpus_collection_name
from eval.retrieval.retrieval_ablation import CachedLLM, _cov
from eval.retrieval.retrieval_ablation2 import FRONT_ROLES, HIT_ROLES, LANGS
from eval.retrieval.retrieval_eval import (
    CACHE,
    CHUNKS,
    CORPUS_COLLECTION,
    OUT,
    QUESTIONS,
    CachedEmbedder,
    RecordingReranker,
    load_coverage,
)

QWEN_EMB = "Qwen/Qwen3-Embedding-4B"
QWEN_RR = "Qwen/Qwen3-Reranker-4B"
QWEN_DIMS = 1024  # 与 bge-m3 同维，集合结构不变
# Qwen3-Embedding 官方建议查询侧加任务说明，文档侧不加
QWEN_INSTRUCT = (
    "Instruct: Given a question about long-context LLM research papers, "
    "retrieve passages that answer the question\nQuery: "
)
SIZE_KEYS = ("CHUNK_MIN", "CHUNK_TARGET", "CHUNK_MAX", "TAIL_MERGE_MAX")
SIZES = {"t250": 250, "t350": 350, "t450": 450}  # 现状 v2 目标 300（150–450）
SCALES = (0.7, 1.0, 1.3)

# 变体：切分目录、嵌入模型（None = 默认 bge-m3）
VARIANTS: dict[str, dict[str, Any]] = {
    "v2": {"dir": "v2", "emb": None},
    "v1": {"dir": "v1", "emb": None},  # X0：已有集合 eval_v1_bgem3，不重建
    **{k: {"dir": f"v2_{k}", "emb": None} for k in SIZES},
    "rechunk": {"dir": "v2_rechunk", "emb": None},
    "ctx": {"dir": "v2_ctx", "emb": None},
    "qwen3emb": {"dir": "v2", "emb": QWEN_EMB},
}


def collection_of(variant: str) -> str:
    v = VARIANTS[variant]
    return corpus_collection_name(v["dir"], v["emb"] or settings.embedding_model)


# --------------------------------------------------------------------------- #
# X2：改尺寸重新切分
# --------------------------------------------------------------------------- #


def _split_with(target: int | None, paper: Any) -> ChunkSet:
    """按目标长度等比缩放 CHUNK_MIN / TARGET / MAX / TAIL 重切（只在评测里临时改常量）。"""
    import core.index.structured_chunker as sc

    saved = {k: getattr(sc, k) for k in SIZE_KEYS}
    try:
        if target:
            r = target / saved["CHUNK_TARGET"]
            for k in SIZE_KEYS:
                setattr(sc, k, round(saved[k] * r))
        return sc.StructuredChunker().split(paper)
    finally:
        for k, v in saved.items():
            setattr(sc, k, v)


def _v2_files() -> list[Path]:
    return sorted((CHUNKS / "v2").glob("*.json"))


def _patch_elements(cs: ChunkSet, base: ChunkSet, keep_tables: bool) -> None:
    """元素表 label_no / text 是第 3 天后补的（corpus_cli backfill），按 block_id 从 v2 抄过来。

    keep_tables：表格元素块沿用 v2 的文本。v2 切分文件早于表格渲染改进（行名补全），
    当前代码重切出的 64+3 个表格块不同；X2 只比尺寸，所以沿用旧文本。
    """
    old = {e.block_id: e for e in base.elements}
    for e in cs.elements:
        if (o := old.get(e.block_id)) is not None:
            e.label_no = e.label_no if e.label_no is not None else o.label_no
            e.text = o.text if keep_tables else (e.text or o.text)
    if keep_tables:
        old_c = {c.id: c for c in base.chunks if c.level == Granularity.ELEMENT}
        for c in cs.chunks:
            if c.level == Granularity.ELEMENT and c.id in old_c:
                c.text = old_c[c.id].text
                c.context_prefix = old_c[c.id].context_prefix


def cmd_chunks() -> int:
    for name, target in [*SIZES.items(), ("rechunk", None)]:
        out = CHUNKS / VARIANTS[name]["dir"]
        out.mkdir(parents=True, exist_ok=True)
        n2 = n = 0
        for f in _v2_files():
            base = ChunkSet.model_validate_json(f.read_text("utf-8"))
            cs = _split_with(target, load_ir(base.paper_id))
            _patch_elements(cs, base, keep_tables=target is not None)
            (out / f.name).write_text(cs.model_dump_json(indent=1), "utf-8", newline="\n")
            n2 += sum(c.level == Granularity.CHUNK for c in cs.chunks)
            n += sum(c.level == Granularity.CHUNK for c in base.chunks)
        print(f"{name}：子块 {n2}（v2 {n}） → {out}")
    return 0


def cmd_check() -> int:
    bad = 0
    for f in _v2_files():
        base = ChunkSet.model_validate_json(f.read_text("utf-8"))
        cs = _split_with(None, load_ir(base.paper_id))
        a = [(c.id, c.text) for c in base.chunks if c.level != Granularity.ELEMENT]
        b = [(c.id, c.text) for c in cs.chunks if c.level != Granularity.ELEMENT]
        if a != b:
            bad += 1
            print(f"[差异] {f.stem}：v2 {len(a)} 块，重切 {len(b)} 块")
    print(f"默认尺寸重切，正文块与 v2 不一致的论文：{bad}（表格元素块的差异见 _patch_elements）")
    return 1 if bad else 0


# --------------------------------------------------------------------------- #
# X4：LLM 上下文前缀（Contextual Retrieval）
# --------------------------------------------------------------------------- #

PREFIX_PROMPT = """Below is a research paper's title and abstract, the section a passage comes from,
and the passage itself. Write 1–2 short English sentences that situate the passage within the
paper, to improve search retrieval of the passage: name the paper's method or subject the passage
is about, and what the passage reports (e.g. an experiment, a definition, a result on a benchmark).
Do not repeat the passage. Answer with the sentences only.

Title: {title}
Abstract: {abstract}
Section: {section}

Passage:
{text}"""


async def _prefix_async() -> int:
    llm = CachedLLM(MultiGatewayLLM(default_id=cheap_id()), CACHE / "ctx_prefix.json")
    sem = asyncio.Semaphore(8)
    out = CHUNKS / VARIANTS["ctx"]["dir"]
    out.mkdir(parents=True, exist_ok=True)
    n = empty = 0
    for f in _v2_files():
        cs = ChunkSet.model_validate_json(f.read_text("utf-8"))
        paper = load_ir(cs.paper_id)
        abstract = (paper.abstract or "")[:2000]

        async def one(c: Any, paper: Any = paper, abstract: str = abstract) -> None:
            nonlocal n, empty
            prompt = PREFIX_PROMPT.format(
                title=paper.title,
                abstract=abstract,
                section=" > ".join(c.section_path) or "(none)",
                text=c.text[:3000],
            )
            async with sem:
                try:
                    ctx = (await llm.complete(prompt, model=cheap_id(), temperature=0)).strip()
                except Exception as exc:  # noqa: BLE001
                    print(f"[ERR] {c.id}: {exc}", flush=True)
                    ctx = ""
            n += 1
            empty += not ctx
            if ctx:
                c.context_prefix = f"{c.context_prefix}\n{ctx}".strip()

        await asyncio.gather(*(one(c) for c in cs.chunks if c.level == Granularity.CHUNK))
        (out / f.name).write_text(cs.model_dump_json(indent=1), "utf-8", newline="\n")
        print(f"{cs.paper_id}：完成", flush=True)
    print(f"前缀 {n} 条，失败 / 空 {empty} 条 → {out}")
    return 1 if empty else 0


# --------------------------------------------------------------------------- #
# 建集合（只写向量）
# --------------------------------------------------------------------------- #


async def _index_async(variants: list[str]) -> int:
    from core.adapters.postgres_docs import PostgresReferenceStore
    from core.index.indexer import Indexer

    failed = 0
    for name in variants:
        v = VARIANTS[name]
        coll = collection_of(name)
        emb = SiliconFlowEmbedder(
            model=v["emb"] or settings.embedding_model,
            dimensions=QWEN_DIMS if v["emb"] == QWEN_EMB else None,
        )
        indexer = Indexer(
            embedder=emb,
            vector_store=QdrantVectorStore(collection=coll),
            reference_store=PostgresReferenceStore(),  # 只读：给块标 cites
        )
        total = 0
        for f in sorted((CHUNKS / v["dir"]).glob("*.json")):
            cs = ChunkSet.model_validate_json(f.read_text("utf-8"))
            try:
                rep = await indexer.index_paper(
                    load_ir(cs.paper_id), collection=COLLECTION, chunks=cs
                )
            except Exception as exc:  # noqa: BLE001
                failed += 1
                print(f"[ERR] {name} {f.stem}: {type(exc).__name__} {str(exc)[:200]}", flush=True)
                continue
            total += rep.n_chunks
        print(f"{name}：{total} 块 → Qdrant 集合 {coll}", flush=True)
    return 1 if failed else 0


# --------------------------------------------------------------------------- #
# 跑检索
# --------------------------------------------------------------------------- #


class InstructEmbedder:
    """Qwen3-Embedding 查询侧加任务说明（只用于检索，不用于入库）。"""

    def __init__(self, inner: SiliconFlowEmbedder) -> None:
        self._inner = inner
        self._model = f"{inner._model}|instruct"  # 缓存键

    async def embed(self, texts: list[str]) -> list[tuple[list[float], dict[int, float]]]:
        return await self._inner.embed([QWEN_INSTRUCT + t for t in texts])


class NoReranker:
    """不重排：保持融合后的顺序，取前 top_k。"""

    async def rerank(self, query: str, candidates: list[Evidence], top_k: int) -> list[Evidence]:
        return [c.model_copy() for c in candidates[:top_k]]


def runs() -> dict[str, dict[str, Any]]:
    """配置名 → 变体、重排器、说明。预算倍数不单独跑（在基线结果上换预算装箱）。"""
    out: dict[str, dict[str, Any]] = {
        "base": {"variant": "v2", "rr": "bge", "label": "基线（第 8 天方案）"},
    }
    out["X0-v1"] = {"variant": "v1", "rr": "bge", "label": "X0 切分器 v1"}
    for k, t in SIZES.items():
        out[f"X2-{k}"] = {"variant": k, "rr": "bge", "label": f"X2 子块目标 {t}"}
    out["rechunk"] = {"variant": "rechunk", "rr": "bge", "label": "当前代码重切（表格行名补全）"}
    out["X4-ctx"] = {"variant": "ctx", "rr": "bge", "label": "X4 章节路径 + LLM 前缀"}
    out["X6-qwen3"] = {"variant": "qwen3emb", "rr": "bge", "label": "X6 Qwen3-Embedding-4B"}
    out["X7-qwen3"] = {"variant": "v2", "rr": "qwen3", "label": "X7 Qwen3-Reranker-4B"}
    out["X7-none"] = {"variant": "v2", "rr": "none", "label": "X7 不重排"}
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
    for s in SCALES:
        packed = pack(res, int(res.budget * s), cfg)
        tag = "" if s == 1.0 else f"x{s}"
        m[f"Q{tag}"] = metrics.quote_recall(ex.quotes, "\n".join(e.text for e in packed))
        if s == 1.0:
            hit = "\n".join(e.text for e in packed if e.role in HIT_ROLES)
            m["Qhit"] = metrics.quote_recall(ex.quotes, hit)
            m["B"] = metrics.covered_recall([_cov(e, coverage) for e in packed], gold, None)
            m["n"] = len(packed)
            m["tokens"] = sum(estimate_tokens(e.text) for e in packed)
        else:
            m[f"tok{tag}"] = sum(estimate_tokens(e.text) for e in packed)
    return m


def _local_stores(d: str) -> tuple[FakeParentStore, FakeElementStore]:
    parents, elements = FakeParentStore(), FakeElementStore()
    for f in sorted((CHUNKS / d).glob("*.json")):
        cs = ChunkSet.model_validate_json(f.read_text("utf-8"))
        for p in cs.parents:
            parents.items[(d, p.id)] = p
        for e in cs.elements:
            elements.items[(d, e.block_id)] = e
    return parents, elements


async def _run_async(only: list[str] | None, qids: list[str] | None) -> int:
    from core.adapters.neo4j_graph import Neo4jGraphStore
    from core.adapters.postgres_docs import PostgresReferenceStore
    from core.adapters.postgres_tables import PostgresTableStore

    examples = [
        e
        for e in load_candidates(QUESTIONS)
        if e.answerable and e.gold and (not qids or e.qid in qids)
    ]
    kw: dict[str, Any] = {"translate_model": cheap_id(), "understand_model": cheap_id()}
    cfg = PipelineConfig.day8(**kw)
    llm = FrozenUnderstandingLLM(CachedLLM(MultiGatewayLLM(), CACHE / "translate.json"))
    common: dict[str, Any] = {
        "refs": PostgresReferenceStore(),
        "tables": PostgresTableStore(),
        "graph": Neo4jGraphStore(),
    }
    aliases = ALIASES
    results: dict[str, list[dict[str, Any]]] = {}
    labels: dict[str, str] = {}
    for key, r in runs().items():
        if only and key not in only and key != "base":
            continue
        v = VARIANTS[r["variant"]]
        d = v["dir"]
        if v["emb"] == QWEN_EMB:
            inner: Any = InstructEmbedder(SiliconFlowEmbedder(model=QWEN_EMB, dimensions=QWEN_DIMS))
        else:
            inner = SiliconFlowEmbedder()
        embedder = CachedEmbedder(inner, CACHE / "embed.json")
        ns = "" if d == "v2" else d
        reranker: Any
        if r["rr"] == "none":
            reranker = NoReranker()
        else:
            model = QWEN_RR if r["rr"] == "qwen3" else None
            reranker = RecordingReranker(
                SiliconFlowReranker(model=model), CACHE / "rerank.json", namespace=ns
            )
        parents, elements = _local_stores(d)
        vs = QdrantVectorStore(collection=collection_of(r["variant"]))
        pipe = RetrievalPipeline(
            embedder=embedder,
            vector_store=vs,
            reranker=reranker,
            config=cfg,
            llm=llm,
            parent_store=parents,
            element_store=elements,
            chunk_fetcher=vs,
            chunker=d,
            paper_aliases=aliases,
            reference_store=common["refs"],
            table_store=common["tables"],
            graph_store=common["graph"],
        )
        coverage = load_coverage(d)
        rows = []
        for ex in examples:
            row: dict[str, Any] = {"qid": ex.qid, "type": ex.qtype}
            for lang in LANGS:
                text = ex.question_zh if lang == "zh" else ex.question_en
                res = await pipe.retrieve(text, {"collection": CORPUS_COLLECTION})
                row[lang] = score(ex, res, cfg, coverage)
            rows.append(row)
        results[key], labels[key] = rows, r["label"]
        print(
            f"{key:<10} 原文召回 zh {_agg(rows, 'zh', 'Q'):.3f} en {_agg(rows, 'en', 'Q'):.3f}  "
            f"解析块 zh {_agg(rows, 'zh', 'B'):.3f} en {_agg(rows, 'en', 'B'):.3f}",
            flush=True,
        )
    tag = "smoke" if qids or only else str(date.today())
    (OUT / f"day10_ablation_{tag}.json").write_text(
        json.dumps({"labels": labels, "results": results}, ensure_ascii=False, indent=1),
        "utf-8",
        newline="\n",
    )
    md = OUT / f"day10_ablation_{tag}.md"
    md.write_text(render(results, labels, len(examples)), "utf-8", newline="\n")
    print(f"报告：{md}")
    return 0


# --------------------------------------------------------------------------- #
# 报告
# --------------------------------------------------------------------------- #


def _agg(rows: list[dict[str, Any]], lang: str, col: str) -> float:
    return metrics.mean([float(r[lang][col]) for r in rows])


def _changes(
    rows: list[dict[str, Any]], base: list[dict[str, Any]], col: str = "Q"
) -> tuple[list[str], list[str]]:
    b = {r["qid"]: r for r in base}
    better: list[str] = []
    worse: list[str] = []
    for r in rows:
        for lang in LANGS:
            d = float(r[lang][col]) - float(b[r["qid"]][lang][col])
            if d > 1e-9:
                better.append(f"{r['qid']}/{lang}")
            elif d < -1e-9:
                worse.append(f"{r['qid']}/{lang}")
    return better, worse


def verdict(rows: list[dict[str, Any]], base: list[dict[str, Any]], col: str = "Q") -> str:
    dz = _agg(rows, "zh", col) - _agg(base, "zh", col)
    de = _agg(rows, "en", col) - _agg(base, "en", col)
    better, worse = _changes(rows, base, col)
    ok = dz >= 0.02 and de >= 0.02 and len(worse) * 2 <= len(better)
    return "✅ 进入端到端确认" if ok else "❌ 不采纳"


def render(results: dict[str, list[dict[str, Any]]], labels: dict[str, str], n: int) -> str:
    base = results["base"]
    cols = [("Q", "原文召回"), ("Qhit", "原文召回（只算命中）"), ("B", "解析块召回"),
            ("pool", "候选池召回"), ("tokens", "证据 token")]  # fmt: skip
    out = [
        f"# 第 10 天：检索消融（{date.today()}）",
        f"\n计分 {n} 道可答题，中、英两个问法，每格「中 / 英」，括号里是相对基线的变化。"
        "全部用第 8 天方案（`PipelineConfig.day8()`）、冻结问题理解，只换一个因素；"
        "父块、元素表读各自的本地切分文件。",
        "\n采纳规则（方案 10.1，事先定）：原文召回中英**都**提升 ≥ 0.02，"
        "且变差的题（题 × 语言）≤ 变好的一半，才进入端到端确认。",
        "\n## 1. 总表\n",
        "| 配置 | " + " | ".join(c[1] for c in cols) + " | 变好 / 变差 | 结论 |",
        "|---|" + "---|" * (len(cols) + 2),
    ]
    for key, rows in results.items():
        cells = []
        for c, _ in cols:
            z, e = _agg(rows, "zh", c), _agg(rows, "en", c)
            fmt = "{:.0f}" if c == "tokens" else "{:.3f}"
            cell = f"{fmt.format(z)} / {fmt.format(e)}"
            if key != "base" and c != "tokens":
                cell += f"（{z - _agg(base, 'zh', c):+.3f} / {e - _agg(base, 'en', c):+.3f}）"
            cells.append(cell)
        if key == "base":
            tail = "— | —"
        else:
            b, w = _changes(rows, base)
            tail = f"{len(b)} / {len(w)} | {verdict(rows, base)}"
        out.append(f"| {labels[key]} | " + " | ".join(cells) + f" | {tail} |")

    out += [
        "\n## 2. X8 预算倍数（基线检索结果，按题型预算 × 倍数装箱）\n",
        "| 倍数 | 原文召回 | 证据 token | 变好 / 变差 | 结论 |",
        "|---|---|---|---|---|",
    ]
    for s in SCALES:
        tag = "" if s == 1.0 else f"x{s}"
        tk = "tokens" if s == 1.0 else f"tok{tag}"
        q = f"Q{tag}"
        z, e = _agg(base, "zh", q), _agg(base, "en", q)
        cell = f"{z:.3f} / {e:.3f}"
        if s != 1.0:
            cell += f"（{z - _agg(base, 'zh', 'Q'):+.3f} / {e - _agg(base, 'en', 'Q'):+.3f}）"
            moved = [{"qid": r["qid"], **{lg: {"Q": r[lg][q]} for lg in LANGS}} for r in base]
            b, w = _changes(moved, base)
            tail = f"{len(b)} / {len(w)} | {verdict(moved, base)}"
        else:
            tail = "— | 现状"
        out.append(
            f"| ×{s} | {cell} | {_agg(base, 'zh', tk):.0f} / {_agg(base, 'en', tk):.0f} | {tail} |"
        )

    types = list(dict.fromkeys(r["type"] for r in base))
    out += [
        "\n## 3. 按题型：原文召回，中 / 英\n",
        "| 配置 | " + " | ".join(types) + " |",
        "|---|" + "---|" * len(types),
    ]
    for key, rows in results.items():
        cells = []
        for t in types:
            qs = [r for r in rows if r["type"] == t]
            cells.append(f"{_agg(qs, 'zh', 'Q'):.2f} / {_agg(qs, 'en', 'Q'):.2f}")
        out.append(f"| {labels[key]} | " + " | ".join(cells) + " |")

    out.append("\n## 4. 逐题变化（原文召回，题/语言）\n")
    for key, rows in results.items():
        if key == "base":
            continue
        b, w = _changes(rows, base)
        out.append(f"- **{labels[key]}**：变好 {', '.join(b) or '无'}；变差 {', '.join(w) or '无'}")
    return "\n".join(out) + "\n"


ALIASES: dict[str, list[str]] = {}


def main() -> int:
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    ap = argparse.ArgumentParser(description="第 10 天检索消融")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("chunks")
    sub.add_parser("check")
    sub.add_parser("prefix")
    p = sub.add_parser("index")
    p.add_argument("variants", nargs="+", choices=[k for k in VARIANTS if k not in ("v1", "v2")])
    p = sub.add_parser("run")
    p.add_argument("--only", nargs="*")
    p.add_argument("--qids", nargs="*")
    args = ap.parse_args()
    kw: dict[str, Any] = {}
    if sys.platform == "win32":
        kw["loop_factory"] = asyncio.SelectorEventLoop  # psycopg 异步需要
    if args.cmd == "run":
        ALIASES.update(fetch_aliases())  # 内部自己起事件循环，要在 asyncio.run 之外调
    if args.cmd == "chunks":
        return cmd_chunks()
    if args.cmd == "check":
        return cmd_check()
    if args.cmd == "prefix":
        return asyncio.run(_prefix_async(), **kw)
    if args.cmd == "index":
        return asyncio.run(_index_async(args.variants), **kw)
    return asyncio.run(_run_async(args.only, args.qids), **kw)


if __name__ == "__main__":
    raise SystemExit(main())
