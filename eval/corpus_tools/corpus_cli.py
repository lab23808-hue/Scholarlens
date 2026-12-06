"""评测语料的解析与存档。

    python -m eval.corpus_tools.corpus_cli parse
        # 用 MinerU 解析 manifest 里还没解析过的论文
    python -m eval.corpus_tools.corpus_cli parse --force    # 全部重新解析（会消耗 MinerU 额度）
    python -m eval.corpus_tools.corpus_cli rebuild
        # 映射逻辑改了之后，从存档 zip 重建 IR，不调用 MinerU
    python -m eval.corpus_tools.corpus_cli chunk
        # 20 篇切分 v1/v2，存 chunks/，出对比页和验收
    python -m eval.corpus_tools.corpus_cli index --chunker v2
        # 20 篇入库（读本地切分结果）
    python -m eval.corpus_tools.corpus_cli index --chunker v2 --no-vectors
        # 只写 Postgres、Neo4j，不调嵌入
    python -m eval.corpus_tools.corpus_cli index --chunker v1 --vectors-only
        # 只写向量库和切分相关的父块、元素；复用已存的参考文献，不调用 LLM
    python -m eval.corpus_tools.corpus_cli backfill
        # 补齐元素表 label_no/text（本地 + Postgres）、修正论文别名

存档布局（本地，已加入 .gitignore）：
    eval/corpus/raw/<paper_id>.zip   MinerU 原始返回（content_list + images/）
    eval/corpus/ir/<paper_id>.json   PaperIR

MinIO 可用时（SL_MINIO_ENDPOINT 可连），同时写入 raw/<paper_id>/mineru.zip、ir/<paper_id>.json、
pdf/<paper_id>.pdf；不可用时只写本地并给出提示。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from collections import Counter
from typing import Any

from core.adapters.mineru_cloud import MinerUCloudParser, ir_from_zip
from core.ingest.schema import PaperIR
from eval.common.paths import EVAL_DIR, PROJECT_DIR

ROOT = EVAL_DIR / "corpus"
RAW = ROOT / "raw"
IR = ROOT / "ir"
MANIFEST = ROOT / "manifest.json"
PROJECT = PROJECT_DIR
CHUNKS = ROOT / "chunks"
COLLECTION = "eval-longctx"  # 评测语料的文献库名（papers.yaml 的 collection）


def load_manifest() -> list[dict]:
    return json.loads(MANIFEST.read_text("utf-8"))


def load_ir(paper_id: str) -> PaperIR:
    return PaperIR.model_validate_json((IR / f"{paper_id}.json").read_text("utf-8"))


async def _blob():
    """MinIO 可连就返回 BlobStore，否则 None。"""
    try:
        from core.adapters.minio_blob import MinioBlobStore

        store = MinioBlobStore()
        await asyncio.wait_for(store.exists("__probe__"), timeout=3)
        return store
    except Exception as exc:  # noqa: BLE001
        print(f"[提示] MinIO 不可用，只写本地存档：{type(exc).__name__}")
        return None


def summarize(paper: PaperIR) -> str:
    kinds = Counter(b.type for b in paper.blocks)
    pages = max((bb.page for b in paper.blocks for bb in b.bboxes), default=0)
    labeled = sum(1 for b in paper.blocks if b.type in ("table", "figure") and b.label)
    elems = kinds["table"] + kinds["figure"]
    return (
        f"pages={pages} text={kinds['text']} table={kinds['table']} figure={kinds['figure']} "
        f"eq={kinds['equation']} refs={len(paper.references)} labeled={labeled}/{elems} "
        f"title={paper.title[:50]!r}"
    )


async def _parse_one(parser: MinerUCloudParser, entry: dict, blob) -> tuple[str, str]:
    pid = entry["paper_id"]
    pdf = (PROJECT / entry["pdf"]).read_bytes()
    t = time.time()
    paper, zip_bytes = await parser.parse_with_archive(pdf, source_hint=f"{entry['arxiv_id']}.pdf")
    assert paper.paper_id == pid, (paper.paper_id, pid)
    (RAW / f"{pid}.zip").write_bytes(zip_bytes)
    (IR / f"{pid}.json").write_text(paper.model_dump_json(indent=1), "utf-8")
    if blob is not None:
        await blob.put(f"raw/{pid}/mineru.zip", zip_bytes)
        await blob.put(f"ir/{pid}.json", paper.model_dump_json().encode())
        await blob.put(f"pdf/{pid}.pdf", pdf)
    return pid, f"{time.time() - t:5.0f}s  {summarize(paper)}"


async def cmd_parse(force: bool, concurrency: int) -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    IR.mkdir(parents=True, exist_ok=True)
    todo = [e for e in load_manifest() if e.get("paper_id")]
    if not force:
        todo = [e for e in todo if not (RAW / f"{e['paper_id']}.zip").exists()]
    print(f"待解析 {len(todo)} 篇，并发 {concurrency}")
    blob = await _blob()
    parser = MinerUCloudParser(timeout=900)
    sem = asyncio.Semaphore(concurrency)
    failed = 0

    async def run(e: dict) -> None:
        nonlocal failed
        async with sem:
            try:
                _, msg = await _parse_one(parser, e, blob)
                print(f"[OK ] {e['short']:<17} {msg}", flush=True)
            except Exception as exc:  # noqa: BLE001
                failed += 1
                print(f"[ERR] {e['short']:<17} {type(exc).__name__}: {exc}", flush=True)

    await asyncio.gather(*(run(e) for e in todo))
    print(f"完成，失败 {failed} 篇")
    return 1 if failed else 0


def cmd_rebuild() -> int:
    n = 0
    for e in load_manifest():
        pid = e.get("paper_id")
        z = RAW / f"{pid}.zip"
        if not pid or not z.exists():
            continue
        paper = ir_from_zip(z.read_bytes(), paper_id=pid, source_hint=f"{e['arxiv_id']}.pdf")
        (IR / f"{pid}.json").write_text(paper.model_dump_json(indent=1), "utf-8")
        print(f"{e['short']:<17} {summarize(paper)}")
        n += 1
    print(f"已从存档重建 {n} 篇")
    return 0


def cmd_chunk() -> int:
    from eval.corpus_tools.chunk_preview import acceptance, load_paper, preview, run

    bad = 0
    for e in load_manifest():
        pid = e.get("paper_id")
        if not pid or not (IR / f"{pid}.json").exists():
            continue
        preview(pid)
        a = acceptance(load_paper(pid), run("v2", load_paper(pid)))
        problems = {
            k: v
            for k, v in a.items()
            if k
            in (
                "broken_decimal",
                "missing_blocks",
                "altered_blocks",
                "orphan_placeholders",
                "labeled_without_record",
            )
            and v
        }
        bad += bool(problems)
        print(
            f"{e['short']:<17} L2 {a['l2']:>3}（<150: {a['l2_lt150']:>2}，"
            f">450: {a['l2_gt450']:>2}） L3 {a['l3']:>3} 父块 {a['parents']:>3} {problems or 'OK'}"
        )
    print(f"对比页：eval/reports/chunks/<paper_id>.html；验收未通过 {bad} 篇")
    return 1 if bad else 0


def collection_name(chunker: str, model: str) -> str:
    """评测集合名：eval_<切分器>_<嵌入模型>，如 eval_v2_bgem3。"""
    tag = model.split("/")[-1].lower().replace("-", "").replace(".", "")
    return f"eval_{chunker}_{tag}"


async def cmd_index(
    chunker: str, no_vectors: bool, only: str | None, vectors_only: bool = False
) -> int:
    from core.adapters.fakes import FakeEmbedder, FakeVectorStore
    from core.adapters.multi_llm import MultiGatewayLLM
    from core.adapters.neo4j_graph import Neo4jGraphStore
    from core.adapters.postgres_docs import (
        PostgresElementStore,
        PostgresPaperRegistry,
        PostgresParentStore,
        PostgresReferenceStore,
        init_doc_tables,
    )
    from core.adapters.postgres_tables import PostgresTableStore
    from core.adapters.qdrant_store import QdrantVectorStore
    from core.adapters.siliconflow import SiliconFlowEmbedder
    from core.config import settings
    from core.domain import ChunkSet
    from core.index.indexer import Indexer
    from core.index.table_extractor import TableExtractor
    from core.llm.catalog import cheap_id

    entries = [e for e in load_manifest() if e.get("paper_id")]
    if only:
        entries = [e for e in entries if e["short"].lower() == only.lower()]
    library = {
        e["paper_id"]: load_ir(e["paper_id"]).title for e in load_manifest() if e.get("paper_id")
    }
    collection = collection_name(chunker, settings.embedding_model)

    await init_doc_tables()
    table_store = PostgresTableStore()
    await table_store.init()
    graph = Neo4jGraphStore()
    await graph.init()
    llm = MultiGatewayLLM()
    vs: Any = FakeVectorStore() if no_vectors else QdrantVectorStore(collection=collection)
    embedder: Any = FakeEmbedder() if no_vectors else SiliconFlowEmbedder()
    if vectors_only:
        indexer = Indexer(
            embedder=embedder,
            vector_store=vs,
            parent_store=PostgresParentStore(),
            element_store=PostgresElementStore(),
            reference_store=PostgresReferenceStore(),
        )
    else:
        indexer = Indexer(
            embedder=embedder,
            vector_store=vs,
            table_extractor=TableExtractor(llm, model=cheap_id()),
            table_store=table_store,
            graph_store=graph,
            parent_store=PostgresParentStore(),
            element_store=PostgresElementStore(),
            reference_store=PostgresReferenceStore(),
            registry=PostgresPaperRegistry(),
            llm=llm,
            small_model=cheap_id(),
        )
    total: Counter[str] = Counter()
    failed = 0
    for e in entries:
        pid = e["paper_id"]
        path = CHUNKS / chunker / f"{pid}.json"
        if not path.exists():
            print(f"[跳过] {e['short']}：没有 {path}，先运行 chunk")
            failed += 1
            continue
        t = time.time()
        try:
            cs = ChunkSet.model_validate_json(path.read_text("utf-8"))
            rep = await indexer.index_paper(
                load_ir(pid), collection=COLLECTION, library=library, chunks=cs
            )
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"[ERR] {e['short']:<17} {type(exc).__name__}: {str(exc)[:200]}", flush=True)
            continue
        for k in (
            "n_chunks",
            "n_parents",
            "n_elements",
            "n_references",
            "n_linked",
            "n_citations",
            "n_table_rows",
        ):
            total[k] += getattr(rep, k)
        print(
            f"[OK ] {e['short']:<17} 块 {rep.n_chunks:>3} 父块 {rep.n_parents:>3}"
            f" 元素 {rep.n_elements:>3}"
            f" 文献 {rep.n_references:>3}（库内 {rep.n_linked:>2}） 引用边 {rep.n_citations:>3}"
            f" 数值行 {rep.n_table_rows:>4}  {time.time() - t:.0f}s"
            + (f"  跳过 {rep.skipped}" if rep.skipped else ""),
            flush=True,
        )
    where = "（未写向量库）" if no_vectors else f"Qdrant 集合 {collection}"
    print(f"合计 {dict(total)}；{where}；失败 {failed} 篇")
    return 1 if failed else 0


async def cmd_backfill() -> int:
    """补齐第 3 天切分文件缺的元素字段，并修正论文卡片别名；不改切块 id 和内容。

    - 元素表 label_no：从 label（Table 2 / Figure 1 / Eq. 4）取数字
    - 元素表 text：取同 id 元素块的检索文本
    - 写回本地切分文件，并按 block_id upsert 到 Postgres paper_elements
    - papers 表别名去掉基座模型名（LLAMA 2 之类）
    """
    import re

    from core.adapters.postgres_docs import (
        PostgresElementStore,
        PostgresPaperRegistry,
        init_doc_tables,
    )
    from core.domain import ChunkSet
    from core.index.paper_card import clean_aliases

    await init_doc_tables()
    store = PostgresElementStore()
    for chunker in ("v1", "v2"):
        n_no = n_text = 0
        for f in sorted((CHUNKS / chunker).glob("*.json")):
            cs = ChunkSet.model_validate_json(f.read_text("utf-8"))
            text_of = {c.id: c.text for c in cs.chunks}
            for e in cs.elements:
                if e.label_no is None and e.label and (m := re.search(r"(\d+)", e.label)):
                    e.label_no = int(m.group(1))
                    n_no += 1
                if not e.text:
                    t = text_of.get(f"{e.paper_id}:E:{e.block_id.split(':')[-1]}", "")
                    if t:
                        e.text = t
                        n_text += 1
            f.write_text(cs.model_dump_json(indent=1), "utf-8", newline="\n")
            if cs.elements:
                await store.upsert(cs.elements, chunker=chunker)
        print(f"[{chunker}] 补 label_no {n_no} 条、text {n_text} 条（本地 + Postgres）")
    reg = PostgresPaperRegistry()
    fixed = 0
    for meta in await reg.list(COLLECTION):
        clean = clean_aliases(meta.aliases)
        if clean != meta.aliases:
            print(f"别名 {meta.title[:40]}：去掉 {sorted(set(meta.aliases) - set(clean))}")
            meta.aliases = clean
            await reg.add(meta)
            fixed += 1
    print(f"论文别名修正 {fixed} 篇")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("parse")
    p.add_argument("--force", action="store_true")
    p.add_argument("--concurrency", type=int, default=4)
    sub.add_parser("rebuild")
    sub.add_parser("chunk")
    p = sub.add_parser("index")
    p.add_argument("--chunker", choices=["v1", "v2"], default="v2")
    p.add_argument("--no-vectors", action="store_true", help="不调嵌入、不写 Qdrant")
    p.add_argument("--paper", help="只入库一篇（papers.yaml 里的 short 名）")
    p.add_argument("--vectors-only", action="store_true", help="只写向量和父块/元素，不调 LLM")
    sub.add_parser("backfill", help="补齐元素表 label_no/text、修正论文别名")
    args = ap.parse_args()
    if args.cmd == "parse":
        return asyncio.run(cmd_parse(args.force, args.concurrency))
    if args.cmd == "backfill":
        return asyncio.run(cmd_backfill(), loop_factory=asyncio.SelectorEventLoop)
    if args.cmd == "index":
        return asyncio.run(
            cmd_index(args.chunker, args.no_vectors, args.paper, args.vectors_only),
            loop_factory=asyncio.SelectorEventLoop,  # Windows 上 psycopg 异步模式需要
        )
    if args.cmd == "chunk":
        return cmd_chunk()
    return cmd_rebuild()


if __name__ == "__main__":
    sys.exit(main())
