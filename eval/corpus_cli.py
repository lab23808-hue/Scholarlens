"""评测语料的解析与存档。

    python -m eval.corpus_cli parse            # 用 MinerU 解析 manifest 里还没解析过的论文
    python -m eval.corpus_cli parse --force    # 全部重新解析（会消耗 MinerU 额度）
    python -m eval.corpus_cli rebuild          # 映射逻辑改了之后，从存档 zip 重建 IR，不调用 MinerU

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
from pathlib import Path

from core.adapters.mineru_cloud import MinerUCloudParser, ir_from_zip
from core.ingest.schema import PaperIR

ROOT = Path(__file__).parent / "corpus"
RAW = ROOT / "raw"
IR = ROOT / "ir"
MANIFEST = ROOT / "manifest.json"
PROJECT = Path(__file__).parent.parent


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


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("parse")
    p.add_argument("--force", action="store_true")
    p.add_argument("--concurrency", type=int, default=4)
    sub.add_parser("rebuild")
    args = ap.parse_args()
    if args.cmd == "parse":
        return asyncio.run(cmd_parse(args.force, args.concurrency))
    return cmd_rebuild()


if __name__ == "__main__":
    sys.exit(main())
