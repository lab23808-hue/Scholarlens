"""命令行入口，用法见 eval/parse_report/__init__.py。"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from eval.parse_report.render import build_report, write_index
from eval.parse_report.sources import EVAL_DIR, from_corpus, from_store

DEFAULT_OUT = {"corpus": EVAL_DIR / "reports" / "parse", "store": EVAL_DIR / "reports" / "parse_store"}


def _one(src, out: Path, rows: list) -> None:
    rep = build_report(src, out)
    pages = len(list((out / src.paper_id).glob("p*.jpg")))
    rows.append((src, rep, pages))
    print(f"{src.short[:28]:<29} {rep.level:<4} {pages:>3} 页  -> {out / (src.paper_id + '.html')}", flush=True)


async def _run_store(args: argparse.Namespace, out: Path, rows: list) -> None:
    from core.adapters.minio_blob import MinioBlobStore

    async for src in from_store(MinioBlobStore(), args.paper, rebuild=args.rebuild):
        _one(src, out, rows)


def main() -> int:
    ap = argparse.ArgumentParser(prog="python -m eval.parse_report")
    ap.add_argument("--source", choices=["corpus", "store"], default="corpus", help="corpus=评测语料，store=后端上传的论文")
    ap.add_argument("--paper", help="只生成一篇：corpus 用 short 名，store 用 paper_id")
    ap.add_argument("--rebuild", action="store_true", help="store 模式下用当前规则重新映射，而不是用入库时的 PaperIR")
    ap.add_argument("--out", type=Path, help="输出目录")
    args = ap.parse_args()

    out = args.out or DEFAULT_OUT[args.source]
    out.mkdir(parents=True, exist_ok=True)
    rows: list = []
    if args.source == "corpus":
        for src in from_corpus(args.paper):
            _one(src, out, rows)
    else:
        asyncio.run(_run_store(args, out, rows))

    if not rows:
        print("没有找到论文。store 模式需要先通过后端上传（会在 RustFS 里生成 raw/<paper_id>/mineru.zip）。")
        return 1
    if not args.paper:
        print(f"汇总页：{write_index(rows, out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
