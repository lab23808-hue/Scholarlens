"""命令行入口，用法见 eval/parse_report/__init__.py。"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from typing import Any

from core.llm.catalog import cheap_id
from eval.parse_report.render import IndexRow, build_report, write_index
from eval.parse_report.sources import EVAL_DIR, PaperSource, from_corpus, from_store

DEFAULT_OUT = {
    "corpus": EVAL_DIR / "reports" / "parse",
    "store": EVAL_DIR / "reports" / "parse_store",
}
DEFAULT_JUDGE_MODEL = cheap_id()  # 模型目录的默认小模型（批量判断用便宜模型）


async def _report(src: PaperSource, out: Path, args: argparse.Namespace, llm: Any) -> IndexRow:
    judge = summary = None
    if llm is not None:
        from eval.parse_report.judge import judge_paper, summarize

        judge = await judge_paper(
            src, llm, model=args.judge_model, cache_dir=out / "judge", force=args.rejudge
        )
        summary = summarize(judge)
    rep = build_report(src, out, judge)
    pages = len(list((out / src.paper_id).glob("p*.jpg")))
    llm_txt = (
        f"  LLM {len(summary['pages_failed'])}/{summary['pages_judged']} 页有问题"
        if summary
        else ""
    )
    print(f"{src.short[:28]:<29} {rep.level:<4} {pages:>3} 页{llm_txt}", flush=True)
    return (src, rep, pages, summary)


async def _run(args: argparse.Namespace, out: Path) -> list[IndexRow]:
    llm = None
    if args.judge:
        from core.adapters.multi_llm import MultiGatewayLLM

        llm = MultiGatewayLLM()
    rows: list[IndexRow] = []
    if args.source == "corpus":
        for src in from_corpus(args.paper):
            rows.append(await _report(src, out, args, llm))
    else:
        from core.adapters.minio_blob import MinioBlobStore

        async for src in from_store(MinioBlobStore(), args.paper, rebuild=args.rebuild):
            rows.append(await _report(src, out, args, llm))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(prog="python -m eval.parse_report")
    ap.add_argument(
        "--source",
        choices=["corpus", "store"],
        default="corpus",
        help="corpus=评测语料，store=后端上传的论文",
    )
    ap.add_argument("--paper", help="只生成一篇：corpus 用 short 名，store 用 paper_id")
    ap.add_argument(
        "--rebuild",
        action="store_true",
        help="store 模式下用当前规则重新映射，而不是用入库时的 PaperIR",
    )
    ap.add_argument("--judge", action="store_true", help="同时运行 LLM 逐页判断（结果会缓存）")
    ap.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL, help="判断用的模型 id")
    ap.add_argument("--rejudge", action="store_true", help="忽略缓存，重新调用 LLM 判断")
    ap.add_argument("--out", type=Path, help="输出目录")
    args = ap.parse_args()

    out = args.out or DEFAULT_OUT[args.source]
    out.mkdir(parents=True, exist_ok=True)
    rows = asyncio.run(_run(args, out))

    if not rows:
        print(
            "没有找到论文。store 模式需要先通过后端上传"
            "（会在 RustFS 里生成 raw/<paper_id>/mineru.zip）。"
        )
        return 1
    if not args.paper:
        print(f"汇总页：{write_index(rows, out)}")
    else:
        print(f"报告：{out / (rows[0][0].paper_id + '.html')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
