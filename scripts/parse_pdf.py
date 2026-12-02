"""解析一篇 PDF：MinerU 云解析 → 文本清洗与子图合并 → 规则检查 → 生成可视化报告。

用法（在项目根目录）：
    uv run python scripts/parse_pdf.py                       # 弹出文件选择框，选一篇 PDF
    uv run python scripts/parse_pdf.py 路径\\论文.pdf         # 直接指定文件

常用选项：
    --force       已经解析过的文件也重新调用 MinerU（默认复用上次的解析存档，不重复花额度）
    --no-store    不把结果存进 RustFS，只存本地
    --no-open     生成报告后不自动打开浏览器
    --no-judge    不运行 LLM 图表检查（默认运行，deepseek-chat，只判有图表的页）

产物：
    data/parsed/<paper_id>/mineru.zip   MinerU 原始返回（已加入 .gitignore）
    data/parsed/<paper_id>/ir.json      清洗后的解析结果（PaperIR）
    data/parsed/<paper_id>/report.html  解析报告（页面截图在同目录的 <paper_id>/ 子目录）
RustFS 可用时，同时按后端上传的同一结构存一份：pdf/、raw/、ir/，
之后可用 `uv run python -m eval.parse_report --source store` 一起出报告。

本脚本只做解析，不切分、不向量化、不入库，也不需要启动后端。
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import sys
import time
import webbrowser
import zipfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

from core.adapters.mineru_cloud import MinerUCloudParser, extract_content_list, ir_from_zip  # noqa: E402
from core.config import settings  # noqa: E402
from eval.parse_report.render import LEVEL_CN, build_report  # noqa: E402
from eval.parse_report.sources import PaperSource  # noqa: E402

OUT_ROOT = PROJECT / "data" / "parsed"


def step(n: int, msg: str) -> None:
    print(f"\n[{n}/4] {msg}", flush=True)


def pick_file() -> Path | None:
    """弹出 Windows 文件选择框。"""
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.askopenfilename(
        title="选择要解析的 PDF",
        initialdir=str(PROJECT / "eval" / "corpus" / "pdf"),
        filetypes=[("PDF 文件", "*.pdf")],
    )
    root.destroy()
    return Path(path) if path else None


async def open_store():
    """RustFS 可连就返回存储对象，否则返回 None（只存本地）。"""
    try:
        from core.adapters.minio_blob import MinioBlobStore

        store = MinioBlobStore()
        await asyncio.wait_for(store.exists("__probe__"), timeout=3)
        return store
    except Exception as exc:  # noqa: BLE001
        print(f"      RustFS 不可用（{type(exc).__name__}），只保存到本地")
        return None


async def run(
    pdf_path: Path,
    pdf: bytes,
    *,
    force: bool,
    use_store: bool,
    open_browser: bool,
    judge: bool = False,
) -> int:
    if not pdf.startswith(b"%PDF"):
        print(f"不是 PDF 文件：{pdf_path}")
        return 1
    pid = hashlib.sha256(pdf).hexdigest()[:16]
    out = OUT_ROOT / pid
    out.mkdir(parents=True, exist_ok=True)
    zip_path, ir_path = out / "mineru.zip", out / "ir.json"
    print(f"文件：{pdf_path}\npaper_id：{pid}（由文件内容决定，同一个文件永远相同）")

    # 1. MinerU 云解析（有存档就复用）
    step(1, "MinerU 云解析")
    if zip_path.exists() and not force:
        raw_zip = zip_path.read_bytes()
        print(f"      复用上次的解析存档 {zip_path}（要重新解析加 --force）")
    else:
        if not settings.mineru_api_token:
            print("      .env 里没有配置 SL_MINERU_API_TOKEN，无法调用 MinerU")
            return 1
        t = time.time()
        print("      已提交，等待 MinerU 返回（通常 20–90 秒）…", flush=True)
        _, raw_zip = await MinerUCloudParser(timeout=900).parse_with_archive(
            pdf, source_hint=pdf_path.name
        )
        zip_path.write_bytes(raw_zip)
        print(f"      完成，用时 {time.time() - t:.0f} 秒，原始结果已存到 {zip_path}")

    # 2. 映射 + 文本清洗 + 子图合并（每次都用当前代码重做，规则改了直接生效）
    step(2, "清洗与归一化（文本清洗、题注修正、子图合并）")
    paper = ir_from_zip(raw_zip, paper_id=pid, source_hint=pdf_path.name)
    ir_path.write_text(paper.model_dump_json(indent=1), "utf-8")
    kinds = {
        k: sum(1 for b in paper.blocks if b.type == k)
        for k in ("text", "table", "figure", "equation")
    }
    print(f"      标题：{paper.title}")
    print(
        f"      正文块 {kinds['text']}，表格 {kinds['table']}，"
        f"图 {kinds['figure']}，公式 {kinds['equation']}，"
        f"参考文献 {len(paper.references)} 条"
    )

    # 3. 存进 RustFS（与后端上传同一结构）
    step(3, "保存存档")
    print(f"      本地：{out}")
    if use_store and (store := await open_store()) is not None:
        await store.put(f"pdf/{pid}.pdf", pdf)
        await store.put(f"raw/{pid}/mineru.zip", raw_zip)
        await store.put(f"ir/{pid}.json", paper.model_dump_json().encode())
        print(f"      RustFS：pdf/{pid}.pdf、raw/{pid}/mineru.zip、ir/{pid}.json")

    # 4. 规则检查 + 报告
    step(4, "规则检查并生成报告（要渲染每页截图，页数多时需要十几秒）")
    src = PaperSource(
        paper_id=pid,
        short=pdf_path.stem,
        origin=pdf_path.name,
        role="single",
        pdf=pdf,
        raw_zip=zipfile.ZipFile(io.BytesIO(raw_zip)),
        content_list=extract_content_list(raw_zip),
        paper=paper,
    )
    pages = None
    if judge:
        from core.adapters.multi_llm import MultiGatewayLLM
        from core.llm.catalog import cheap_id
        from eval.parse_report.judge import judge_paper, summarize

        model = cheap_id()
        print(f"      LLM 检查图表中（{model}，只判有图表的页）…", flush=True)
        pages = await judge_paper(
            src, MultiGatewayLLM(), model=model, cache_dir=out / "judge", force=force
        )
        s = summarize(pages)
        bad = {k: v for k, v in s["by_dimension"].items() if v}
        print(f"      LLM：{len(s['pages_failed'])}/{s['pages_judged']} 页有问题 {bad or ''}")
        if use_store and (store := await open_store()) is not None:
            body = {"summary": s, "pages": pages}
            await store.put(f"judge/{pid}.json", json.dumps(body, ensure_ascii=False).encode())
    report = build_report(src, out, pages)
    report_path = out / "report.html"
    (out / f"{pid}.html").replace(report_path)
    for c in report.checks:
        mark = {"ok": "", "warn": "[警告] ", "fail": "[不合格] "}[c.level]
        print(
            f"      {mark}{c.code} {c.name}：{c.value}"
            + (f"  {c.detail}" if c.detail and c.level != "ok" else "")
        )

    print(f"\n结论：{LEVEL_CN[report.level]}")
    print(f"报告：{report_path}")
    if open_browser:
        webbrowser.open(report_path.as_uri())
    return 2 if report.level == "fail" else 0


def main() -> int:
    ap = argparse.ArgumentParser(description="解析一篇 PDF 并生成解析报告")
    ap.add_argument("pdf", nargs="?", type=Path, help="PDF 路径；不填则弹出文件选择框")
    ap.add_argument("--force", action="store_true", help="重新调用 MinerU，不复用解析存档")
    ap.add_argument("--no-store", action="store_true", help="不保存到 RustFS")
    ap.add_argument("--no-open", action="store_true", help="不自动打开报告")
    ap.add_argument("--no-judge", action="store_true", help="不运行 LLM 图表检查")
    args = ap.parse_args()

    pdf_path = args.pdf or pick_file()
    if pdf_path is None:
        print("没有选择文件")
        return 1
    if not pdf_path.exists():
        print(f"文件不存在：{pdf_path}")
        return 1
    return asyncio.run(
        run(
            pdf_path.resolve(),
            pdf_path.read_bytes(),
            force=args.force,
            use_store=not args.no_store,
            open_browser=not args.no_open,
            judge=not args.no_judge,
        )
    )


if __name__ == "__main__":
    sys.exit(main())
