"""LLM 逐页解析判断（RAG MVP 方案 A1.4）。

对每一页，把 PDF 自带的文字层和解析结果一起交给 LLM，按 6 个维度判断解析是否正确。
规则检查发现不了的问题（阅读顺序、标题层级、题注配错、公式被拆开）主要靠它。

只改判断标准（维度、提示词、截断长度）时改这个文件。结果缓存在
<输出目录>/judge/<paper_id>.json，已有结果默认复用，不重复调用 LLM。
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from core.ingest.quality import pdf_page_texts
from eval.parse_report.entries import build_entries
from eval.parse_report.sources import PaperSource

Label = Literal["pass", "fail", "na"]

DIMENSIONS: dict[str, str] = {
    "completeness": "原文中的正文段落都出现在解析结果中（允许换行、连字符、空白差异）",
    "order": "解析块的阅读顺序与原文一致，双栏论文没有左右栏串行",
    "headings": "章节标题被识别为标题，没有把正文当标题、也没有把标题当正文",
    "captions": "每个表、图的题注正确，没有配错，没有把正文当题注",
    "noise": "页眉、页脚、页码、水印没有混进正文",
    "formulas": "公式完整，没有被拆成多段，也没有混进正文",
}

PAGE_TEXT_LIMIT = 12000  # 每页原文最多给多少字符（正常一页 3000–6000）
TABLE_TEXT_LIMIT = 1500  # 表格内容只给前这么多字符，并标出「已截断」
PARSED_TEXT_LIMIT = 15000  # 每页解析结果最多给多少字符
CARRY_OVER_CHARS = 1500  # 附在下一页前面的「上一页最后一段」取末尾多少字符

_PROMPT = """你是论文解析质检员。下面是同一页 PDF 的「原文文字层」和「解析结果」。
原文文字层由 PDF 直接抽取，可能有断行、连字符、公式乱码，这些不算解析错误。
解析结果按阅读顺序排列，每行开头的方括号是块类型：
[标题] [正文] [作者/摘要] [表格] [图] [公式] [参考文献] [已丢弃]。
- [作者/摘要]：论文首页的作者、单位和摘要，单独存放，属于正常处理。
- [已丢弃]：页眉、页脚、页码、页边注、无信息量的脚注，不进入正文，属于正常处理。
- [表格] 只给出题注和表格前一部分，末尾标有「…（已截断）」的不算解析缺失。
- 跨页的段落会被整段并入上一页。解析结果第一行给出了上一页的最后一段正文，
  本页开头的文字如果出现在这一行里，就算已被解析，不算缺失。
- 图片内部的文字（坐标轴、图例、流程图里的标签）不需要出现在解析结果中。
- 由多张子图合并成的图只列一次，标有「由 n 张子图合并」。

逐项检查，只根据给出的内容判断，不要用外部知识：
{dims}

每项给出 pass（没有问题）、fail（有问题）或 na（这一页不涉及），并用一句话说明理由。
只有确实存在解析错误时才给 fail，并写出具体是哪一段、什么问题；
上面列出的「属于正常处理」的情况一律给 pass。
overall：任何一项 fail 则为 fail，否则为 pass。

【原文文字层】
{page_text}

【解析结果】
{parsed}"""

_KIND_CN = {
    "title": "标题",
    "heading": "标题",
    "meta": "作者/摘要",
    "text": "正文",
    "table": "表格",
    "figure": "图",
    "equation": "公式",
    "code": "代码",
    "ref": "参考文献",
    "dropped": "已丢弃",
    "empty": "跨页续段",
}
_TAG = re.compile(r"<[^>]+>")


class DimResult(BaseModel):
    label: Label
    reason: str = ""


class PageJudgement(BaseModel):
    completeness: DimResult
    order: DimResult
    headings: DimResult
    captions: DimResult
    noise: DimResult
    formulas: DimResult
    overall: Literal["pass", "fail"] = "pass"


class _Schema(BaseModel):
    """给 LLM 的输出格式。"""

    checks: PageJudgement = Field(description="6 个维度的判断")


def _page_inputs(src: PaperSource) -> list[tuple[str, str]]:
    """每页的 (原文文字层, 解析结果文本)。"""
    pdf_pages = pdf_page_texts(src.pdf)
    parsed: list[list[str]] = [[] for _ in pdf_pages]
    shown_figures: set[str] = set()  # 合并后的多子图只输出一次
    for ent in build_entries(src.paper, src.content_list):
        p = ent["page"]
        if not 0 <= p < len(parsed) or ent["kind"] == "empty":
            continue
        kind = _KIND_CN.get(ent["kind"], ent["kind"])
        main, blocks = ent.get("main"), ent.get("blocks") or []
        for lb in ent.get("leftover", []):  # 从题注还回正文流的段落，位置在元素之前
            parsed[p].append(f"[正文] {' '.join(lb.content.split())}")
        if ent["kind"] == "table" and main is not None:
            cells = " ".join(_TAG.sub(" ", main.content).split())
            if len(cells) > TABLE_TEXT_LIMIT:
                cells = cells[:TABLE_TEXT_LIMIT] + "…（已截断）"
            body = f"{main.caption or '（无题注）'} | {cells}"
        elif ent["kind"] == "figure" and main is not None:
            if main.id in shown_figures:
                continue
            shown_figures.add(main.id)
            n = len(main.bboxes)
            subs = f" 子图：{' ｜ '.join(main.sub_captions)}" if main.sub_captions else ""
            body = (
                f"{main.caption or '（无题注）'}{f'（由 {n} 张子图合并）' if n > 1 else ''}{subs}"
            )
        elif ent["kind"] == "equation" and main is not None:
            body = f"{main.label or ''} {main.content}"
        elif ent["kind"] == "text" and blocks:
            body = blocks[0].content
        else:
            body = ent.get("content") or ""
        body = " ".join(str(body).split())
        parsed[p].append(f"[{kind}] {body}")
    # 跨页段落被并进上一页的最后一段，把它附在本页前面，避免把「并入上一页」误判为缺失
    out = []
    for i, (raw, lines) in enumerate(zip(pdf_pages, parsed, strict=True)):
        prev = next((x for x in reversed(parsed[i - 1]) if x.startswith("[正文]")), "") if i else ""
        tail = prev.removeprefix("[正文] ")[-CARRY_OVER_CHARS:]
        head = f"[上一页最后一段正文，可能延续到本页开头] …{tail}\n" if prev else ""
        out.append((raw[:PAGE_TEXT_LIMIT], (head + "\n".join(lines))[:PARSED_TEXT_LIMIT]))
    return out


async def judge_paper(
    src: PaperSource,
    llm: Any,
    *,
    model: str,
    cache_dir: Path,
    concurrency: int = 8,
    force: bool = False,
) -> list[dict[str, Any]]:
    """逐页判断一篇论文。返回每页一个 dict：{page, overall, checks{维度: {label, reason}}}。"""
    cache = cache_dir / f"{src.paper_id}.json"
    # 有缓存时只重跑上次调用失败的页（如限流、余额不足），已判断过的页不再花钱
    cached: dict[int, dict[str, Any]] = {}
    if not force:
        cached = await asyncio.to_thread(_load_cache, cache)
        if cached and all(p["overall"] != "error" for p in cached.values()):
            return [cached[k] for k in sorted(cached)]

    dims = "\n".join(f"- {k}：{v}" for k, v in DIMENSIONS.items())
    sem = asyncio.Semaphore(concurrency)

    async def one(i: int, raw: str, parsed: str) -> dict[str, Any]:
        if len(raw.split()) < 20 and not parsed:
            return {"page": i + 1, "overall": "na", "checks": {}, "note": "空白页"}
        prompt = _PROMPT.format(
            dims=dims, page_text=raw or "（无文字层）", parsed=parsed or "（无）"
        )
        async with sem:
            out: _Schema | None = None
            err = ""
            for _ in range(2):  # 偶尔返回的 JSON 不合格式，重试一次
                try:
                    out = await llm.structured(prompt, _Schema, model=model)
                    break
                except Exception as exc:  # noqa: BLE001  单页失败不影响其他页
                    err = f"{type(exc).__name__}: {str(exc)[:200]}"
            if out is None:
                return {"page": i + 1, "overall": "error", "checks": {}, "note": err}
        checks = out.checks.model_dump()
        overall = checks.pop("overall")
        if any(v["label"] == "fail" for v in checks.values()):
            overall = "fail"
        return {"page": i + 1, "overall": overall, "checks": checks}

    async def keep_or_run(i: int, raw: str, parsed: str) -> dict[str, Any]:
        old = cached.get(i + 1)
        return old if old is not None and old["overall"] != "error" else await one(i, raw, parsed)

    inputs = _page_inputs(src)
    pages = await asyncio.gather(*(keep_or_run(i, r, p) for i, (r, p) in enumerate(inputs)))
    await asyncio.to_thread(_save_cache, cache, src.paper_id, model, list(pages))
    return list(pages)


def _load_cache(cache: Path) -> dict[int, dict[str, Any]]:
    if not cache.exists():
        return {}
    return {p["page"]: p for p in json.loads(cache.read_text("utf-8"))["pages"]}


def _save_cache(cache: Path, paper_id: str, model: str, pages: list[dict[str, Any]]) -> None:
    cache.parent.mkdir(parents=True, exist_ok=True)
    body = {"paper_id": paper_id, "model": model, "pages": pages}
    cache.write_text(json.dumps(body, ensure_ascii=False, indent=1), "utf-8")


def summarize(pages: list[dict[str, Any]]) -> dict[str, Any]:
    """一篇论文的汇总：有问题的页、每个维度的不通过页数。"""
    judged = [p for p in pages if p["overall"] in ("pass", "fail")]
    fails = {
        k: [p["page"] for p in judged if p["checks"].get(k, {}).get("label") == "fail"]
        for k in DIMENSIONS
    }
    return {
        "pages_judged": len(judged),
        "pages_failed": [p["page"] for p in judged if p["overall"] == "fail"],
        "pages_error": [p["page"] for p in pages if p["overall"] == "error"],
        "by_dimension": {k: len(v) for k, v in fails.items()},
    }
