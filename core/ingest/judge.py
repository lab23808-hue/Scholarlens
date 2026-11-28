"""解析质检的 LLM 判官：逐页检查图和表格（解析基准线 parse-v1 的一部分）。

规则检查（quality.py）管文字覆盖率、乱码、章节、参考文献这类能算出来的指标；
图表配对和拆合需要「看懂」原文，交给 LLM。判定标准来自 2026-11-28 人工抽查的 5 篇：
单栏正文基本没有问题，错误集中在图表——多张图被并成一张、题注挂错、两张表被识别成一张。
公式暂不检查。

只判断有图表的页（解析结果里有图/表，或原文里有 "Figure N:" / "Table N:" 题注），
其他页不调用 LLM。输入是 PaperIR 和 PDF 文字层，不依赖 MinerU 的原始输出，
任何解析器的结果都能判。
"""

from __future__ import annotations

import asyncio
import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from core.ingest.schema import BBox, Block, PaperIR

JUDGE_VERSION = "fig-table-v3"
DEFAULT_MODEL = "deepseek"  # 模型目录 id，对应 deepseek-chat

# key → (报告里显示的名称, 判定标准)
DIMENSIONS: dict[str, tuple[str, str]] = {
    "figures": (
        "图的拆合",
        "每张图都是独立的一个元素：不同编号的图没有被并成一张；"
        "同一个 Figure 的多个子图合成一张是正确的",
    ),
    "captions": (
        "题注配对",
        "每个图、表的题注就是它自己的题注，编号与原文对应；没有一个元素挂多条题注，"
        "原文有题注的图表没有变成「无题注」，正文段落没有被当成题注",
    ),
    "tables": (
        "表格结构",
        "一张表格元素只包含一张表：单元格里没有另一张表的题注；表头和数值没有整行整列错位或丢失",
    ),
}

Label = Literal["pass", "fail", "na"]

_PROMPT = """你是论文解析质检员，只检查这一页的【图】和【表格】是否解析正确。
正文、公式、章节标题、阅读顺序由其他环节检查，这里一律不管。

下面给出同一页的三部分：
1. 原文里的题注：从 PDF 文字层里找出的 "Figure N:" / "Table N:" 开头的行（可能不全）；
2. 原文文字层：pypdf 直接抽取，表格会变成散乱的数字、图里的坐标轴文字也会混进来，这些不算错误；
3. 解析出的图表：每个元素的编号、所在位置（左栏 / 右栏 / 通栏）、子图数、题注，表格附前几行内容。

检查三项：
{dims}

判为 fail 的典型情况（来自人工抽查）：
- 一个图元素的题注里出现两个不同的编号（"Figure 8: …… Figure 9: ……"），说明两张图被并成了一张；
- 双栏页上，上方通栏的一组子图和下方某一栏里的另一张图被并成一张（子图数偏多、位置横跨通栏和单栏）；
- 原文这一页有 Figure 2、3、4 三个题注，解析结果却只有一两张图，且其中一张挂着多条题注；
- 表格题注整体错位：第一张表「无题注」，第二张表挂着两条题注；
- 表格的某个单元格里出现 "Table N: ……" 这样的题注文字，说明两张并排的表被识别成了一张；
- 原文这一页有 "Table N:" 题注和表格内容，解析结果却没有这张表（表格整体丢失）；
- 表格末尾混进了下一张表的行（行的内容和本表表头明显无关）；
- 同一个 Figure 的子图没有合并：几个相邻的「无编号」图元素紧挨着一个带编号的图，题注只是坐标轴文字。
- 题注不是题注而是一段正文（如 "Table 2, Table 3, and Table 4 present ..."）。

判为 pass 的情况：
- 同一个 Figure 的多个子图（如顶部一排三个子图共用一条题注）合成一张，子图数大于 1 是正常的；
- 原文本来就没有编号题注的图（如首页示意图、附录里的样例截图）显示「无题注」；
- 题注有多句：原文里紧跟在 "Table N." / "Figure N:" 后面的说明句（如 "Here the ResNets have no
  extra parameter ... Fig. 4 shows the training procedures."）都属于题注本身，
  只要这些句子在原文里也紧跟着题注出现，就不算混进了正文；
- 表格单元格里是长段文字（样例文本、提示词模板），这是表格本来的内容；
- 表格内容被截断、合并单元格、数学符号写法不同、个别字符识别差异；
- 题注只有空格、换行、连字符上的差异。

同一个问题只记一项，captions 只管「已经解析出来的图表，题注挂得对不对」：
- 表格整体丢失、两张表被识别成一张、表里混进别的表的行 → 只记 tables，captions 给 pass；
- 图整体丢失、两张图被并成一张、子图没合并 → 只记 figures，captions 给 pass。

每项给出 pass、fail 或 na（这一页没有图 / 没有表），并用一句话说明理由；
fail 时写清是哪个编号、什么问题。只根据给出的内容判断，不要用外部知识。

【原文里的题注】
{captions}

【原文文字层】
{page_text}

【解析出的图表】
{elements}"""

PAGE_TEXT_LIMIT = 8000
TABLE_TEXT_LIMIT = 1200
CAPTION_LIMIT = 300

_RAW_CAPTION = re.compile(
    r"(?:^|\n)\s*((?:Figure|FIGURE|Fig\.|Table|TABLE)\s*[A-Z]?\d+\s*[:.][^\n]{0,80})"
)
_TAG = re.compile(r"<[^>]+>")
_ROW_END = re.compile(r"</tr\s*>", re.I)
_CELL_END = re.compile(r"</t[dh]\s*>", re.I)


class DimResult(BaseModel):
    label: Label
    reason: str = ""


class PageChecks(BaseModel):
    figures: DimResult
    captions: DimResult
    tables: DimResult


class _Schema(BaseModel):
    checks: PageChecks = Field(description="图的拆合、题注配对、表格结构三项判断")


# --------------------------------------------------------------------------- #
# 输入整理
# --------------------------------------------------------------------------- #


def _column(bb: BBox) -> str:
    """坐标按 0–1000 归一化；页面中线约在 500。"""
    if bb.x1 <= 540:
        return "左栏"
    if bb.x0 >= 460:
        return "右栏"
    return "通栏"


def _table_rows(html: str) -> str:
    text = _CELL_END.sub(" | ", _ROW_END.sub("\n", html))
    rows = [" ".join(_TAG.sub(" ", r).split()) for r in text.split("\n")]
    out = "\n".join(r for r in rows if r.strip(" |"))
    return out[:TABLE_TEXT_LIMIT] + ("…（已截断）" if len(out) > TABLE_TEXT_LIMIT else "")


def _describe(b: Block, page: int) -> str:
    kind = "图" if b.type == "figure" else "表"
    here = [bb for bb in b.bboxes if bb.page == page]
    where = "、".join(_column(bb) for bb in here)
    caption = " ".join((b.caption or "").split())[:CAPTION_LIMIT] or "（无题注）"
    head = f"[{kind}] {b.label or '（无编号）'}｜位置：{where}"
    if b.type == "figure" and len(b.bboxes) > 1:
        head += f"｜由 {len(b.bboxes)} 张子图合并"
    lines = [head, f"  题注：{caption}"]
    if b.sub_captions:
        lines.append(f"  子图小标题：{' ｜ '.join(b.sub_captions)}")
    if b.type == "table":
        lines.append(
            "  内容：\n" + "\n".join(f"    {r}" for r in _table_rows(b.content).splitlines())
        )
    return "\n".join(lines)


def page_inputs(paper: PaperIR, page_texts: list[str]) -> dict[int, dict[str, str]]:
    """需要判断的页（从 1 开始）→ 三部分输入。没有图表的页不在结果里。"""
    visual = [b for b in paper.blocks if b.type in ("figure", "table")]
    out: dict[int, dict[str, str]] = {}
    for i, raw in enumerate(page_texts):
        page = i + 1
        elems = [b for b in visual if any(bb.page == page for bb in b.bboxes)]
        raw_caps = [" ".join(m.group(1).split()) for m in _RAW_CAPTION.finditer(raw)]
        if not elems and not raw_caps:
            continue
        out[page] = {
            "captions": "\n".join(raw_caps) or "（没有找到）",
            "page_text": raw[:PAGE_TEXT_LIMIT] or "（无文字层）",
            "elements": "\n".join(_describe(b, page) for b in elems) or "（没有解析出图表）",
        }
    return out


# --------------------------------------------------------------------------- #
# 判断
# --------------------------------------------------------------------------- #


async def judge_page(llm: Any, inputs: dict[str, str], *, model: str) -> dict[str, Any]:
    dims = "\n".join(f"- {k}（{name}）：{desc}" for k, (name, desc) in DIMENSIONS.items())
    prompt = _PROMPT.format(dims=dims, **inputs)
    err = ""
    for _ in range(2):  # 偶尔返回的 JSON 不合格式，重试一次
        try:
            out = await llm.structured(prompt, _Schema, model=model)
        except Exception as exc:  # noqa: BLE001  单页失败不影响其他页
            err = f"{type(exc).__name__}: {str(exc)[:200]}"
            continue
        checks = dedupe(out.checks.model_dump())
        failed = any(v["label"] == "fail" for v in checks.values())
        return {"overall": "fail" if failed else "pass", "checks": checks}
    return {"overall": "error", "checks": {}, "note": err}


def dedupe(checks: dict[str, Any]) -> dict[str, Any]:
    """同一页已经记了 figures 或 tables 的问题，captions 不再重复记。
    提示词里写了这条规则，但模型常把「表丢了，所以题注没挂上」再记一次。"""
    owner = next((k for k in ("tables", "figures") if checks[k]["label"] == "fail"), None)
    if owner and checks["captions"]["label"] == "fail":
        checks["captions"] = {"label": "pass", "reason": f"同页问题已记在 {owner}"}
    return checks


async def judge_paper(
    paper: PaperIR,
    page_texts: list[str],
    llm: Any,
    *,
    model: str = DEFAULT_MODEL,
    concurrency: int = 8,
    skip_pages: dict[int, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """逐页判断。返回每页一个 dict：{page, overall, checks{维度: {label, reason}}, note?}。

    overall：pass / fail / na（本页没有图表，不调用 LLM）/ error（调用失败）。
    skip_pages 里已有结果的页直接沿用（评测端用来做缓存）。
    """
    inputs = page_inputs(paper, page_texts)
    sem = asyncio.Semaphore(concurrency)

    async def one(page: int) -> dict[str, Any]:
        if skip_pages and page in skip_pages:
            return skip_pages[page]
        if page not in inputs:
            return {"page": page, "overall": "na", "checks": {}, "note": "本页没有图表"}
        async with sem:
            res = await judge_page(llm, inputs[page], model=model)
        return {"page": page, **res}

    return list(await asyncio.gather(*(one(i + 1) for i in range(len(page_texts)))))


def summarize(pages: list[dict[str, Any]]) -> dict[str, Any]:
    """一篇论文的汇总：判断了哪些页、有问题的页、每个维度不通过的页。"""
    judged = [p for p in pages if p["overall"] in ("pass", "fail")]
    return {
        "version": JUDGE_VERSION,
        "pages_judged": len(judged),
        "pages_failed": [p["page"] for p in judged if p["overall"] == "fail"],
        "pages_error": [p["page"] for p in pages if p["overall"] == "error"],
        "by_dimension": {
            k: [p["page"] for p in judged if p["checks"].get(k, {}).get("label") == "fail"]
            for k in DIMENSIONS
        },
    }
