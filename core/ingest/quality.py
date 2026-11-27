"""解析质量规则检查（RAG MVP 方案 A1.2）。

纯函数，输入 MinerU 的 content_list、归一化后的 PaperIR，以及 PDF 自带的文字层（每页一段），
输出一份带等级的报告：
    fail  严重错误，上传应被拒绝
    warn  可以入库，但需要提示/记录
    ok    通过

阈值是初始值，用评测语料的实际分布校准后写入 eval/standards/parse_v1.md。
"""

from __future__ import annotations

import html
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, Literal

from core.ingest.schema import PaperIR

Level = Literal["ok", "warn", "fail"]
_RANK = {"ok": 0, "warn": 1, "fail": 2}

# 阈值（初始值）
COVERAGE_FAIL = 0.60
COVERAGE_WARN = 0.85
EMPTY_PAGE_FAIL_RATIO = 0.30
GARBLED_FAIL = 0.05
GARBLED_WARN = 0.01
MIN_ABSTRACT_CHARS = 300
MIN_SECTIONS = 3
PAGE_HAS_TEXT_WORDS = 40  # PDF 文字层多于这么多词的页才算「有内容」，用来判断解析是否漏页

_WORD = re.compile(r"[a-z]{3,}")
_TAG = re.compile(r"<[^>]+>")
_HYPHEN_BREAK = re.compile(r"(\w)-\s*\n\s*(\w)")
_HTML_IN_TEXT = re.compile(r"</?(?:sup|sub|span|b|i|em|strong|br)\b[^>]*>", re.I)
_SECTION_NO = re.compile(r"^\s*(?:\d+|[A-Z])(?:\.\d+)*\.?\s+\S")
_TABLE_ROW = re.compile(r"<tr\b", re.I)
# 替换字符、私用区、C0/C1 控制字符（不含常见空白）
_GARBLED = re.compile(r"[�-\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_CAPTION_IS_TABLE = re.compile(r"^\s*(?:Table|TABLE|Tab\.)\s*\d|^\s*表\s*\d")
_CAPTION_IS_FIGURE = re.compile(r"^\s*(?:Figure|FIGURE|Fig\.)\s*\d|^\s*图\s*\d")


@dataclass
class Check:
    code: str
    name: str
    level: Level
    value: str
    detail: str = ""


@dataclass
class QualityReport:
    paper_id: str
    level: Level
    checks: list[Check]
    page_coverage: list[float | None] = field(
        default_factory=list
    )  # 每页文字覆盖率，None=该页无文字层

    def to_dict(self) -> dict[str, Any]:
        return {
            "paper_id": self.paper_id,
            "level": self.level,
            "checks": [c.__dict__ for c in self.checks],
            "page_coverage": self.page_coverage,
        }


def words(text: str) -> set[str]:
    """用于覆盖率比较的词集合：小写、去 HTML 标签、合并行尾连字符断词、只取 ≥3 个字母的词。"""
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    text = html.unescape(_TAG.sub(" ", text)).lower()
    return set(_WORD.findall(text))


def item_text(item: dict[str, Any]) -> str:
    """content_list 一个元素里所有可读文字（正文、题注、脚注、表格体、代码）。"""
    parts: list[str] = []
    for k, v in item.items():
        if k in ("text", "content", "table_body", "code_body") and isinstance(v, str):
            parts.append(v)
        elif k.endswith(("_caption", "_footnote")) and isinstance(v, list):
            parts.extend(x for x in v if isinstance(x, str))
    return "\n".join(parts)


def _worst(levels: Iterable[Level]) -> Level:
    return max(levels, key=_RANK.__getitem__, default="ok")


def check_paper(
    paper: PaperIR,
    content_list: list[dict[str, Any]],
    pdf_pages: list[str],
    *,
    source_hint: str | None = None,
) -> QualityReport:
    checks: list[Check] = []
    n_pages = len(pdf_pages)

    # 每页 MinerU 抽到的文字
    parsed_by_page: list[list[str]] = [[] for _ in range(n_pages)]
    for it in content_list:
        p = it.get("page_idx", 0)
        if 0 <= p < n_pages:
            parsed_by_page[p].append(item_text(it))

    # P-02 文字覆盖率：PDF 文字层的词有多少出现在解析结果里
    page_cov: list[float | None] = []
    pdf_all: set[str] = set()
    parsed_all: set[str] = set()
    for raw, parsed in zip(pdf_pages, parsed_by_page, strict=True):
        w_pdf, w_parsed = words(raw), words("\n".join(parsed))
        pdf_all |= w_pdf
        parsed_all |= w_parsed
        page_cov.append(len(w_pdf & w_parsed) / len(w_pdf) if len(w_pdf) >= 10 else None)
    if pdf_all:
        cov = len(pdf_all & parsed_all) / len(pdf_all)
        lvl: Level = "fail" if cov < COVERAGE_FAIL else "warn" if cov < COVERAGE_WARN else "ok"
        low = [i + 1 for i, c in enumerate(page_cov) if c is not None and c < COVERAGE_WARN]
        checks.append(
            Check(
                "P-02",
                "文字覆盖率",
                lvl,
                f"{cov:.1%}",
                f"低于 {COVERAGE_WARN:.0%} 的页：{low}" if low else "",
            )
        )
    else:
        checks.append(
            Check("P-02", "文字覆盖率", "warn", "n/a", "PDF 没有文字层（可能是扫描件），无法计算")
        )

    # P-03 标题
    title = paper.title.strip()
    bad_title = (
        not title or title in {paper.paper_id, source_hint or ""} or title.lower().endswith(".pdf")
    )
    if bad_title:
        checks.append(Check("P-03", "标题", "warn", title[:60] or "(空)", "未识别出标题"))
    elif _HTML_IN_TEXT.search(title) or _GARBLED.search(title):
        checks.append(Check("P-03", "标题", "warn", title[:60], "标题里混入了 HTML 标签或乱码"))
    else:
        checks.append(Check("P-03", "标题", "ok", title[:60]))

    # P-04 摘要
    n_abs = len(paper.abstract)
    checks.append(
        Check(
            "P-04",
            "摘要",
            "ok" if n_abs >= MIN_ABSTRACT_CHARS else "warn",
            f"{n_abs} 字符",
            "" if n_abs >= MIN_ABSTRACT_CHARS else "摘要过短或未识别出 Abstract 标题",
        )
    )

    # P-05 章节结构：带编号的一级章节数
    top = {b.section_path[0] for b in paper.blocks if b.section_path}
    numbered = sorted(s for s in top if _SECTION_NO.match(s))
    checks.append(
        Check(
            "P-05",
            "章节结构",
            "ok" if len(numbered) >= MIN_SECTIONS else "warn",
            f"{len(numbered)} 个编号章节",
            "" if len(numbered) >= MIN_SECTIONS else f"识别到的顶层章节：{sorted(top)[:8]}",
        )
    )

    # P-06 页面覆盖：PDF 有文字但解析结果为空的页
    content_pages = [i for i, raw in enumerate(pdf_pages) if len(words(raw)) >= PAGE_HAS_TEXT_WORDS]
    empty = [i + 1 for i in content_pages if not "".join(parsed_by_page[i]).strip()]
    ratio = len(empty) / len(content_pages) if content_pages else 0.0
    lvl = "fail" if ratio > EMPTY_PAGE_FAIL_RATIO else "warn" if empty else "ok"
    checks.append(
        Check(
            "P-06",
            "页面覆盖",
            lvl,
            f"{len(empty)}/{len(content_pages)} 页为空",
            f"空页：{empty}" if empty else "",
        )
    )

    # P-07 乱码率
    all_text = "".join(item_text(it) for it in content_list)
    bad = len(_GARBLED.findall(all_text))
    g = bad / len(all_text) if all_text else 0.0
    lvl = "fail" if g > GARBLED_FAIL else "warn" if g > GARBLED_WARN else "ok"
    checks.append(Check("P-07", "乱码率", lvl, f"{g:.2%}", f"{bad} 个异常字符" if bad else ""))

    # P-08 参考文献
    n_ref = len(paper.references)
    checks.append(
        Check(
            "P-08",
            "参考文献",
            "ok" if n_ref else "warn",
            f"{n_ref} 条",
            "" if n_ref else "未识别出参考文献",
        )
    )

    # P-09 题注：类型与题注不一致（如图的题注是 Table N）、主图表缺编号
    issues: list[str] = []
    for b in paper.blocks:
        cap = b.caption or ""
        if b.type == "figure" and _CAPTION_IS_TABLE.match(cap):
            issues.append(f"{b.id} 是图但题注以 Table 开头")
        if b.type == "table" and _CAPTION_IS_FIGURE.match(cap):
            issues.append(f"{b.id} 是表但题注以 Figure 开头")
    tables = [b for b in paper.blocks if b.type == "table"]
    tables_no_cap = [b.id for b in tables if not b.caption]
    if tables_no_cap:
        issues.append(f"{len(tables_no_cap)}/{len(tables)} 张表没有题注")
    figs = [b for b in paper.blocks if b.type == "figure"]
    labeled_figs = sum(1 for b in figs if b.label)
    checks.append(
        Check(
            "P-09",
            "题注",
            "warn" if issues else "ok",
            f"表 {len(tables) - len(tables_no_cap)}/{len(tables)} 有题注，"
            f"图 {labeled_figs}/{len(figs)} 有编号",
            "；".join(issues[:6]),
        )
    )

    # P-10 表格内容
    bad_tables = [b.id for b in tables if len(_TABLE_ROW.findall(b.content)) < 2]
    checks.append(
        Check(
            "P-10",
            "表格内容",
            "warn" if bad_tables else "ok",
            f"{len(tables) - len(bad_tables)}/{len(tables)} 张表结构正常",
            f"少于 2 行或为空：{bad_tables[:6]}" if bad_tables else "",
        )
    )

    # P-11 被丢弃的内容：页脚注、表/图脚注当前不进入 PaperIR，记录数量供人工判断是否丢了正文信息
    dropped = sum(1 for it in content_list if it.get("type") == "page_footnote")
    dropped += sum(
        len(v)
        for it in content_list
        for k, v in it.items()
        if k.endswith("_footnote") and isinstance(v, list)
    )
    checks.append(
        Check("P-11", "被丢弃的脚注", "ok", f"{dropped} 条", "页脚注、表脚注、图脚注当前不入库")
    )

    # P-12 空文本块：MinerU 会把跨页段落的下半截并入上一页的段落，并在原位置留一个空文本块。
    # 在 20 篇语料上核对过（取空块区域内的 PDF 原文去解析结果里找），119 个里 117 个内容都在，
    # 所以只计数提示，真正的漏解析由 P-02 文字覆盖率负责发现。
    empties = [
        it.get("page_idx", 0) + 1
        for it in content_list
        if it.get("type") == "text" and not (it.get("text") or "").strip()
    ]
    checks.append(
        Check(
            "P-12",
            "跨页续段（空文本块）",
            "ok",
            f"{len(empties)} 个",
            f"所在页：{sorted(set(empties))}，内容已并入上一段" if empties else "",
        )
    )

    checks.insert(0, Check("P-01", "MinerU 解析", "ok", "成功"))
    return QualityReport(paper.paper_id, _worst(c.level for c in checks), checks, page_cov)


def pdf_page_texts(pdf_bytes: bytes) -> list[str]:
    """用 pypdf 抽取每页文字层。扫描件会得到空字符串。"""
    import io
    import logging

    from pypdf import PdfReader

    logging.getLogger("pypdf").setLevel(
        logging.ERROR
    )  # 少数 Type1 字体缺 fontTools 的提示，不影响取词
    reader = PdfReader(io.BytesIO(pdf_bytes))
    out = []
    for page in reader.pages:
        try:
            out.append(page.extract_text() or "")
        except Exception:  # noqa: BLE001  个别页面字体损坏时不影响其他页
            out.append("")
    return out
