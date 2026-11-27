"""解析规则检查与报告里的表格 HTML 清洗。"""

import json
from pathlib import Path

from core.adapters.mineru_cloud import content_list_to_paper_ir
from core.ingest.quality import check_paper, words
from eval.parse_report import safe_table_html

SAMPLE = json.loads(
    (Path(__file__).parent / "fixtures" / "mineru_content_list_sample.json").read_text("utf-8")
)


def _pages_from(content_list):
    """用解析结果自己拼出「PDF 文字层」，覆盖率应接近 100%。"""
    n = max(it.get("page_idx", 0) for it in content_list) + 1
    pages = [""] * n
    for it in content_list:
        pages[it.get("page_idx", 0)] += " " + (it.get("text") or "")
    return pages


def _codes(report):
    return {c.code: c for c in report.checks}


def test_words_merges_hyphen_breaks_and_strips_tags():
    assert words("lan-\nguage <td>model</td> of") == {"language", "model"}


def test_clean_sample_passes_core_checks():
    paper = content_list_to_paper_ir(SAMPLE, paper_id="pid")
    r = _codes(check_paper(paper, SAMPLE, _pages_from(SAMPLE)))
    assert r["P-02"].level == "ok"
    assert r["P-03"].level == "ok"
    assert r["P-04"].level == "ok"
    assert r["P-06"].level == "ok"
    assert r["P-07"].level == "ok"


def test_low_coverage_fails_upload():
    paper = content_list_to_paper_ir(SAMPLE, paper_id="pid")
    pages = _pages_from(SAMPLE)
    letters = "abcdefghijklmnopqrstuvwxyz"
    pages[0] += " " + " ".join(
        f"zz{a}{b}{c}" for a in letters for b in letters for c in letters[:4]
    )
    report = check_paper(paper, SAMPLE, pages)
    assert _codes(report)["P-02"].level == "fail"
    assert report.level == "fail"


def test_html_in_title_is_flagged():
    paper = content_list_to_paper_ir(SAMPLE, paper_id="pid")
    paper.title = "<sup>Ì</sup>RULER: What's the Real Context Size"
    assert _codes(check_paper(paper, SAMPLE, _pages_from(SAMPLE)))["P-03"].level == "warn"


def test_figure_with_table_caption_is_flagged():
    paper = content_list_to_paper_ir(SAMPLE, paper_id="pid")
    fig = next(b for b in paper.blocks if b.type == "figure")
    fig.caption = "Table 4: Model flops utilization"
    r = _codes(check_paper(paper, SAMPLE, _pages_from(SAMPLE)))
    assert r["P-09"].level == "warn" and "Table" in r["P-09"].detail


def test_empty_text_blocks_are_counted_not_warned():
    base = sum(1 for it in SAMPLE if it["type"] == "text" and not it.get("text", "").strip())
    cl = SAMPLE + [{"type": "text", "text": "", "bbox": [1, 2, 3, 4], "page_idx": 0}]
    paper = content_list_to_paper_ir(cl, paper_id="pid")
    r = _codes(check_paper(paper, cl, _pages_from(cl)))
    assert r["P-12"].level == "ok" and r["P-12"].value == f"{base + 1} 个"


def test_safe_table_html_keeps_structure_drops_everything_else():
    raw = (
        '<table onclick="x"><tr><td rowspan="2" style="a">7.2 &lt;</td>'
        "<script>alert(1)</script></tr></table>"
    )
    out = safe_table_html(raw)
    assert out.startswith("<table>") and '<td rowspan="2">' in out
    assert (
        "script" not in out.replace("alert(1)", "") and "onclick" not in out and "style" not in out
    )
