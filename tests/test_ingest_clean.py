"""解析后文本清洗与多子图合并。"""

from core.ingest.clean import (
    clean_table_html,
    clean_text,
    clean_title,
    compact_latex,
    is_useful_footnote,
)
from core.ingest.figures import group_subfigures
from core.ingest.schema import BBox, Block

# ---- 文本清洗 ----


def test_footnote_marker_and_title_garbage_removed():
    assert (
        clean_text("agnostic to input length;<sup>3</sup> they map")
        == "agnostic to input length; they map"
    )
    assert clean_text("<sup>Ì</sup>RULER: What&#x27;s") == "RULER: What's"


def test_real_superscript_kept_as_latex():
    assert clean_text("10<sup>-3</sup> lr") == "10^{-3} lr"


def test_invisible_chars_and_ligatures():
    assert clean_text("predict \x0f ﬁne­tune​") == "predict finetune"


def test_inline_latex_compacted_without_changing_meaning():
    assert clean_text("where $\\mathbf { \\delta } q _ { m } , k _ { n }$ are") == (
        "where $\\mathbf{\\delta} q_{m} , k_{n}$ are"
    )
    assert (
        compact_latex("\\pmb { p } _ { i } \\in \\mathbb { R } ^ { d }")
        == "\\pmb{p}_{i} \\in \\mathbb{R}^{d}"
    )


def test_decimals_untouched():
    assert clean_text("perplexity of 3.2 at 128K") == "perplexity of 3.2 at 128K"


def test_table_cells_simple_math_unwrapped():
    body = (
        "<table><tr><td>$L = 512$</td><td>$\\text{ALiBi}$</td>"
        "<td>$>10^3$</td><td>$\\alpha + 1$</td></tr></table>"
    )
    out = clean_table_html(body)
    assert "<td>L = 512</td>" in out and "<td>ALiBi</td>" in out and "<td>>10^3</td>" in out
    assert "<td>$\\alpha + 1$</td>" in out


def test_title_hyphen_break_joined_only_when_spurious():
    body = "large language models with long-context fine-tuning of language models"
    assert clean_title("LARGE LAN-GUAGE MODELS", body) == "LARGE LANGUAGE MODELS"
    assert clean_title("LONG-CONTEXT FINE-TUNING", body) == "LONG-CONTEXT FINE-TUNING"


def test_footnote_filter():
    assert is_useful_footnote(
        "<sup>1</sup>A stack of multiple CNN layers can also capture longer relations."
    )
    assert not is_useful_footnote(
        "34th Conference on Neural Information Processing Systems (NeurIPS 2020)."
    )
    assert not is_useful_footnote("<sup>∗</sup>Equal contribution.")
    assert not is_useful_footnote("<sup>2</sup>https://github.com/foo/bar")
    assert not is_useful_footnote("Code: https://github.com/lhao499/llm_large_context")
    assert is_useful_footnote(
        "We use the code from https://github.com/x/y with minor changes to batching."
    )


# ---- 多子图合并 ----


def _fig(i, page, y0, y1, x0=100, caption=None, label=None):
    return Block(
        id=f"p:b{i}",
        type="figure",
        content="",
        bboxes=[BBox(page=page, x0=x0, y0=y0, x1=x0 + 150, y1=y1)],
        caption=caption,
        label=label,
        label_no=int(label.split()[-1]) if label else None,
        img_paths=[f"images/{i}.jpg"],
    )


def _text(i, page, y0):
    return Block(
        id=f"p:b{i}",
        type="text",
        content="x",
        bboxes=[BBox(page=page, x0=0, y0=y0, x1=900, y1=y0 + 30)],
    )


def test_side_by_side_panels_merged_into_captioned_figure():
    blocks = [
        _fig(0, 5, 100, 300, 100),
        _fig(1, 5, 100, 300, 300),
        _fig(2, 5, 100, 300, 500),
        _fig(3, 5, 100, 300, 700, caption="Figure 4: Comparison", label="Figure 4"),
    ]
    out = group_subfigures(blocks)
    assert len(out) == 1
    f = out[0]
    assert f.label == "Figure 4" and len(f.bboxes) == 4 and len(f.img_paths) == 4


def test_sub_captions_collected():
    blocks = [
        _fig(0, 2, 100, 300, caption="(a) RoPE"),
        _fig(1, 2, 100, 300, 400, caption="(b) ALiBi"),
        _fig(2, 2, 320, 340, caption="Figure 2: Two encodings", label="Figure 2"),
    ]
    out = group_subfigures(blocks)
    assert len(out) == 1 and out[0].sub_captions == ["(a) RoPE", "(b) ALiBi"]


def test_two_numbered_figures_in_one_row_stay_separate():
    blocks = [
        _fig(0, 3, 100, 300, 100),
        _fig(1, 3, 100, 300, 300, caption="Figure 3: A", label="Figure 3"),
        _fig(2, 3, 100, 300, 500),
        _fig(3, 3, 100, 300, 700, caption="Figure 4: B", label="Figure 4"),
    ]
    out = group_subfigures(blocks)
    assert [b.label for b in out] == ["Figure 3", "Figure 4"]
    assert all(len(b.bboxes) == 2 for b in out)


def test_not_merged_across_text_page_or_large_gap():
    across_text = [
        _fig(0, 1, 100, 200),
        _text(1, 1, 210),
        _fig(2, 1, 250, 400, caption="Figure 1: x", label="Figure 1"),
    ]
    assert len(group_subfigures(across_text)) == 3
    across_page = [
        _fig(0, 1, 700, 900),
        _fig(1, 2, 100, 300, caption="Figure 1: x", label="Figure 1"),
    ]
    assert len(group_subfigures(across_page)) == 2
    far = [_fig(0, 1, 100, 200), _fig(1, 1, 700, 900, caption="Figure 1: x", label="Figure 1")]
    assert len(group_subfigures(far)) == 2


def test_unlabeled_run_left_alone():
    blocks = [_fig(0, 1, 100, 300), _fig(1, 1, 100, 300, 400)]
    assert len(group_subfigures(blocks)) == 2


def test_caption_recognized_as_text_becomes_figure_caption():
    cap = Block(
        id="p:b2",
        type="text",
        content="Figure 5: Comparison of LWM series",
        bboxes=[BBox(page=9, x0=100, y0=340, x1=800, y1=430)],
    )
    blocks = [_fig(0, 9, 95, 272, 100), _fig(1, 9, 95, 272, 500), cap, _text(3, 9, 500)]
    out = group_subfigures(blocks)
    assert [b.type for b in out] == ["figure", "text"]
    assert (
        out[0].label == "Figure 5"
        and out[0].caption.startswith("Figure 5:")
        and len(out[0].bboxes) == 3
    )


def test_figure_in_one_column_with_text_beside_not_merged_into_top_row():
    # LostInTheMiddle 第 8 页：顶部通栏的组图，下面左栏一张图、右栏是正文
    def fig(i, x0, y0, x1, y1, label=None):
        return Block(
            id=f"p:b{i}",
            type="figure",
            content="",
            bboxes=[BBox(page=8, x0=x0, y0=y0, x1=x1, y1=y1)],
            label=label,
            caption=f"{label}: x" if label else None,
        )

    beside = Block(
        id="p:b4", type="text", content="x", bboxes=[BBox(page=8, x0=509, y0=424, x1=887, y1=585)]
    )
    blocks = [
        fig(0, 119, 72, 378, 211),
        fig(1, 376, 72, 631, 211),
        fig(2, 631, 72, 880, 210),
        fig(3, 141, 356, 465, 568, label="Figure 8"),
        beside,
    ]
    out = group_subfigures(blocks)
    assert [b.label for b in out if b.type == "figure"] == [None, None, None, "Figure 8"]


def test_stacked_panels_in_one_column_still_merged_with_text_in_other_column():
    blocks = [
        _fig(0, 3, 100, 250, x0=100),
        _fig(1, 3, 260, 400, x0=100, caption="Figure 2: x", label="Figure 2"),
        Block(
            id="p:b2",
            type="text",
            content="x",
            bboxes=[BBox(page=3, x0=520, y0=100, x1=880, y1=400)],
        ),
    ]
    assert len([b for b in group_subfigures(blocks) if b.type == "figure"]) == 1


def test_legend_text_inside_figure_does_not_block_merge():
    # RetrievalMeetsLC 第 16 页：图例文字以图本身的坐标还回正文流
    legend = Block(
        id="p:b0",
        type="text",
        content="length of top 20 chunks",
        bboxes=[BBox(page=16, x0=192, y0=301, x1=496, y1=491)],
    )
    left = Block(
        id="p:b1", type="figure", content="", bboxes=[BBox(page=16, x0=192, y0=301, x1=496, y1=491)]
    )
    right = Block(
        id="p:b2",
        type="figure",
        content="",
        caption="Figure 2: x",
        label="Figure 2",
        bboxes=[BBox(page=16, x0=498, y0=301, x1=805, y1=506)],
    )
    out = group_subfigures([legend, left, right])
    assert [b.label for b in out if b.type == "figure"] == ["Figure 2"]


def test_normal_text_after_figure_not_taken_as_caption():
    blocks = [
        _fig(0, 9, 95, 272),
        Block(
            id="p:b1",
            type="text",
            content="As shown in Figure 5, ...",
            bboxes=[BBox(page=9, x0=100, y0=300, x1=800, y1=330)],
        ),
    ]
    assert [b.type for b in group_subfigures(blocks)] == ["figure", "text"]


def test_legend_between_panels_does_not_block_merge():
    # DDPM 第 7 页：图例文字被还回正文流，夹在第二、三张子图之间
    def fig(i, x0, label=None):
        return Block(
            id=f"p:b{i}",
            type="figure",
            content="",
            bboxes=[BBox(page=7, x0=x0, y0=238, x1=x0 + 210, y1=339)],
            label=label,
            caption=f"{label}: x" if label else None,
        )

    legend = Block(
        id="p:b2",
        type="text",
        content="Rate (bits/dim)",
        bboxes=[BBox(page=7, x0=611, y0=239, x1=818, y1=340)],
    )
    out = group_subfigures([fig(0, 174), fig(1, 393), legend, fig(3, 611, label="Figure 5")])
    assert [(b.type, b.label, len(b.bboxes)) for b in out] == [
        ("figure", "Figure 5", 3),
        ("text", None, 1),
    ]
