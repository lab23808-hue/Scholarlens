"""结构化切分器（v2）：段落单元、子块、父块、元素表。按 YaRN 2.1 节的真实结构构造样例。"""

from core.domain import Granularity
from core.index.elements import find_mentions, table_markdown
from core.index.structured_chunker import CHUNK_MAX, StructuredChunker
from core.ingest.schema import BBox, Block, PaperIR

SEC = ["2 Background", "2.1 Rotary Position Embeddings"]


def _b(i, kind, content, section=SEC, **kw):
    return Block(
        id=f"p:b{i}",
        type=kind,
        content=content,
        section_path=section,
        bboxes=[BBox(page=1, x0=0, y0=i * 10, x1=100, y1=i * 10 + 9)],
        **kw,
    )


def _words(n, seed="token"):
    """n 个词，每 15 个词一句（真实论文的句长量级）。"""
    words = [f"{seed}{k}" for k in range(n)]
    return " ".join(" ".join(words[i : i + 15]).capitalize() + "." for i in range(0, n, 15))


def _paper(blocks):
    return PaperIR(paper_id="p", title="YaRN", abstract="Abstract.", blocks=blocks)


def test_equation_glued_to_intro_and_where_clause():
    blocks = [
        _b(0, "text", "The basis of our work is RoPE. " + _words(300)),
        _b(1, "text", "Next, the attention weights are calculated as"),
        _b(2, "equation", r"\operatorname{softmax}(q^T k)\tag{2}", label="Eq. 2", label_no=2),
        _b(3, "text", "where q and k are column vectors. " + _words(40)),
        _b(4, "text", "To convert embeddings into queries, we are given operators"),
        _b(5, "equation", r"W_q, W_k"),
        _b(6, "text", "In later discussions we modify Eq. 2 as follows. " + _words(200)),
    ]
    cs = StructuredChunker().split(_paper(blocks))
    l2 = [c for c in cs.chunks if c.level == Granularity.CHUNK]
    groups = [[b.split(":b")[1] for b in c.provenance.block_ids] for c in l2]
    # 引出句 b1 — 公式 b2 — where 说明 b3 在同一块；b4 和它的公式 b5 在同一块
    assert any({"1", "2", "3"} <= set(g) for g in groups)
    assert any({"4", "5"} <= set(g) for g in groups)
    assert all(c.tokens <= CHUNK_MAX + 100 for c in l2)
    text = next(c.text for c in l2 if "p:b2" in c.provenance.block_ids)
    assert "$$\\operatorname{softmax}(q^T k)\\tag{2}$$" in text


def test_list_items_follow_their_intro():
    blocks = [
        _b(0, "text", _words(200)),
        _b(1, "text", "We present the following methods:"),
        _b(2, "text", "• the Dynamic NTK interpolation method."),
        _b(3, "text", "• the NTK-by-parts interpolation method."),
        _b(4, "text", "Both methods are widely used. " + _words(250)),
    ]
    l2 = [
        c for c in StructuredChunker().split(_paper(blocks)).chunks if c.level == Granularity.CHUNK
    ]
    owner = [c for c in l2 if "p:b2" in c.provenance.block_ids]
    assert len(owner) == 1 and {"p:b1", "p:b3"} <= set(owner[0].provenance.block_ids)


def test_figure_and_table_left_as_placeholders_and_recorded():
    table = "<table><tr><td>Method</td><td>PPL</td></tr><tr><td>YaRN</td><td>2.37</td></tr></table>"
    blocks = [
        _b(0, "text", "The relationship can be summarized into the following diagram:"),
        _b(1, "figure", "", caption="Figure 1: Outline of methods.", label="Figure 1", label_no=1),
        _b(2, "text", "As shown in Table 2, YaRN reaches 2.37 perplexity. " + _words(60)),
        _b(3, "table", table, caption="Table 2: Perplexity on PG19.", label="Table 2", label_no=2),
    ]
    cs = StructuredChunker().split(_paper(blocks))
    c = next(c for c in cs.chunks if c.level == Granularity.CHUNK)
    assert "〔Figure 1: Outline of methods.〕" in c.text and "<table>" not in c.text
    assert set(c.elements) == {"p:b1", "p:b3"}
    assert "p:b3" not in c.provenance.block_ids  # 占位不算作证据来源
    assert c.mentions == ["Table 2"]
    rec = {e.label: e for e in cs.elements}
    assert rec["Table 2"].markdown.startswith("| Method | PPL |") and rec["Table 2"].html == table
    assert rec["Table 2"].mention_chunk_ids == [c.id] and rec["Table 2"].parent_id == c.parent_id
    fig = next(x for x in cs.chunks if x.label == "Figure 1")
    assert "following diagram:" in fig.text  # 图的引出句
    tab = next(x for x in cs.chunks if x.label == "Table 2")
    assert "| YaRN | 2.37 |" in tab.text and "As shown in Table 2" in tab.text  # 表格 + 提及句


def test_numbered_equation_element_and_unnumbered_skipped():
    blocks = [
        _b(0, "text", "In complex coordinates, we define"),
        _b(1, "equation", r"f(x,m)=e^{im\theta}Wx\tag{5}", label="Eq. 5", label_no=5),
        _b(2, "text", "for any linear operator W. Then RoPE follows."),
        _b(3, "equation", r"x \cong y"),
    ]
    cs = StructuredChunker().split(_paper(blocks))
    eq = [c for c in cs.chunks if c.level == Granularity.ELEMENT]
    assert [c.label for c in eq] == ["Eq. 5"]
    assert eq[0].text.splitlines()[1] == "In complex coordinates, we define"
    assert "for any linear operator W." in eq[0].text and "Then RoPE" not in eq[0].text


def test_text_preserved_and_prefix_set():
    blocks = [_b(0, "text", "YaRN uses ∼0.1% of the data (Section 3.2). " + _words(500))]
    cs = StructuredChunker().split(_paper(blocks))
    l2 = [c for c in cs.chunks if c.level == Granularity.CHUNK]
    assert len(l2) >= 2  # 超长单元按句切开
    assert "∼0.1%" in l2[0].text and "Section 3.2" in l2[0].text
    assert all(
        c.context_prefix == "[YaRN > 2 Background > 2.1 Rotary Position Embeddings]" for c in l2
    )
    parent = cs.parents[0]
    assert "∼0.1%" in parent.text
    assert [k for p in cs.parents for k in p.child_ids] == [c.id for c in l2]


def test_short_section_tail_merged_and_sections_not_crossed():
    other = ["3 Method"]
    blocks = [
        _b(0, "text", "First idea. " + _words(250)),
        _b(1, "text", "Second idea. " + _words(160)),
        _b(2, "text", "Short closing remark."),
        _b(3, "text", "New section starts here.", section=other),
    ]
    l2 = [
        c for c in StructuredChunker().split(_paper(blocks)).chunks if c.level == Granularity.CHUNK
    ]
    assert "p:b2" in l2[-2].provenance.block_ids  # 尾巴并入前一块
    assert l2[-1].provenance.block_ids == ["p:b3"] and l2[-1].section_path == other


def test_parents_capped_and_children_linked():
    blocks = [_b(i, "text", f"Topic {i}. " + _words(330)) for i in range(8)]
    cs = StructuredChunker().split(_paper(blocks))
    assert len(cs.parents) >= 2 and all(p.tokens <= 1300 for p in cs.parents)
    kids = {c.id: c.parent_id for c in cs.chunks if c.level == Granularity.CHUNK}
    assert all(kids[k] == p.id for p in cs.parents for k in p.child_ids)


def test_helpers():
    assert find_mentions("see Table 2, Fig. 3 and Eq. (4); Table 2 again") == [
        "Table 2",
        "Figure 3",
        "Eq. 4",
    ]
    md = table_markdown(
        '<table><tr><td colspan="2">A</td></tr><tr><td>1</td><td>2</td></tr></table>'
    )
    assert md.splitlines() == ["| A |  |", "|---|---|", "| 1 | 2 |"]


def test_table_markdown_rowspan_repeats_down():
    html = (
        '<table><tr><td rowspan="2">Size</td><td colspan="2">Length</td></tr>'
        "<tr><td>8k</td><td>16k</td></tr>"
        '<tr><td rowspan="2">7B</td><td>3.51</td><td>2.99</td></tr>'
        "<tr><td>3.56</td><td>3.04</td></tr></table>"
    )
    assert table_markdown(html).splitlines() == [
        "| Size | Length |  |",
        "|---|---|---|",
        "| Size | 8k | 16k |",
        "| 7B | 3.51 | 2.99 |",
        "| 7B | 3.56 | 3.04 |",
    ]
