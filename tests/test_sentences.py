"""共用分句：小数、缩写、行内公式不切，区间切片与原文逐字一致。"""

from core.text.sentences import split_sentences, split_spans


def test_decimals_and_versions_not_split():
    s = "YaRN uses less than ∼0.1% of the data. It reaches v1.5 quality."
    assert split_sentences(s) == [
        "YaRN uses less than ∼0.1% of the data.",
        "It reaches v1.5 quality.",
    ]


def test_abbreviations_not_split():
    assert len(split_sentences("We evaluate e.g. on PG19 and Proof-pile.")) == 1
    assert len(split_sentences("As in Chen et al. (2023), we fine-tune.")) == 1
    assert len(split_sentences("Fig. 3 shows the curve. Eq. 7 defines it.")) == 2
    assert len(split_sentences("See Section 3.2 and Tab. 4 for details.")) == 1


def test_citation_and_exponent_endings():
    s = "This improves recall [12]. The cost is 10^3. Next we ablate."
    assert split_sentences(s) == [
        "This improves recall [12].",
        "The cost is 10^3.",
        "Next we ablate.",
    ]


def test_inline_math_kept_whole():
    s = "Let $x. Y$ be given. Then it holds."
    assert split_sentences(s) == ["Let $x. Y$ be given.", "Then it holds."]


def test_chinese_and_mixed():
    assert split_sentences("位置插值很简单。YaRN 更好！对吗？") == [
        "位置插值很简单。",
        "YaRN 更好！",
        "对吗？",
    ]
    assert split_sentences("我们用 PG19 训练. The model converges.") == [
        "我们用 PG19 训练.",
        "The model converges.",
    ]


def test_lowercase_after_period_not_split():
    assert len(split_sentences("The scale s. is defined below.")) == 1


def test_spans_slice_original_text_exactly():
    s = "  First sentence.  Second one!\nThird?  "
    spans = split_spans(s)
    assert [s[a:b] for a, b in spans] == ["First sentence.", "Second one!", "Third?"]
    covered = "".join(s[a:b] for a, b in spans)
    assert "".join(covered.split()) == "".join(s.split())


def test_single_letter_variable_ends_sentence():
    assert split_sentences("for any linear operator W. The functions are given by") == [
        "for any linear operator W.",
        "The functions are given by",
    ]
