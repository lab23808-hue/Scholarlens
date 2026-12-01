"""分句：切分与引用校验共用。

返回原文的位置区间，调用方按区间切片，文字和原文逐字一致（不再「切开后用空格拼回」，
那样会把 3.2 变成 3. 2）。

规则：
- 中文「。！？」直接切；
- 英文「. ! ?」同时满足才切：后面是空白，空白后是大写字母、中文、引号、括号、[ 或文本结尾；
  句点前的词不是缩写（e.g. / et al. / Fig. ...）；单个大写字母（"operator W."）照常切，
  论文正文里数学变量远比人名缩写常见；
- 行内公式 $...$ 里面不切；数字之间的点后面没有空白，天然不切。
"""

from __future__ import annotations

import re

_ABBREV = {
    "e.g", "i.e", "al", "fig", "figs", "eq", "eqs", "tab", "sec", "secs", "vs", "cf",
    "no", "nos", "approx", "etc", "ref", "refs", "resp", "dr", "mr", "ms", "st", "vol",
    "pp", "ch", "app", "ca", "viz", "max", "min",
}  # fmt: skip
_CJK_END = re.compile(r"[。！？]+")
_EN_END = re.compile(r"[.!?]+(?=\s)")
_NEXT_OK = re.compile(r"\s+(?=[A-Z0-9一-鿿\"'“‘(\[]|$)")
_WORD_BEFORE = re.compile(r"(\S+)$")
_MATH = re.compile(r"\$[^$]+\$")


def _in_math(pos: int, math: list[tuple[int, int]]) -> bool:
    return any(a < pos < b for a, b in math)


def _is_abbrev(text: str, end: int) -> bool:
    m = _WORD_BEFORE.search(text, 0, end)
    if not m:
        return False
    word = m.group(1).lstrip("([\"'“").rstrip(".").lower()
    return word in _ABBREV


def split_spans(text: str) -> list[tuple[int, int]]:
    """句子的 (起, 止) 区间，去掉句首句尾空白；区间按顺序覆盖全部非空白文字。"""
    math = [m.span() for m in _MATH.finditer(text)]
    cuts: set[int] = set()
    for m in _CJK_END.finditer(text):
        if not _in_math(m.start(), math):
            cuts.add(m.end())
    for m in _EN_END.finditer(text):
        end = m.end()
        if _in_math(m.start(), math) or not _NEXT_OK.match(text, end):
            continue
        if m.group(0) == "." and _is_abbrev(text, m.start()):
            continue
        cuts.add(end)
    spans: list[tuple[int, int]] = []
    start = 0
    for cut in [*sorted(cuts), len(text)]:
        a, b = start, cut
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        if a < b:
            spans.append((a, b))
        start = cut
    return spans


def split_sentences(text: str) -> list[str]:
    return [text[a:b] for a, b in split_spans(text)]
