"""解析后的文本清洗（解析基准线的一部分）。

只做「不改变含义」的规范化，全部是纯函数，在 MinerU 结果映射成 PaperIR 时调用
（core/adapters/mineru_cloud.py）。要调整某条清洗规则，只改这个文件，再用
`python -m eval.corpus_tools.corpus_cli rebuild` 从存档重建即可，不需要重新调用 MinerU。

规则来源：在 20 篇评测语料上统计出的问题（见 docs/rag_mvp_plan.md 与提交记录）。
"""

from __future__ import annotations

import html
import re

# ---- 不可见字符与连字 ----
# 控制字符、软连字符、零宽字符、BOM；不包含换行和制表符
_INVISIBLE = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u00ad\u200b-\u200f\u2060\ufeff]")
_LIGATURES = str.maketrans(
    {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st"}
)
_SPACES = re.compile(r"[ \t\u00a0\u2009\u202f]+")

# ---- HTML 标签 ----
# <sup>3</sup>、<sup>†</sup> 这类脚注角标：内容很短（数字、符号、单个字母）
_SUP_MARKER = re.compile(r"<sup>\s*([0-9]{1,3}|[*†‡§¶#a-zA-ZÌ∗,\s]{1,4})\s*</sup>", re.I)
_SUP_OTHER = re.compile(r"<sup>(.*?)</sup>", re.I | re.S)
_SUB = re.compile(r"<sub>(.*?)</sub>", re.I | re.S)
_ANY_TAG = re.compile(r"</?[a-zA-Z][^>]*>")

# ---- LaTeX ----
_INLINE_MATH = re.compile(r"\$\$?(.+?)\$\$?", re.S)
_TEXT_WRAP = re.compile(r"\\(?:text|textrm|textit|textbf|mathrm|operatorname)\s*\{([^{}]*)\}")
_HAS_COMMAND = re.compile(r"\\[a-zA-Z]+")

# ---- 换行断词 ----
_HYPHEN_WORD = re.compile(r"\b([A-Za-z]{2,})-([A-Za-z]{2,})\b")

# ---- 无用脚注 ----
_TRIVIAL_FOOTNOTE = re.compile(
    r"equal contribution|contributed equally|correspond(?:ing|ence)|work (?:was )?done|"
    r"conference on|workshop|proceedings|preprint|under review|copyright|licen[cs]e[d ]|"
    r"@|^\s*https?://\S+\s*$",
    re.I,
)
MIN_FOOTNOTE_WORDS = 6
_URL = re.compile(r"(?:https?://|www\.)\S+", re.I)


def clean_text(s: str) -> str:
    """正文、题注、章节标题通用。

    去不可见字符、连字、HTML 标签（脚注角标直接删除），压缩行内公式和空白。
    """
    if not s:
        return s
    s = html.unescape(s)
    s = _INVISIBLE.sub("", s).translate(_LIGATURES)
    s = _SUP_MARKER.sub("", s)
    s = _SUP_OTHER.sub(lambda m: f"^{{{m.group(1).strip()}}}", s)
    s = _SUB.sub(lambda m: f"_{{{m.group(1).strip()}}}", s)
    s = _ANY_TAG.sub("", s)
    s = _INLINE_MATH.sub(lambda m: "$" + compact_latex(m.group(1)) + "$", s)
    s = _SPACES.sub(" ", s)
    return s.strip()


def compact_latex(tex: str) -> str:
    """压缩 MinerU 输出的松散 LaTeX，不改变公式含义。

    `q _ { m }` → `q_{m}`，`\\mathbf { x }` → `\\mathbf{x}`。
    """
    t = _INVISIBLE.sub("", tex).strip()
    t = re.sub(r"\s*([_^])\s*", r"\1", t)  # 上下标符号两侧的空格
    t = re.sub(r"\{\s+", "{", t)
    t = re.sub(r"\s+\}", "}", t)
    t = re.sub(r"(\\[a-zA-Z]+)\s+\{", r"\1{", t)  # 命令与参数之间的空格
    t = re.sub(r"\s{2,}", " ", t)
    return t


def clean_table_html(body: str) -> str:
    """表格 HTML：单元格里的公式压缩；只有数字、比较符、\\text{} 的简单公式去掉 $，方便数值检索。"""
    if not body:
        return body

    def cell_math(m: re.Match[str]) -> str:
        inner = _TEXT_WRAP.sub(r"\1", compact_latex(m.group(1)))
        if not _HAS_COMMAND.search(inner):
            return inner.replace("{", "").replace("}", "")
        return "$" + inner + "$"

    body = _INVISIBLE.sub("", body)
    return _INLINE_MATH.sub(cell_math, body)


def clean_title(title: str, body_text: str) -> str:
    """标题与章节标题：在 clean_text 基础上还原换行断词（LAN-GUAGE → LANGUAGE）。

    只有当「去掉连字符后的词」在正文里出现过、而「带连字符的写法」从没出现过时才合并，
    这样 FINE-TUNING、LONG-CONTEXT 这类真正的连字符会被保留。
    """
    t = clean_text(title)
    body_lower = body_text.lower()

    def fix(m: re.Match[str]) -> str:
        a, b = m.group(1), m.group(2)
        hyphenated = f"{a}-{b}".lower()
        joined = f"{a}{b}".lower()
        if hyphenated not in body_lower and re.search(rf"\b{re.escape(joined)}", body_lower):
            return a + b
        return m.group(0)

    return _HYPHEN_WORD.sub(fix, t)


def is_useful_footnote(text: str) -> bool:
    """页脚注是否值得保留为正文：去掉会议信息、单位、贡献声明、纯链接和过短的角标说明。

    词数在去掉链接之后再数，否则 "Code: https://github.com/a/b" 会因为链接被拆成多个词而被保留。
    """
    t = clean_text(text)
    words = re.findall(r"[A-Za-z一-鿿]+", _URL.sub(" ", t))
    if len(words) < MIN_FOOTNOTE_WORDS:
        return False
    return not _TRIVIAL_FOOTNOTE.search(t)
