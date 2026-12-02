"""查询信号抽取与意图规则（第 6 天 6.1，方案 B1 / A4.4）。

意图仍是四选一（factoid / numeric / survey / paper_specific），只决定检索哪些层级；
「信号」与意图独立、可以同时有多个，检索走哪几路由信号决定：

- labels：问题里点名的编号（表 3、Figure 2、公式 (4)、第 3 节、附录 A）
- numeric：数值需求（困惑度、多少、accuracy、12%……）
- figure：图表需求（示意图、曲线、plot……）
- citation：引用关系（引用了、相关工作、cite……）
- papers：提到的库内论文（按别名、标题匹配）
- lang：zh / en

纯函数，不依赖 ports，便于单测和做路由报告。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

from core.domain import QueryIntent

LabelKind = Literal["table", "figure", "equation", "section", "appendix"]


@dataclass(frozen=True)
class ElementRef:
    kind: LabelKind
    no: str  # 表/图/公式为数字；章节可为 3.2；附录为字母

    @property
    def label(self) -> str:
        names = {"table": "Table", "figure": "Figure", "equation": "Eq.", "section": "Section"}
        return f"{names.get(self.kind, 'Appendix')} {self.no}"


@dataclass
class Signals:
    labels: list[ElementRef] = field(default_factory=list)
    numeric: bool = False
    figure: bool = False
    citation: bool = False
    papers: list[str] = field(default_factory=list)  # paper_id，按出现顺序
    lang: Literal["zh", "en"] = "en"
    matched: list[tuple[str, str]] = field(default_factory=list)  # (规则名, 命中片段)


@dataclass
class RouteResult:
    intent: QueryIntent
    signals: Signals


_LABEL_RULES: list[tuple[LabelKind, re.Pattern[str]]] = [
    ("table", re.compile(r"(?<![代发列外])表\s*(\d+)|\btab(?:le|\.)\s*(\d+)", re.I)),
    ("figure", re.compile(r"(?<![意试地构])图\s*(\d+)|\bfig(?:ure|\.)?\s*(\d+)", re.I)),
    (
        "equation",
        re.compile(r"(?:公式|方程)\s*[（(]?\s*(\d+)|\beq(?:uation|\.)?\s*[（(]?\s*(\d+)", re.I),
    ),
    ("section", re.compile(r"第\s*(\d+)\s*[节章]|\bsection\s*(\d+(?:\.\d+)*)|§\s*(\d+)", re.I)),
    ("appendix", re.compile(r"附录\s*([A-Z])\b|\bappendix\s*([A-Z])\b", re.I)),
]

_NUMERIC = re.compile(
    r"困惑度|准确率|精度|召回率|得分|分数|指标|多少|提升了|下降了|倍|百分之|最高|最低|"
    r"\bperplexity\b|\bppl\b|\baccuracy\b|\bf1\b|\bem\b|\bbleu\b|\brouge\b|\bscores?\b|"
    r"how much|how many|\d+(?:\.\d+)?\s*%|\bbest (?:score|result|performance)s?\b|"
    r"\bwhat (?:is|are|was|were) the (?:[\w-]+ ){0,3}?(?:value|number|time|speed|score|average|"
    r"total|rate|ratio|percentage)s?\b|\bwhat (?:score|value|average)\b|per second|"
    r"gpu[- ]hours?|\bthroughput\b|\blatency\b",
    re.I,
)
_FIGURE = re.compile(
    r"示意图|架构图|曲线|趋势图|可视化|画了|\bfigures?\b|\bplots?\b|diagram|illustrat", re.I
)
_CITATION = re.compile(
    r"引用了|被引|引用自|引用关系|参考文献|相关工作|后续工作|对比基线|"
    r"\bcit(?:e|es|ed|ing|ation)\b|related work|follow-up|builds on|\bbaselines?\b",
    re.I,
)
_SURVEY = re.compile(
    r"综述|梳理|演进|发展脉络|脉络|技术路线|有哪些(?:不同的)?(?:方法|路线|方案|工作|技术)|趋势|"
    r"\bsurvey\b|\boverview\b|\bevolv(?:e|ed|ution)\b|\breview\b|\blandscape\b",
    re.I,
)
_DEICTIC = re.compile(r"这篇|该论文|本文|上面那篇|\bthis paper\b", re.I)
_CJK = re.compile(r"[一-鿿]")
_LATIN = re.compile(r"[A-Za-z]")


def detect_lang(text: str) -> Literal["zh", "en"]:
    """中文字符占（中文 + 英文字母）的比例超过 30% 判为中文问题。"""
    cjk = len(_CJK.findall(text))
    latin = len(_LATIN.findall(text))
    return "zh" if cjk and cjk / (cjk + latin) > 0.3 else "en"


def _alias_pattern(alias: str) -> re.Pattern[str]:
    # 两侧不能紧挨字母数字（中文旁边可以）；短的全大写缩写（PI、RAG）区分大小写
    flags = 0 if len(alias) <= 4 and alias.isupper() else re.I
    return re.compile(rf"(?<![A-Za-z0-9]){re.escape(alias)}(?![A-Za-z0-9])", flags)


def find_papers(text: str, aliases: dict[str, list[str]]) -> list[tuple[str, str]]:
    """问题里提到的论文：返回 [(paper_id, 命中的别名)]，按在问题里出现的位置排序。"""
    hits: list[tuple[int, str, str]] = []
    for pid, names in aliases.items():
        best: tuple[int, str] | None = None
        for name in names:
            name = name.strip()
            if len(name) < 2:
                continue
            m = _alias_pattern(name).search(text)
            if m and (best is None or m.start() < best[0]):
                best = (m.start(), m.group(0))
        if best:
            hits.append((best[0], pid, best[1]))
    return [(pid, name) for _, pid, name in sorted(hits)]


def extract_signals(text: str, aliases: dict[str, list[str]] | None = None) -> Signals:
    s = Signals(lang=detect_lang(text))
    for kind, pat in _LABEL_RULES:
        for m in pat.finditer(text):
            no = next(g for g in m.groups() if g)
            ref = ElementRef(kind, no.upper() if kind == "appendix" else no)
            if ref not in s.labels:
                s.labels.append(ref)
                s.matched.append((f"label:{kind}", m.group(0)))
    for name, pat in (("numeric", _NUMERIC), ("figure", _FIGURE), ("citation", _CITATION)):
        hit = pat.search(text)
        if hit:
            setattr(s, name, True)
            s.matched.append((name, hit.group(0)))
    if any(r.kind == "figure" for r in s.labels):
        s.figure = True
    for pid, name in find_papers(text, aliases or {}):
        s.papers.append(pid)
        s.matched.append(("paper", name))
    return s


def classify(text: str, s: Signals) -> QueryIntent:
    """具体意图优先：点名编号/本文 → paper_specific；综述词 → survey；数值信号 → numeric。"""
    if s.labels or _DEICTIC.search(text):
        return "paper_specific"
    if _SURVEY.search(text):
        return "survey"
    if s.numeric:
        return "numeric"
    return "factoid"


def route(text: str, aliases: dict[str, list[str]] | None = None) -> RouteResult:
    s = extract_signals(text, aliases)
    intent = classify(text, s)
    m = _SURVEY.search(text)
    if intent == "survey" and m:
        s.matched.append(("survey", m.group(0)))
    return RouteResult(intent=intent, signals=s)
