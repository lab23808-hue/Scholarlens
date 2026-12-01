"""参考文献结构化、库内互联、正文引用标记识别（计划 A4.2）。

1. structure_references：小模型把参考文献原文批量解析成作者、标题、年份（每次约 30 条），
   年份、arXiv id、DOI 由规则补齐或校正；
2. link_library：按规范化标题匹配库内论文（相似度 ≥ 0.9，或库内标题完整出现在原文里），
   填 linked_paper_id，库内论文之间不需要外部 API 就能连上引用边；
3. find_citations：正文里的引用标记 → ref_id。支持数字式 [12]、[3, 5–7] 和作者年份式
   (Su et al., 2021)、Vaswani et al. (2017)、(bloc97, 2023b)。同姓同年区分不了时全部关联。
只依赖 domain、schema 和 LLM 端口。
"""

from __future__ import annotations

import asyncio
import hashlib
import re
from difflib import SequenceMatcher
from typing import Any

from pydantic import BaseModel, Field

from core.domain import ReferenceRecord
from core.ingest.schema import PaperIR
from core.ports import LLMClient

BATCH = 30
LINK_THRESHOLD = 0.9
_YEAR = re.compile(r"\b((?:19|20)\d{2})([a-z]?)\b")
_ARXIV = re.compile(r"(?:arxiv[:\s/]*|abs/)(\d{4}\.\d{4,5})(?:v\d+)?", re.I)
_DOI = re.compile(r"\b(10\.\d{4,9}/[^\s,;]+[^\s,;.])", re.I)
_URL = re.compile(r"https?://\S+")
_NUMERIC = re.compile(r"\[(\d{1,3}(?:\s*[-–,]\s*\d{1,3})*)\]")
_WORD = re.compile(r"[A-Za-zÀ-ÿ][\w\-'’]*")

_PROMPT = """把下面每条参考文献解析成结构化字段。只根据原文，不要补充外部知识。
- authors：作者全名列表，保持原文顺序（最多前 10 位）；机构作者（如 OpenAI）按一个作者处理；
- first_author：第一作者的姓（family name），如 "Jianlin Su" → "Su"，"Su, J." → "Su"，机构作者原样；
- title：论文或作品标题（不含作者、会议、年份）；
- year：发表年份（取原文里最后出现的年份），没有就填 null。
每条都要输出，idx 与输入一致。

{refs}"""


class _Ref(BaseModel):
    idx: int
    authors: list[str] = Field(default_factory=list)
    first_author: str = ""
    title: str = ""
    year: int | None = None


class _Refs(BaseModel):
    refs: list[_Ref] = Field(default_factory=list)


def norm_title(s: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", s.lower()).split())


def rule_fields(raw: str) -> dict[str, Any]:
    """规则能确定的字段：年份（最后一个）、年份后缀、arXiv id、DOI。"""
    arxiv = _ARXIV.search(raw)
    doi = _DOI.search(raw)
    # DOI、arXiv 编号、链接里的数字不是年份
    plain = _URL.sub(" ", _DOI.sub(" ", _ARXIV.sub(" ", raw)))
    years = list(_YEAR.finditer(plain))
    return {
        "year": int(years[-1].group(1)) if years else None,
        "year_suffix": years[-1].group(2) if years else "",
        "arxiv_id": arxiv.group(1) if arxiv else "",
        "doi": doi.group(1).lower() if doi else "",
    }


def _surname(name: str) -> str:
    name = name.strip()
    if "," in name:
        return name.split(",")[0].strip()
    words = _WORD.findall(name)
    return words[-1] if words else name


async def structure_references(
    paper: PaperIR, llm: LLMClient, *, model: str | None = None, concurrency: int = 4
) -> list[ReferenceRecord]:
    refs = paper.references
    sem = asyncio.Semaphore(concurrency)

    async def batch(start: int) -> list[_Ref]:
        part = refs[start : start + BATCH]
        listing = "\n".join(f"[{start + i}] {r.raw[:400]}" for i, r in enumerate(part))
        async with sem:
            for _ in range(2):
                try:
                    out = await llm.structured(_PROMPT.format(refs=listing), _Refs, model=model)
                    return out.refs
                except Exception:  # noqa: BLE001  一批失败不影响其他批，失败的只保留规则字段
                    continue
        return []

    parsed: dict[int, _Ref] = {}
    for got in await asyncio.gather(*(batch(i) for i in range(0, len(refs), BATCH))):
        parsed.update({r.idx: r for r in got})

    out: list[ReferenceRecord] = []
    for i, ref in enumerate(refs):
        rule = rule_fields(ref.raw)
        llm_ref = parsed.get(i)
        authors = llm_ref.authors if llm_ref else []
        first = llm_ref.first_author if llm_ref else ""
        if not first and authors:
            first = _surname(authors[0])
        title = llm_ref.title.strip() if llm_ref else ""
        out.append(
            ReferenceRecord(
                ref_id=f"{paper.paper_id}:r{i}",
                paper_id=paper.paper_id,
                idx=i,
                raw=ref.raw,
                authors=authors,
                first_author=first,
                year=rule["year"] or (llm_ref.year if llm_ref else None),
                year_suffix=rule["year_suffix"],
                title=title,
                title_norm=norm_title(title),
                arxiv_id=rule["arxiv_id"],
                doi=rule["doi"],
            )
        )
    return out


def link_library(refs: list[ReferenceRecord], library: dict[str, str]) -> list[ReferenceRecord]:
    """library: paper_id → 标题。命中库内论文的填 linked_paper_id（就地修改并返回）。"""
    lib = {pid: norm_title(t) for pid, t in library.items() if t}
    for r in refs:
        raw_norm = norm_title(r.raw)
        best, best_score = None, 0.0
        for pid, t in lib.items():
            if pid == r.paper_id or len(t) < 10:
                continue
            score = SequenceMatcher(None, r.title_norm, t).ratio() if r.title_norm else 0.0
            if t in raw_norm and len(t) > 15:
                score = max(score, 1.0)
            if score > best_score:
                best, best_score = pid, score
        r.linked_paper_id = best if best_score >= LINK_THRESHOLD else None
    return refs


def work_id(r: ReferenceRecord) -> str:
    """引用图里的节点 id：库内论文用 paper_id，库外按 arXiv / DOI / 标题去重。"""
    if r.linked_paper_id:
        return r.linked_paper_id
    if r.arxiv_id:
        return f"arxiv:{r.arxiv_id}"
    if r.doi:
        return f"doi:{r.doi}"
    if r.title_norm:
        return "title:" + hashlib.sha1(r.title_norm.encode()).hexdigest()[:16]
    return r.ref_id


def _expand_numeric(group: str) -> list[int]:
    out: list[int] = []
    for part in re.split(r"\s*,\s*", group):
        if re.search(r"[-–]", part):
            a, b = (int(x) for x in re.split(r"\s*[-–]\s*", part)[:2])
            if 0 < b - a < 50:
                out += list(range(a, b + 1))
        elif part.strip().isdigit():
            out.append(int(part))
    return out


class CitationIndex:
    """一篇论文的参考文献索引，用来把正文里的引用标记对应到 ref_id。"""

    def __init__(self, refs: list[ReferenceRecord], style: str = "both") -> None:
        """style：numeric（只认 [n]）/ author_year（只认 姓+年份）/ both。用 detect_style 判断。"""
        self.refs = refs
        self.style = style
        self.by_idx = {r.idx: r for r in refs}
        self.by_year: dict[int, dict[str, list[ReferenceRecord]]] = {}
        for r in refs:
            if r.first_author and r.year:
                self.by_year.setdefault(r.year, {}).setdefault(r.first_author.lower(), []).append(r)

    def find(self, text: str) -> list[str]:
        """正文里引用到的 ref_id，按出现顺序去重。"""
        out: list[str] = []
        if self.style != "author_year":
            self._numeric(text, out)
        if self.style != "numeric":
            self._author_year(text, out)
        return out

    def _numeric(self, text: str, out: list[str]) -> None:
        for m in _NUMERIC.finditer(text):
            for n in _expand_numeric(m.group(1)):
                r = self.by_idx.get(n - 1)
                if r is not None and r.ref_id not in out:
                    out.append(r.ref_id)

    def _author_year(self, text: str, out: list[str]) -> None:
        last_end = 0
        for m in _YEAR.finditer(text):
            year, suffix = int(m.group(1)), m.group(2)
            window = text[max(last_end, m.start() - 80) : m.start()].lower()
            last_end = m.end()
            # 姓（或机构名，如 together.ai / hugging face）在年份前面出现，取离年份最近的那个
            best, pos = None, -1
            for name, cands in self.by_year.get(year, {}).items():
                for hit in re.finditer(rf"(?<![\w]){re.escape(name)}(?![\w])", window):
                    if hit.start() > pos:
                        best, pos = cands, hit.start()
            if best is None:
                continue
            if suffix:
                best = [r for r in best if r.year_suffix == suffix] or best
            for r in best:
                if r.ref_id not in out:
                    out.append(r.ref_id)


def detect_style(paper: PaperIR, refs: list[ReferenceRecord]) -> str:
    """这篇论文用哪种引用格式：两种各数一遍命中次数，多的那种。"""
    body = [b.content for b in paper.blocks if b.type == "text"]
    num, ay = CitationIndex(refs, "numeric"), CitationIndex(refs, "author_year")
    n_num = sum(len(num.find(t)) for t in body)
    n_ay = sum(len(ay.find(t)) for t in body)
    return "numeric" if n_num > n_ay else "author_year"


def count_contexts(paper: PaperIR, refs: list[ReferenceRecord]) -> dict[str, int]:
    """每条参考文献在正文里被引用的段落数（按解析块计，和切分方式无关）。"""
    index = CitationIndex(refs, detect_style(paper, refs))
    counts: dict[str, int] = {}
    for b in paper.blocks:
        if b.type != "text":
            continue
        for rid in index.find(b.content):
            counts[rid] = counts.get(rid, 0) + 1
    return counts
