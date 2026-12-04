"""引用校验与反幻觉（PRD 第 11 章）—— 本项目最核心的差异点。

普通 RAG 只「让模型带引用」；这里在生成之后逐句验证每条引用是否成立：
  1. 把答案切成「论断 + 引用」（V1：按行、列表项、表格块、句子切；引用归属；无效编号）
  2. 判官判断所引证据是否支持论断（V3：跨语言、三档标签；V4：并发）
  3. 数值规则校验（V2：规范化后比较，年份、编号不参与）
  4. 不支持的句子按证据改写，并回写到答案（V5，可关）
  5. 没带引用的句子判断是不是事实性陈述，统计缺引用率（V6）
  6. 在证据内定位最相似句子的 provenance，供前端高亮

第 9 天改动的背景：生成模型的回答是 Markdown（标题、列表、表格），原来按句号切，
一整段列表会并成一条论断，`**1.` 这类编号被切成独立句子，论文自己的 `[3]` 被当成证据编号。
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Callable
from typing import Any

from core.domain import Claim, Evidence, VerifiedAnswer
from core.obs import langfuse as obs
from core.ports import LLMClient, NLIModel
from core.text.sentences import split_spans

# 证据编号：[e1]、[e1][e2]、[e1, e2]、[e1，e2]；论文自己的 [3] 不算
_EID = re.compile(r"\[\s*(e\d+(?:\s*[,，、]\s*e\d+)*)\s*\]")
_LEAD_EIDS = re.compile(r"^(?:\s*\[\s*e\d+(?:\s*[,，、]\s*e\d+)*\s*\])+")
_LIST = re.compile(r"^\s*(?:[-*+•]|\d{1,2}[.)、]|[（(]\d{1,2}[)）])\s+")
_HEADING = re.compile(r"^\s*#{1,6}\s")
_TABLE = re.compile(r"^\s*\|")
_BOLD_LINE = re.compile(r"^\s*\*\*[^*]+\*\*\s*$")
_END_PUNCT = "。．.!?！？；;"

SUPPORTED, PARTIAL = 0.75, 0.25  # 判官支持度 → 标签的分界


def _eids(text: str) -> list[str]:
    out: list[str] = []
    for m in _EID.findall(text):
        out.extend(e.strip() for e in re.split(r"[,，、]", m) if e.strip())
    return out


def _clean(text: str) -> str:
    t = _EID.sub("", text).replace("**", "")
    t = re.sub(r"\s+([。．.,，;；:：!?！？)）])", r"\1", t)
    return re.sub(r"[ \t]+", " ", t).strip()


def _is_content(text: str) -> bool:
    """去掉只有标点、编号的碎片。"""
    return bool(re.search(r"[A-Za-z一-鿿]{2,}", text))


def split_claims(answer: str) -> list[Claim]:
    """把答案切成论断列表（V1）。

    - 标题行跳过；连续的表格行合成一条论断；列表项去掉项目符号后再分句；
    - 句首的引用标记（「……。[e1]」被分句切到下一句的情况）归回上一句；
    - 不带引用、以冒号结尾的引导句（「对比如下：」）和整行加粗的小标题不算论断；
    - `start`/`end` 是论断在原答案中的区间（不含句首引用），改写回写用。
    """
    claims: list[Claim] = []
    tables: set[int] = set()
    carry: list[str] = []
    lines: list[tuple[int, str]] = []
    pos = 0
    for line in answer.split("\n"):
        lines.append((pos, line))
        pos += len(line) + 1

    i = 0
    while i < len(lines):
        off, line = lines[i]
        if not line.strip() or _HEADING.match(line):
            i += 1
            continue
        if _TABLE.match(line):  # 表格块
            j = i
            while j + 1 < len(lines) and _TABLE.match(lines[j + 1][1]):
                j += 1
            end = lines[j][0] + len(lines[j][1])
            block = answer[off:end]
            text = _clean(block)
            if _is_content(text):
                tables.add(len(claims))
                claims.append(Claim(text=text, eids=_eids(block), start=off, end=end))
            i = j + 1
            continue
        i += 1
        if _BOLD_LINE.match(line) and not _eids(line):
            continue
        m = _LIST.match(line)
        base = off + (m.end() if m else 0)
        body = answer[base : off + len(line)]
        line_claims: list[Claim] = []
        if not _LIST.match(line):
            carry = []
        for a, b in _merge_initials(body, split_spans(body)):
            seg = body[a:b]
            lead = _LEAD_EIDS.match(seg)
            if lead:
                if line_claims:  # 句首引用归回上一句
                    line_claims[-1].eids.extend(_eids(lead.group(0)))
                elif claims and not _eids(answer[claims[-1].start : claims[-1].end]):
                    claims[-1].eids.extend(_eids(lead.group(0)))
                seg_start = a + lead.end()
                while seg_start < b and body[seg_start].isspace():
                    seg_start += 1
                a, seg = seg_start, body[seg_start:b]
            if not seg:
                continue
            ids = _eids(seg)
            text = _clean(seg)
            if not _is_content(text):
                continue
            if text.rstrip().endswith((":", "：")):
                carry = ids  # 引导句（「…如下：」）不算论断，它的引用交给后面没标引用的句子
                continue
            if not ids and carry:  # 引导句后面的列表项都沿用（换到非列表行时清空）
                ids = list(carry)
            line_claims.append(Claim(text=text, eids=ids, start=base + a, end=base + b))
        # 一个列表项里只在最后标一次引用（「…。…[e6]」）：前面没标的句子沿用后面最近的引用
        nxt: list[str] = []
        for c in reversed(line_claims):
            if c.eids:
                nxt = c.eids
            elif nxt:
                c.eids = list(nxt)
        claims.extend(line_claims)
    _inherit_table_eids(answer, claims, tables)
    for c in claims:
        c.eids = list(dict.fromkeys(c.eids))
    return claims


_INITIAL = re.compile(r"(?:^|[\s,(（])[A-Z]\.$")


def _merge_initials(text: str, spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """作者名缩写（「S. Wong, L. Chen」）处不断句：以单个大写字母加点结尾的句子并入下一句。"""
    out: list[tuple[int, int]] = []
    for a, b in spans:
        if out and _INITIAL.search(text[out[-1][0] : out[-1][1]]):
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def _inherit_table_eids(answer: str, claims: list[Claim], tables: set[int]) -> None:
    """回答里的表格通常把引用标在表前或表后一句：没标引用的表格沿用紧挨着的那句的引用。"""
    for k in sorted(tables):
        c = claims[k]
        if c.eids:
            continue
        after = claims[k + 1] if k + 1 < len(claims) else None
        before = claims[k - 1] if k > 0 else None
        if after and after.eids and answer[c.end : after.start].count("\n") <= 2:
            c.eids = list(after.eids)
        elif before and before.eids and answer[before.end : c.start].count("\n") <= 2:
            c.eids = list(before.eids)


# ---- V2 数值 ----

_NUM = re.compile(r"(?<![A-Za-z0-9_.])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?([kKmMbB](?![A-Za-z]))?")
_NUM_ANY = re.compile(r"(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?([kKmMbB](?![A-Za-z]))?")
_SKIP_BEFORE = re.compile(
    r"(?:Table|Tab\.|Figure|Fig\.|Eq\.|Equation|Section|Sec\.|Appendix|Algorithm|"
    r"ref|reference|表|图|公式|章节|附录|第)\s*$",
    re.I,
)
_BRACKET_REF = re.compile(r"\[\d+(?:\s*[,–\-]\s*\d+)*\]")
_NUM_WORDS = "zero one two three four five six seven eight nine ten eleven twelve".split()


def _norm_num(intpart: str, frac: str | None, suffix: str | None) -> str:
    """3.20 → 3.2、1,000 → 1000、007 → 7、128K → 128k。"""
    n = intpart.replace(",", "").lstrip("0") or "0"
    if frac:
        f = frac[1:].rstrip("0")
        if f:
            n = f"{n}.{f}"
    return n + (suffix.lower() if suffix else "")


def _numbers(text: str, *, skip: bool) -> set[str]:
    t = text.replace("{", "").replace("}", "")
    if skip:
        t = _BRACKET_REF.sub(" ", t)
    out: set[str] = set()
    # 证据一侧从宽：Llama2 里的 2 也算（论断写成 Llama 2 时能对上）
    for m in (_NUM if skip else _NUM_ANY).finditer(t):
        intpart, frac, suffix = m.group(1), m.group(2), m.group(3)
        if skip:
            if _SKIP_BEFORE.search(t[max(0, m.start() - 14) : m.start()]):
                continue
            if not frac and not suffix and re.fullmatch(r"(19|20)\d\d", intpart):
                continue  # 年份
        out.add(_norm_num(intpart, frac, suffix))
    return out


def numbers_grounded(claim_text: str, evidence_text: str) -> bool:
    """论断里的每个数字都必须在证据里出现（V2：规范化后比较；年份、表图编号不参与）。"""
    nums = _numbers(claim_text, skip=True)
    if not nums:
        return True
    ev = _numbers(evidence_text, skip=False)
    ev |= {n.rstrip("kmb") for n in ev}  # 128K 与证据里的 128k / 128 都算对上
    # 证据用英文单词写的小数字（"one or two initial tokens"）
    words = set(re.findall(r"[a-z]+", evidence_text.lower()))
    ev |= {str(i) for i, w in enumerate(_NUM_WORDS) if w in words}
    return all(n in ev or n.rstrip("kmb") in ev for n in nums)


# ---- V6 缺引用 ----

_NOT_AVAILABLE = re.compile(
    r"没有(给出|报告|提供|提及|涉及|说明|包含|描述)|未(给出|报告|提供|提及|涉及|说明|包含)|"
    r"无法(确定|判断|回答)|找不到|不在(证据|给出)|证据(中|里)?(没有|未|不)|文献(中|里)?(没有|未)|"
    r"not (reported|provided|given|mentioned|included|available|covered|stated|specified)|"
    r"(does|do) not (report|provide|give|mention|include|cover|state|specify|describe|show)|"
    r"no information|cannot (be )?(determine|answer)|not in the (provided )?evidence",
    re.I,
)


def _maybe_fact(text: str) -> bool:
    return not _NOT_AVAILABLE.search(text)


_UNCITED_PROMPT = """下面是一段学术问答回答里没有标注引用的句子。逐条判断它是不是「事实性陈述」：
陈述了论文里的具体内容（数据、实验结果、方法细节、某篇论文的观点或结论）就是事实性陈述，
即使它是对前文的总结也算；过渡句、对回答结构的说明、对用户的建议不算。

{items}

只输出 JSON：{{"facts": [是事实性陈述的序号]}}"""


async def classify_uncited(texts: list[str], llm: LLMClient | None) -> list[bool]:
    """V6：先用规则排除「文献中没有」这类说明句，其余交小模型一次判定。

    没有 LLM 时含数字即算事实。"""
    flags = [_maybe_fact(t) for t in texts]
    cand = [i for i, f in enumerate(flags) if f]
    if not cand:
        return flags
    if llm is None:
        return [f and bool(re.search(r"\d", t)) for f, t in zip(flags, texts, strict=True)]
    items = "\n".join(f"{k + 1}. {texts[i]}" for k, i in enumerate(cand))
    raw = await llm.complete(_UNCITED_PROMPT.format(items=items), temperature=0)
    facts: set[int] = set()
    m = re.search(r"\{.*\}", raw or "", re.S)
    if m:
        try:
            facts = {int(x) for x in json.loads(m.group(0)).get("facts") or []}
        except (ValueError, TypeError, AttributeError):
            facts = set()
    out = [False] * len(texts)
    for k, i in enumerate(cand):
        out[i] = (k + 1) in facts
    return out


# ---- 校验 ----

_WORD = re.compile(r"[a-z0-9]+|[一-鿿]")


def _overlap(premise: str, hypothesis: str) -> float:
    p, h = set(_WORD.findall(premise.lower())), set(_WORD.findall(hypothesis.lower()))
    return len(p & h) / len(h) if h else 0.0


def _label(score: float) -> str:
    return "supported" if score >= SUPPORTED else "partial" if score >= PARTIAL else "unsupported"


def _premise(eids: list[str], evidence: dict[str, Evidence]) -> str:
    if len(eids) == 1:
        return evidence[eids[0]].text
    return "\n\n".join(f"[{e}] {evidence[e].text}" for e in eids)


class CitationVerifier:
    def __init__(
        self,
        nli: NLIModel,
        llm: LLMClient | None = None,
        *,
        threshold: float = SUPPORTED,
        rewrite: bool = True,
    ) -> None:
        self._nli = nli
        self._llm = llm
        self._threshold = threshold
        self._rewrite = rewrite

    async def verify(self, answer: str, evidence: dict[str, Evidence]) -> VerifiedAnswer:
        with obs.span("verify") as sink:
            return await self._verify(answer, evidence, sink)

    async def _judge(self, claim: Claim, evidence: dict[str, Evidence], context: str = "") -> None:
        cited = [e for e in claim.eids if e in evidence]
        premise = _premise(cited, evidence)
        judge = getattr(self._nli, "judge", None)  # LLM 判官能带前文（消解指代）
        if judge is not None:
            score = await judge(premise, claim.text, context)
        else:
            (score,) = await self._nli.entailment([(premise, claim.text)])
        claim.score = score
        claim.label = _label(score)
        claim.numbers_ok = numbers_grounded(claim.text, premise)
        claim.best_eid = max(cited, key=lambda e: _overlap(evidence[e].text, claim.text))
        claim.supported = score >= self._threshold and claim.numbers_ok

    async def _check(self, claim: Claim, evidence: dict[str, Evidence], context: str = "") -> None:
        await self._judge(claim, evidence, context)
        if claim.supported or not self._rewrite or self._llm is None:
            return
        cited = [e for e in claim.eids if e in evidence]
        rewritten = _clean_rewrite(
            await self._llm.complete(
                _REWRITE_PROMPT.format(claim=claim.text, evidence=_premise(cited, evidence))
            )
        )
        if not rewritten or rewritten == claim.text:
            return
        trial = claim.model_copy(update={"text": rewritten})
        await self._judge(trial, evidence, context)
        if trial.supported:  # 改写后成立才采用
            raw = claim.text
            for k, v in trial.model_dump().items():
                setattr(claim, k, v)
            claim.raw = raw

    async def _verify(
        self, answer: str, evidence: dict[str, Evidence], sink: Callable[..., Any]
    ) -> VerifiedAnswer:
        claims = split_claims(answer)
        invalid = 0
        cited: list[Claim] = []
        uncited: list[Claim] = []
        for c in claims:
            c.invalid_eids = [e for e in c.eids if e not in evidence]
            invalid += len(c.invalid_eids)
            (cited if any(e in evidence for e in c.eids) else uncited).append(c)

        prev = {id(c): claims[k - 1].text if k else "" for k, c in enumerate(claims)}
        await asyncio.gather(*(self._check(c, evidence, prev[id(c)]) for c in cited))
        facts = await classify_uncited([c.text for c in uncited], self._llm)
        for c, f in zip(uncited, facts, strict=True):
            c.label = "uncited_fact" if f else "uncited_other"
        for c in cited:
            if c.best_eid is not None:
                c.span = evidence[c.best_eid].provenance

        n_fact = sum(facts)
        n_ok = sum(c.supported for c in cited)
        denom = len(cited) + n_fact
        out_answer, raw = _write_back(answer, claims)
        result = VerifiedAnswer(
            answer=out_answer,
            answer_raw=raw,
            claims=claims,
            trust=n_ok / denom if denom else 0.0,
            trust_cited=n_ok / len(cited) if cited else 0.0,
            missing_citation=n_fact / denom if denom else 0.0,
            invalid_citations=invalid,
        )
        sink(
            metadata={
                "claims": len(claims),
                "cited": len(cited),
                "uncited_fact": n_fact,
                "trust": result.trust,
                "rewritten": sum(c.raw is not None for c in claims),
            }
        )
        return result


def _write_back(answer: str, claims: list[Claim]) -> tuple[str, str | None]:
    """V5：改写过的论断按原区间替换回答案，引用标记放在句末标点前。"""
    changed = [c for c in claims if c.raw is not None and c.start >= 0]
    if not changed:
        return answer, None
    out = answer
    for c in sorted(changed, key=lambda c: c.start, reverse=True):
        marks = "".join(f"[{e}]" for e in c.eids)
        text = c.text.rstrip()
        if text and text[-1] in _END_PUNCT:
            new = f"{text[:-1]} {marks}{text[-1]}"
        else:
            new = f"{text} {marks}"
        out = out[: c.start] + new + out[c.end :]
    return out, answer


_REWRITE_PROMPT = (
    "下面这句话与引用的证据不完全吻合。请严格依据证据改写这句话，"
    "只保留证据支持的内容，不要新增证据之外的信息；数字、单位和条件照抄证据；"
    "保持原句的语言。只输出改写后的句子。\n\n"
    "证据：{evidence}\n\n原句：{claim}\n\n改写后："
)


def _clean_rewrite(text: str) -> str:
    """去掉 LLM 重写时可能带上的标签/代码块（如 "改写后：" "**...**"）。"""
    t = (text or "").strip()
    for label in ("改写后：", "改写后:", "Rewritten:", "改写："):
        if t.startswith(label):
            t = t[len(label) :].strip()
    t = _EID.sub("", t).strip("*").strip()
    return t
