"""评测指标（PRD 第 12 章）。纯函数，可单测。

- recall_at_k        证据段召回（QASPER evidence）
- answer_token_f1    答案与标准答案的 token 级 F1
- citation_precision / citation_recall  引用准确率 / 召回率
- refusal_correct    证据不足时是否正确拒答
"""

from __future__ import annotations

import re

_TOKEN = re.compile(r"[a-z0-9]+")


def _toks(s: str) -> list[str]:
    return _TOKEN.findall(s.lower())


def recall_at_k(retrieved_ids: list[str], gold_ids: set[str], k: int) -> float:
    """前 k 个召回里命中的 gold 证据占全部 gold 的比例。"""
    if not gold_ids:
        return 1.0
    topk = set(retrieved_ids[:k])
    return len(topk & gold_ids) / len(gold_ids)


def answer_token_f1(pred: str, gold: str) -> float:
    """SQuAD/QASPER 风格的 token F1。"""
    p, g = _toks(pred), _toks(gold)
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    from collections import Counter

    common = Counter(p) & Counter(g)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(p)
    recall = overlap / len(g)
    return 2 * precision * recall / (precision + recall)


def citation_precision(pred_pairs: set[tuple[str, str]], gold_pairs: set[tuple[str, str]]) -> float:
    """pred_pairs / gold_pairs 是 (claim_id, evidence_id) 对集合。"""
    if not pred_pairs:
        return 1.0
    return len(pred_pairs & gold_pairs) / len(pred_pairs)


def citation_recall(pred_pairs: set[tuple[str, str]], gold_pairs: set[tuple[str, str]]) -> float:
    if not gold_pairs:
        return 1.0
    return len(pred_pairs & gold_pairs) / len(gold_pairs)


def refusal_correct(did_refuse: bool, is_answerable: bool) -> bool:
    """可回答却拒答、或不可回答却硬答，都算错。"""
    return did_refuse != is_answerable


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


# --------------------------------------------------------------------------- #
# 检索评测：按解析块（block_id）判定召回
#
# 检索返回的是切块；每个切块覆盖若干解析块（provenance.block_ids）。标准证据是
# 解析块，切块覆盖了它就算召回。下面的函数都以「每个排名位置覆盖的解析块集合」
# 为输入，与切分方式无关，v1/v2 用同一套判定。
# --------------------------------------------------------------------------- #


def covered_recall(covered: list[set[str]], gold: set[str], k: int | None = None) -> float:
    """前 k 个切块覆盖到的标准证据占比。gold 为空返回 1.0。"""
    if not gold:
        return 1.0
    seen: set[str] = set()
    for c in covered[:k]:
        seen |= c
    return len(gold & seen) / len(gold)


def covered_hit(covered: list[set[str]], gold: set[str], k: int | None = None) -> float:
    """前 k 个切块里至少覆盖一个标准证据记 1，否则 0。"""
    return 1.0 if any(c & gold for c in covered[:k]) else 0.0


def first_hit_rank(covered: list[set[str]], gold: set[str]) -> int | None:
    """第一个覆盖标准证据的切块排名（从 1 开始），没有返回 None。"""
    for i, c in enumerate(covered, 1):
        if c & gold:
            return i
    return None


def covered_mrr(covered: list[set[str]], gold: set[str]) -> float:
    rank = first_hit_rank(covered, gold)
    return 1.0 / rank if rank else 0.0


def covered_ndcg(covered: list[set[str]], grades: dict[str, int], k: int) -> float:
    """nDCG@k：增益取该位置新覆盖的标准证据的最高 grade，每个证据只计一次。"""
    import math

    if not grades:
        return 1.0
    seen: set[str] = set()
    dcg = 0.0
    for i, c in enumerate(covered[:k], 1):
        new = (c & grades.keys()) - seen
        if new:
            dcg += max(grades[b] for b in new) / math.log2(i + 1)
            seen |= new
    ideal = sorted(grades.values(), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 1) for i, g in enumerate(ideal, 1))
    return dcg / idcg if idcg else 0.0


def budget_cut(tokens: list[int], budget: int) -> list[int]:
    """按排序依次放入切块，放不下的跳过、继续往后试，返回保留的下标。

    跳过而不是截止：一个超长块（如 v1 的整节块）不会让整个上下文变空。
    """
    kept: list[int] = []
    used = 0
    for i, t in enumerate(tokens):
        if used + t <= budget:
            kept.append(i)
            used += t
    return kept


def redundancy(covered: list[set[str]]) -> float:
    """冗余率 = 1 − 去重后的解析块数 / 各切块覆盖解析块数之和。"""
    total = sum(len(c) for c in covered)
    if not total:
        return 0.0
    return 1.0 - len(set().union(*covered)) / total


def citation_block_precision(cited: list[set[str]], gold: set[str]) -> float:
    """引用精确率（按解析块）：每条被引用证据覆盖的解析块与标准证据有交集即算对。

    cited 是每条论断所引证据覆盖的解析块；没有引用返回 1.0。
    """
    if not cited:
        return 1.0
    return sum(1 for c in cited if c & gold) / len(cited)


# --------------------------------------------------------------------------- #
# 原文口径：标准证据的引文出现在上下文里即算召回
#
# 按解析块计时，元素块里复制的提及句、父块/大块里包含的证据都可能被漏记；
# 按引文内容计则不管证据被装进哪种切块，只要文字送到了模型面前就算。
# --------------------------------------------------------------------------- #

SHINGLE = 5


def _shingles(words: list[str], n: int = SHINGLE) -> set[tuple[str, ...]]:
    if len(words) < n:
        return {tuple(words)} if words else set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def quote_found(quote: str, context: str, threshold: float = 0.6) -> bool:
    """引文里被上下文中出现的 5 词片段覆盖到的词占 threshold 以上即算找到。

    按片段覆盖而不是整句匹配：引文中间常有省略号、公式写法差异或插入的「(Equation 1)」。
    """
    q = _toks(quote)
    if not q:
        return False
    if len(q) < SHINGLE:
        return " ".join(q) in " ".join(_toks(context))
    ctx = _shingles(_toks(context))
    covered = [False] * len(q)
    for i in range(len(q) - SHINGLE + 1):
        if tuple(q[i : i + SHINGLE]) in ctx:
            covered[i : i + SHINGLE] = [True] * SHINGLE
    return sum(covered) / len(q) >= threshold


def quote_recall(quotes: dict[str, str], context: str) -> float:
    """quotes：标准证据块 → 引文。没有引文的证据不计入分母；都没有时返回 1.0。"""
    valid = [q for q in quotes.values() if q.strip()]
    if not valid:
        return 1.0
    return sum(quote_found(q, context) for q in valid) / len(valid)
