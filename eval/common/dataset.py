"""评测数据集加载（PRD 第 12 章）。

统一成 EvalExample：问题 + 标准答案 + gold 证据 id + 是否可回答。
内置 JSONL 加载器；QASPER / SciFact / LitSearch 的适配可在此扩展。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class EvalExample:
    qid: str
    question: str
    gold_answer: str = ""
    gold_evidence_ids: set[str] = field(default_factory=set)
    answerable: bool = True


@dataclass
class RetrievalExample:
    """检索评测用的一道题（来自出题脚本的 candidates.jsonl）。

    gold 是标准证据解析块 → grade。`:refN` 参考文献条目不进切块，第 7 天起由引用检索取回：
    换成入库的 ref_id（`:rN`）放进 gold；原始 id 仍记在 unreachable，供不含引用检索的
    旧评测（第 5 天）说明哪些证据它不可能取到。
    """

    qid: str
    qtype: str
    question_zh: str
    question_en: str
    answerable: bool
    gold: dict[str, int] = field(default_factory=dict)
    unreachable: list[str] = field(default_factory=list)
    quotes: dict[str, str] = field(default_factory=dict)
    gold_answer: str = ""
    key_points: list[str] = field(default_factory=list)


def ref_block_id(bid: str) -> str:
    """出题时的参考文献编号 `<paper>:ref36` → 入库的 ref_id `<paper>:r36`（同一个序号）。"""
    paper, _, tail = bid.rpartition(":ref")
    return f"{paper}:r{tail}"


def load_candidates(path: str | Path, *, keep_excluded: bool = False) -> list[RetrievalExample]:
    """读取 eval/reports/questions/candidates.jsonl；同一证据块重复标注时取最高 grade。

    默认跳过 EXCLUDED 里标准证据有误的题。
    """
    out: list[RetrievalExample] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        if "qid" not in d:  # 留出集文件头（_meta：随机种子、分层）
            continue
        if not keep_excluded and d["qid"] in EXCLUDED:
            continue
        gold: dict[str, int] = {}
        unreachable: list[str] = []
        quotes: dict[str, str] = {}
        for ev in d.get("gold_evidence") or []:
            bid = ev.get("block_id")
            if not bid:
                continue
            quotes.setdefault(bid, ev.get("quote") or "")
            if ":ref" in bid:
                # 参考文献条目：第 7 天起由引用检索取回，证据 id 是入库时的 ref_id（<paper>:rN）
                if bid not in unreachable:
                    unreachable.append(bid)
                bid = ref_block_id(bid)
            gold[bid] = max(gold.get(bid, 0), int(ev.get("grade", 1)))
        out.append(
            RetrievalExample(
                qid=str(d["qid"]),
                qtype=d["type"],
                question_zh=d.get("question_zh", ""),
                question_en=d.get("question_en", ""),
                answerable=bool(d.get("answerable", True)),
                gold=gold,
                unreachable=unreachable,
                quotes=quotes,
                gold_answer=d.get("gold_answer", ""),
                key_points=list(d.get("key_points") or []),
            )
        )
    return out


# 标准证据有误、已删除的题（用户 2026-12-02 定）
EXCLUDED = {
    "location-01": "证据 b96（Table 10 和 Table 3）与题目问的 Table 2 无关",
    "citation-02": "证据是 ALiBi 自己的摘要，不是 PI 引用 ALiBi 的句子",
}


def load_jsonl(path: str | Path) -> list[EvalExample]:
    """每行一个 JSON：{qid, question, gold_answer?, gold_evidence_ids?, answerable?}。"""
    out: list[EvalExample] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        d = json.loads(line)
        out.append(
            EvalExample(
                qid=str(d["qid"]),
                question=d["question"],
                gold_answer=d.get("gold_answer", ""),
                gold_evidence_ids=set(d.get("gold_evidence_ids", [])),
                answerable=d.get("answerable", True),
            )
        )
    return out
