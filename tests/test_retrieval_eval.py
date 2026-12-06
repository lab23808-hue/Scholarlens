"""检索评测：按解析块判定召回的指标、同预算截断、题库加载、v1 整节块覆盖还原。"""

import json

from core.ingest.schema import Block, PaperIR
from eval.common import metrics
from eval.common.dataset import RetrievalExample, load_candidates
from eval.retrieval.retrieval_eval import Ranking, _v1_section_blocks, score_ranking

COV = [{"p:b1"}, {"p:b2", "p:b3"}, {"p:b9"}, {"p:b3"}]


def test_covered_recall_and_hit():
    gold = {"p:b3", "p:b9"}
    assert metrics.covered_recall(COV, gold, 1) == 0.0
    assert metrics.covered_recall(COV, gold, 2) == 0.5
    assert metrics.covered_recall(COV, gold, 3) == 1.0
    assert metrics.covered_hit(COV, gold, 1) == 0.0
    assert metrics.covered_hit(COV, gold, 2) == 1.0
    assert metrics.covered_recall(COV, set(), 2) == 1.0


def test_mrr_and_first_hit():
    assert metrics.first_hit_rank(COV, {"p:b9"}) == 3
    assert metrics.covered_mrr(COV, {"p:b9"}) == 1 / 3
    assert metrics.covered_mrr(COV, {"p:x"}) == 0.0


def test_ndcg_counts_each_gold_once():
    grades = {"p:b3": 2, "p:b9": 1}
    assert metrics.covered_ndcg([{"p:b3"}, {"p:b9"}], grades, 10) == 1.0
    # 第 4 位再次覆盖 b3 不加分
    assert 0 < metrics.covered_ndcg(COV, grades, 10) < 1.0
    assert metrics.covered_ndcg(COV, grades, 10) == metrics.covered_ndcg(COV[:3], grades, 10)


def test_budget_cut_skips_oversized_chunk():
    assert metrics.budget_cut([300, 1500, 400, 400], 1000) == [0, 2]
    assert metrics.budget_cut([1200], 1000) == []


def test_redundancy():
    assert metrics.redundancy(COV) == 1 - 4 / 5
    assert metrics.redundancy([]) == 0.0


def test_citation_block_precision():
    assert metrics.citation_block_precision([{"a"}, {"b", "c"}], {"c"}) == 0.5
    assert metrics.citation_block_precision([], {"c"}) == 1.0


def test_score_ranking_budget_metrics():
    ex = RetrievalExample("q", "fact", "", "", True, gold={"p:b3": 2, "p:b9": 2})
    r = Ranking(
        ids=["c1", "c2", "c3", "c4"],
        covered=COV,
        tokens=[600, 600, 300, 100],
        texts=[""] * 4,
        scores=[0.0] * 4,
    )
    m = score_ranking(r, ex)
    assert m["R@10"] == 1.0
    assert m["first_hit"] == 2
    # 1000 预算：c1(600) + c3(300) + c4(100)，c2 放不下；b9 经 c3、b3 经 c4 召回
    assert m["n@1000t"] == 3
    assert m["R@1000t"] == 1.0


def test_load_candidates_dedupes_and_splits_refs(tmp_path):
    row = {
        "qid": "x-1",
        "type": "citation",
        "question_zh": "问",
        "question_en": "q",
        "answerable": True,
        "gold_evidence": [
            {"block_id": "p:b1", "grade": 1, "quote": "a"},
            {"block_id": "p:b1", "grade": 2, "quote": "a"},
            {"block_id": "p:ref3", "grade": 2, "quote": "r"},
            {"block_id": None, "grade": 2},
        ],
    }
    f = tmp_path / "c.jsonl"
    f.write_text(json.dumps(row), encoding="utf-8")
    (ex,) = load_candidates(f)
    # 第 7 天起参考文献条目可达：换成入库的 ref_id；原始 id 仍记在 unreachable 给旧评测
    assert ex.gold == {"p:b1": 2, "p:r3": 2}
    assert ex.unreachable == ["p:ref3"]
    assert ex.quotes["p:b1"] == "a"


def test_v1_section_blocks_matches_v1_chunker_ids():
    from core.index.chunker import MultiGranularityChunker

    def blk(bid: str, typ: str, path: list[str]) -> Block:
        return Block(id=bid, type=typ, content="x", bboxes=[], section_path=path)

    paper = PaperIR(
        paper_id="p",
        title="T",
        blocks=[
            blk("p:b0", "text", []),
            blk("p:b1", "text", ["1 Intro"]),
            blk("p:b2", "text", ["2 Method"]),
            blk("p:b3", "caption", ["1 Intro"]),
        ],
    )
    cov = _v1_section_blocks(paper)
    ids = {c.id for c in MultiGranularityChunker()._section_chunks(paper)}
    assert set(cov) == ids
    assert cov["p:L1:1"] == {"p:b1", "p:b3"}
