"""`eval/configs/final.yaml` 与代码一致（决策 D4：线上用代码默认方案，配置文件只服务复现）。"""

from dataclasses import asdict

import pytest

import core.index.structured_chunker as sc
from core.adapters.llm_nli import JUDGE_VERSION
from core.config import settings
from core.llm.catalog import cheap_id, strong_id
from core.retrieval import context
from core.retrieval.pipeline import PipelineConfig, budget_for
from core.text.tokens import GEN_TOKEN_RATIO
from core.verify.citation import SUPPORTED
from eval.common.final_config import load_final, load_raw


def test_retrieval_equals_day8():
    kw = {"translate_model": cheap_id(), "understand_model": cheap_id()}
    assert asdict(load_final()) == asdict(PipelineConfig.day8(**kw))


def test_other_sections_match_code():
    raw = load_raw()
    t = raw["corpus"]["chunk_tokens"]
    assert (t["min"], t["target"], t["max"]) == (sc.CHUNK_MIN, sc.CHUNK_TARGET, sc.CHUNK_MAX)
    assert (t["tail_merge_max"], t["parent_max"]) == (sc.TAIL_MERGE_MAX, sc.PARENT_MAX)
    m = raw["models"]
    assert m["embedding"] == settings.embedding_model
    assert m["reranker"] == settings.reranker_model
    assert (m["generation"], m["small"]) == (strong_id(), cheap_id())
    a = raw["assembly"]
    assert (a["budget_small"], a["budget_large"]) == (budget_for("fact"), budget_for("method"))
    assert (a["context_cap"], a["answer_reserve"]) == (context.CONTEXT_CAP, context.ANSWER_RESERVE)
    assert a["token_ratio"] == GEN_TOKEN_RATIO
    v = raw["verify"]
    assert v["threshold"] == SUPPORTED and v["judge_version"] == JUDGE_VERSION
    from eval.e2e.e2e_eval import KP_JUDGE_VERSION

    assert raw["eval"]["kp_judge_version"] == KP_JUDGE_VERSION


def test_from_dict_rejects_unknown_field():
    with pytest.raises(ValueError, match="parnet"):
        PipelineConfig.from_dict({"parnet": True})
