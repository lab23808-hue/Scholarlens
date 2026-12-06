"""第 6 天续：问题理解解析、子查询轮流合并、按题型预算与父块、附件上限、原文口径召回、别名清洗。"""

from core.adapters.fakes import FakeEmbedder, FakeLLM, FakeReranker, FakeVectorStore
from core.domain import Chunk, Evidence, Granularity
from core.index.paper_card import clean_aliases
from core.ingest.schema import Provenance
from core.retrieval.pipeline import (
    PipelineConfig,
    RetrievalPipeline,
    RetrievalResult,
    budget_for,
    pack,
    round_robin,
)
from core.retrieval.signals import route
from core.retrieval.understand import parse_understanding
from eval.common import metrics

NAMES = {"PI": "pi", "YaRN": "yarn", "Position Interpolation": "pi"}


def ev(eid, text="some words " * 5, role="hit", **kw):
    return Evidence(
        id=eid,
        text=text,
        provenance=Provenance(paper_id="p", block_id=f"p:{eid}", block_ids=[f"p:{eid}"]),
        role=role,
        **kw,
    )


def test_parse_understanding_maps_papers_and_drops_subs_for_simple_kinds():
    raw = (
        '好的：{"kind": "comparison", "english_query": "PI vs YaRN fine-tuning cost", '
        '"papers": ["PI", "yarn", "Unknown"], "sub_queries": ['
        '{"query": "PI fine-tunes 1000 steps", "paper": "PI"}, {"query": "YaRN 10x less tokens"}]}'
    )
    u = parse_understanding(raw, NAMES)
    assert u is not None and u.kind == "comparison"
    assert u.papers == ["pi", "yarn"]
    assert [(q.query, q.paper) for q in u.sub_queries] == [
        ("PI fine-tunes 1000 steps", "pi"),
        ("YaRN 10x less tokens", None),
    ]
    fact = parse_understanding(raw.replace('"comparison"', '"fact"'), NAMES)
    assert fact is not None and fact.sub_queries == []
    assert parse_understanding("not json", NAMES) is None
    assert parse_understanding('{"kind": "weird", "english_query": "x"}', NAMES) is None


def test_round_robin_dedupes():
    a = [ev("a1"), ev("x"), ev("a3")]
    b = [ev("b1"), ev("x")]
    assert [e.id for e in round_robin([a, b])] == ["a1", "b1", "x", "a3"]


def test_budget_for_kind():
    assert budget_for("fact") == 5500
    assert budget_for("location") == 5500
    assert budget_for("method") == 8000 and budget_for("survey") == 8000


def _res(ranked, **kw):
    return RetrievalResult(
        route=route("plain question"), queries={}, candidates=[], ranked=ranked, **kw
    )


def test_parent_only_when_result_allows():
    c = ev("c1", level=2, parent_id="P0")
    par = ev("P0", text="parent words " * 8, role="parent", level=2)
    cfg = PipelineConfig(parent=True, parent_by_kind=True)
    assert [e.id for e in pack(_res([c], parents={"P0": par}), 1000, cfg)] == ["c1"]
    allowed = _res([c], parents={"P0": par}, use_parent=True)
    assert [e.id for e in pack(allowed, 1000, cfg)] == ["P0"]


def test_attach_limit_requires_signal_and_caps():
    h = ev("h1")
    atts = [ev(f"a{i}", role="attachment") for i in range(5)]
    res = _res([h], attachments={"h1": atts})
    assert [e.id for e in pack(res, 1000, PipelineConfig(attachments=True, attach_limit=True))] == [
        "h1"
    ]
    strong = RetrievalResult(
        route=route("表 3 的困惑度是多少"),
        queries={},
        candidates=[],
        ranked=[h],
        attachments={"h1": atts},
    )
    ids = [e.id for e in pack(strong, 1000, PipelineConfig(attachments=True, attach_limit=True))]
    assert ids == ["h1", "a0", "a1", "a2"]


async def test_understand_english_only_and_subqueries():
    chunks = [
        Chunk(id=f"p:C{i}", paper_id="p", collection="c", level=Granularity.CHUNK, text=t,
              provenance=Provenance(paper_id="p", block_id=f"p:b{i}", block_ids=[f"p:b{i}"]))
        for i, t in enumerate(["attention sink initial tokens", "softmax denominator removed",
                               "rolling kv cache recent tokens"])
    ]  # fmt: skip
    vs, emb = FakeVectorStore(), FakeEmbedder()
    await vs.upsert(chunks, await emb.embed([c.text for c in chunks]))
    llm = FakeLLM(
        responses=[
            '{"kind": "method", "english_query": "why attention sink keeps model stable", '
            '"papers": ["StreamingLLM"], "sub_queries": [{"query": "softmax denominator removed", '
            '"paper": "StreamingLLM"}]}'
        ]
    )
    pipe = RetrievalPipeline(
        embedder=emb, vector_store=vs, reranker=FakeReranker(),
        config=PipelineConfig.final(), llm=llm, paper_aliases={"p": ["StreamingLLM"]},
    )  # fmt: skip
    res = await pipe.retrieve("StreamingLLM 为什么丢掉初始 token 还稳定？", {"collection": "c"})
    assert res.kind == "method" and res.budget == 8000
    assert res.queries["en"] == "why attention sink keeps model stable"
    assert list(res.paths) == ["dense:0", "sparse"]  # 只用英文查询
    assert "softmax denominator removed" in res.sub_ranked
    assert res.use_parent and res.trace["scoped"]


def test_quote_recall():
    ctx = (
        "Intro. The nature of the SoftMax function prevents all attended tokens "
        "from having zero values. End."
    )
    q = {
        "b1": "The nature of the SoftMax function (Equation 1) prevents all attended "
        "tokens from having zero values."
    }
    assert metrics.quote_recall(q, ctx) == 1.0
    assert metrics.quote_recall(q, "unrelated text about something else entirely here") == 0.0
    assert metrics.quote_recall({"b": "short quote"}, "a short quote here") == 1.0
    assert metrics.quote_recall({}, "x") == 1.0


def test_clean_aliases_drops_base_models():
    assert clean_aliases(["LongLlama2", "LLAMA 2", "Llama-2", "GPT-4", "YaRN", "yarn"]) == [
        "LongLlama2",
        "YaRN",
    ]
