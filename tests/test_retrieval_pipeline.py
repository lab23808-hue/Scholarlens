"""第 6 天：信号抽取与意图规则、检索流水线（去重、配额、装入预算、开关全关等同原检索）。"""

import pytest

from core.adapters.fakes import (
    FakeElementStore,
    FakeEmbedder,
    FakeParentStore,
    FakeReranker,
    FakeVectorStore,
)
from core.domain import Chunk, ElementRecord, Evidence, Granularity, ParentBlock
from core.ingest.schema import Provenance
from core.retrieval.hybrid import HybridRetriever
from core.retrieval.pipeline import (
    PipelineConfig,
    RetrievalPipeline,
    RetrievalResult,
    dedupe,
    pack,
    quota_order,
)
from core.retrieval.signals import detect_lang, route

ALIASES = {"pi": ["PI", "Position Interpolation"], "yarn": ["YaRN"], "alibi": ["ALiBi"]}


# --------------------------------------------------------------------------- #
# 信号与意图（方案附录 A.3）
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("text", "intent", "labels"),
    [
        ("表 3 里 YaRN 在 PG19 上的困惑度是多少", "paper_specific", ["Table 3"]),
        ("图 2 展示了什么", "paper_specific", ["Figure 2"]),
        ("Fig. 3 shows what", "paper_specific", ["Figure 3"]),
        ("公式 (3) 中 s 的含义", "paper_specific", ["Eq. 3"]),
        ("Eq. 5 中的温度系数", "paper_specific", ["Eq. 5"]),
        ("这代表 3 种不同的插值方式吗", "factoid", []),
        ("What are the best practices for RoPE scaling?", "factoid", []),
        ("PI 在 PG19 上 8192 长度的困惑度", "numeric", []),
        ("哪些论文引用了 Position Interpolation", "factoid", []),
        ("第 3 节讲了什么", "paper_specific", ["Section 3"]),
        ("附录 A 的实验设置", "paper_specific", ["Appendix A"]),
    ],
)
def test_boundary_cases(text, intent, labels):
    r = route(text, ALIASES)
    assert r.intent == intent
    assert [x.label for x in r.signals.labels] == labels


def test_signals_are_independent():
    s = route("表 3 里 YaRN 在 PG19 上的困惑度是多少", ALIASES).signals
    assert s.numeric and s.papers == ["yarn"] and s.lang == "zh"
    assert route("哪些论文引用了 Position Interpolation", ALIASES).signals.citation
    assert route("PI 的图 1 画了什么", ALIASES).signals.figure


def test_short_alias_needs_word_boundary_and_case():
    assert route("PI 和 ALiBi 的区别", ALIASES).signals.papers == ["pi", "alibi"]
    assert route("compute pi digits with PIPE", ALIASES).signals.papers == []


def test_survey_and_lang():
    assert route("长上下文评测方法是如何演进的？请综述", ALIASES).intent == "survey"
    assert route("库中有哪些论文引用了 RoFormer", ALIASES).intent != "survey"
    assert detect_lang("在使用 Position Interpolation 扩展 LLaMA 时固定使用多少步") == "zh"
    assert detect_lang("How many steps does PI use?") == "en"


# --------------------------------------------------------------------------- #
# 纯函数
# --------------------------------------------------------------------------- #


def ev(eid, blocks, text=None, paper="p", role="hit", **kw):
    return Evidence(
        id=eid,
        text=text or f"text of {eid} " * 5,
        provenance=Provenance(paper_id=paper, block_id=blocks[0], block_ids=blocks),
        role=role,
        **kw,
    )


def test_dedupe_keeps_split_paragraph_drops_contained():
    a = ev("sec", ["b1", "b2"], text="alpha beta gamma delta")
    b = ev("chunk", ["b1"], text="alpha beta")
    c1 = ev("c1", ["b5"], text="first half")
    c2 = ev("c2", ["b5"], text="second half")
    assert [e.id for e in dedupe([a, b, c1, c2])] == ["sec", "c1", "c2"]
    assert [e.id for e in dedupe([b, a])] == ["chunk", "sec"]


def test_quota_order_round_robin():
    r = [ev("a1", ["x"], paper="A"), ev("a2", ["y"], paper="A"), ev("a3", ["z"], paper="A"),
         ev("b1", ["w"], paper="B")]  # fmt: skip
    assert [e.id for e in quota_order(r, ["A", "B"], 1)] == ["a1", "b1", "a2", "a3"]
    assert [e.id for e in quota_order(r, ["B", "A"], 2)] == ["a1", "b1", "a2", "a3"]


def _result(ranked, **kw):
    return RetrievalResult(
        route=route("plain question"), queries={}, candidates=[], ranked=ranked, **kw
    )


def test_pack_budget_skips_oversized():
    big = ev("big", ["b1"], text="w " * 3000)
    small = ev("s", ["b2"], text="few words here")
    out = pack(_result([big, small]), 100, PipelineConfig())
    assert [e.id for e in out] == ["s"]


def test_pack_parent_once_and_fallback_to_child():
    c1 = ev("c1", ["b1"], level=2, parent_id="P0")
    c2 = ev("c2", ["b2"], level=2, parent_id="P0")
    par = ev("P0", ["b1", "b2"], text="parent text " * 10, role="parent", level=2)
    res = _result([c1, c2], parents={"P0": par})
    assert [e.id for e in pack(res, 1000, PipelineConfig(parent=True))] == ["P0"]
    # 父块放不下：退回子块
    small = pack(res, 20, PipelineConfig(parent=True))
    assert [e.id for e in small] == ["c1"]


def test_pack_attachments_deferred_without_signal():
    h1, h2 = ev("h1", ["b1"]), ev("h2", ["b2"])
    att = ev("p:E:b9", ["b9"], role="attachment")
    res = _result([h1, h2], attachments={"h1": [att]})
    ids = [e.id for e in pack(res, 1000, PipelineConfig(attachments=True))]
    assert ids == ["h1", "h2", "p:E:b9"]
    assert [e.id for e in pack(res, 1000, PipelineConfig())] == ["h1", "h2"]


# --------------------------------------------------------------------------- #
# 流水线（fake 后端）
# --------------------------------------------------------------------------- #


def _chunks():
    prov = lambda b: Provenance(paper_id="p", block_id=b, block_ids=[b])  # noqa: E731
    return [
        Chunk(id="p:C0", paper_id="p", collection="c", level=Granularity.CHUNK,
              text="YaRN extends the context window with temperature scaling.",
              provenance=prov("p:b1"), parent_id="p:P0", mentions=["Table 2"]),
        Chunk(id="p:C1", paper_id="p", collection="c", level=Granularity.CHUNK,
              text="As Table 2 shows, YaRN beats PI on perplexity.",
              provenance=prov("p:b3"), parent_id="p:P0", mentions=["Table 2"]),
        Chunk(id="p:E:b2", paper_id="p", collection="c", level=Granularity.ELEMENT,
              kind="table", label="Table 2", text="Table 2: perplexity of YaRN and PI.",
              provenance=prov("p:b2")),
    ]  # fmt: skip


async def _setup():
    vs, emb = FakeVectorStore(), FakeEmbedder()
    chunks = _chunks()
    await vs.upsert(chunks, await emb.embed([c.text for c in chunks]))
    parents, elements = FakeParentStore(), FakeElementStore()
    await parents.upsert(
        [ParentBlock(id="p:P0", paper_id="p", text="YaRN ... As Table 2 shows ...",
                     child_ids=["p:C0", "p:C1"], block_ids=["p:b1", "p:b2", "p:b3"])],
        chunker="v2",
    )  # fmt: skip
    await elements.upsert(
        [ElementRecord(block_id="p:b2", paper_id="p", kind="table", label="Table 2", label_no=2,
                       caption="Table 2: perplexity of YaRN and PI.",
                       mention_chunk_ids=["p:C1"])],
        chunker="v2",
    )  # fmt: skip
    return vs, emb, parents, elements


async def test_all_off_matches_hybrid_order():
    vs, emb, _, _ = await _setup()
    rr = FakeReranker()
    pipe = RetrievalPipeline(embedder=emb, vector_store=vs, reranker=rr)
    res = await pipe.retrieve("YaRN perplexity", {"collection": "c"})
    from core.domain import Query

    old = await HybridRetriever(embedder=emb, vector_store=vs, reranker=rr).retrieve(
        Query(text="YaRN perplexity", filters={"collection": "c"}, top_k=50)
    )
    assert [e.id for e in res.ranked] == [e.id for e in old]


async def test_label_lookup_and_expansions():
    vs, emb, parents, elements = await _setup()
    cfg = PipelineConfig.all_on()
    pipe = RetrievalPipeline(
        embedder=emb, vector_store=vs, reranker=FakeReranker(), config=cfg,
        parent_store=parents, element_store=elements, chunk_fetcher=vs,
        paper_aliases={"p": ["YaRN"]},
    )  # fmt: skip
    res = await pipe.retrieve("YaRN 论文的表 2 展示了什么", {"collection": "c"})
    assert res.ranked[0].role == "label" and res.ranked[0].id == "p:E:b2"
    assert res.mention_chunks["p:E:b2"][0].id == "p:C1"
    assert "p:P0" in res.parents
    packed = pack(res, 2000, cfg)
    assert {"label", "parent"} <= {e.role for e in packed}
