"""第 7 天：引用检索（库内 / 库外 / 找不到 / 两篇之间）、数值行检索、模式 B、问题理解的新字段。"""

import json

from core.adapters.fakes import (
    FakeElementStore,
    FakeEmbedder,
    FakeGraphStore,
    FakeLLM,
    FakeReferenceStore,
    FakeReranker,
    FakeTableStore,
    FakeVectorStore,
)
from core.domain import Chunk, CiteSpec, ElementRecord, Granularity, ReferenceRecord
from core.ingest.schema import Provenance, ResultRow
from core.retrieval.citations import CitationSearch
from core.retrieval.pipeline import PipelineConfig, RetrievalPipeline
from core.retrieval.understand import parse_understanding

ALIASES = {"rof": ["RoFormer"], "pi": ["PI"], "yarn": ["YaRN"], "alibi": ["ALiBi"]}
NAMES = {n: pid for pid, names in ALIASES.items() for n in names}
SHORT = {pid: names[0] for pid, names in ALIASES.items()}


def chunk(cid, paper, text, cites=()):
    return Chunk(
        id=cid, paper_id=paper, collection="c", level=Granularity.CHUNK, text=text,
        cites=list(cites),
        provenance=Provenance(paper_id=paper, block_id=f"{cid}b", block_ids=[f"{cid}b"]),
    )  # fmt: skip


def ref(paper, idx, title, linked=None):
    return ReferenceRecord(
        ref_id=f"{paper}:r{idx}", paper_id=paper, idx=idx, raw=f"Some Author. {title}. 2021.",
        title=title, linked_paper_id=linked,
    )  # fmt: skip


async def stores():
    vs, emb = FakeVectorStore(), FakeEmbedder()
    chunks = [
        chunk("pi:C1", "pi", "We use rotary position embedding RoPE (Su et al.)", ["pi:r33"]),
        chunk("pi:C2", "pi", "Position interpolation extends the context window"),
        chunk("yarn:C1", "yarn", "RoPE rotary embedding as in RoFormer", ["yarn:r28"]),
        chunk("yarn:C2", "yarn", "Transformer-XL uses segment recurrence", ["yarn:r40"]),
        chunk("rof:C1", "rof", "We propose rotary position embedding"),
    ]
    await vs.upsert(chunks, await emb.embed([c.text for c in chunks]))
    refs = FakeReferenceStore()
    await refs.upsert([
        ref("pi", 33, "Roformer: Enhanced transformer with rotary position embedding", "rof"),
        ref("pi", 28, "Train short, test long", "alibi"),
        ref("yarn", 28, "RoFormer: Enhanced transformer with rotary position embedding", "rof"),
        ref("yarn", 6, "Extending context window via positional interpolation", "pi"),
        ref("yarn", 40, "Transformer-XL: Attentive language models"),
    ])  # fmt: skip
    return vs, emb, refs


def understanding(kind, **extra):
    return json.dumps({"kind": kind, "english_query": "q", "papers": [], **extra})


async def make_pipe(llm_reply, **kw):
    vs, emb, refs = await stores()
    pipe = RetrievalPipeline(
        embedder=emb, vector_store=vs, reranker=FakeReranker(),
        config=PipelineConfig.final(**kw.pop("cfg", {})), llm=FakeLLM(responses=[llm_reply]),
        paper_aliases=ALIASES, reference_store=refs, **kw,
    )  # fmt: skip
    return pipe


# --------------------------------------------------------------------------- #
# 问题理解的新字段
# --------------------------------------------------------------------------- #


def test_parse_cite_and_slots():
    u = parse_understanding(
        understanding("citation", cite={"source": None, "target": "RoFormer", "work": "null"}),
        NAMES,
    )
    assert u and u.cite == CiteSpec(target="rof")
    # 工作名其实是库内论文：当作 target
    u = parse_understanding(understanding("citation", cite={"work": "PI"}), NAMES)
    assert u and u.cite == CiteSpec(target="pi")
    u = parse_understanding(
        understanding(
            "numeric",
            slots={"method": "LoRA", "dataset": "PG19", "metric": "perplexity",
                   "conditions": {"rank": 8, "x": ""}},
            cite={"target": "PI"},
        ),
        NAMES,
    )  # fmt: skip
    assert u and u.cite is None and u.slots is not None
    assert u.slots.conditions == {"rank": "8"}
    # 非数值题不保留槽位
    u = parse_understanding(understanding("fact", slots={"method": "LoRA"}), NAMES)
    assert u and u.slots is None


# --------------------------------------------------------------------------- #
# 引用检索：四种情况
# --------------------------------------------------------------------------- #


async def test_cited_by_in_library():
    vs, emb, refs = await stores()
    qv = (await emb.embed(["rotary position embedding"]))[0][0]
    hits = await CitationSearch(refs, vs, SHORT).run(CiteSpec(target="rof"), qv)
    assert hits.trace["case"] == "cited_by"
    assert sorted(e.id for e in hits.references) == ["pi:r33", "yarn:r28"]
    assert all(e.role == "reference" for e in hits.references)
    assert "对应库内论文：RoFormer" in hits.references[0].text
    assert "第 34 条（ref33）" in next(e.text for e in hits.references if e.id == "pi:r33")
    # 每篇引用者 1 段引用它的正文
    assert sorted(e.id for e in hits.citing) == ["pi:C1", "yarn:C1"]
    assert all(e.role == "citing" for e in hits.citing)


async def test_external_work_returns_citations_and_missing():
    vs, emb, refs = await stores()
    qv = (await emb.embed(["segment recurrence"]))[0][0]
    hits = await CitationSearch(refs, vs, SHORT).run(CiteSpec(work="Transformer-XL"), qv)
    assert hits.trace["case"] == "external"
    assert hits.trace["missing_works"] == ["Transformer-XL"]
    assert [e.id for e in hits.references] == ["yarn:r40"]
    assert "库外文献" in hits.references[0].text
    assert [e.id for e in hits.citing] == ["yarn:C2"]


async def test_work_not_found_is_skipped():
    vs, emb, refs = await stores()
    qv = (await emb.embed(["x"]))[0][0]
    hits = await CitationSearch(refs, vs, SHORT).run(CiteSpec(work="Nonexistent Model"), qv)
    assert hits.references == [] and hits.trace["skipped"] == "work_not_found"


async def test_between_checks_both_directions_and_cites():
    vs, emb, refs = await stores()
    qv = (await emb.embed(["x"]))[0][0]
    cs = CitationSearch(refs, vs, SHORT)
    hits = await cs.run(CiteSpec(source="alibi", target="pi"), qv)
    assert hits.trace["case"] == "between" and [e.id for e in hits.references] == ["pi:r28"]
    # X 引用了谁：只列库内条目
    hits = await cs.run(CiteSpec(source="yarn"), qv)
    assert sorted(e.id for e in hits.references) == ["yarn:r28", "yarn:r6"]


# --------------------------------------------------------------------------- #
# 流水线接入
# --------------------------------------------------------------------------- #


async def test_pipeline_citation_front_and_not_scoped():
    reply = understanding("citation", papers=["RoFormer"], cite={"target": "RoFormer"})
    pipe = await make_pipe(reply)
    res = await pipe.retrieve("Which papers cite RoFormer?", {"collection": "c"})
    assert res.kind == "citation" and res.budget == 5500
    roles = [e.role for e in res.ranked]
    assert roles[:2] == ["reference", "reference"] and roles[2:4] == ["citing", "citing"]
    assert not res.trace["scoped"]  # 不限定在 RoFormer 里
    assert res.trace["citation"]["case"] == "cited_by"
    assert len({e.id for e in res.ranked}) == len(res.ranked)  # 引用段落不和检索命中重复

    off = await make_pipe(reply, cfg={"citation_graph": False})
    res = await off.retrieve("Which papers cite RoFormer?", {"collection": "c"})
    assert "reference" not in {e.role for e in res.ranked}


async def test_pipeline_rule_fallback_without_llm():
    vs, emb, refs = await stores()
    pipe = RetrievalPipeline(
        embedder=emb, vector_store=vs, reranker=FakeReranker(),
        config=PipelineConfig.final(understand=False), paper_aliases=ALIASES,
        reference_store=refs,
    )  # fmt: skip
    res = await pipe.retrieve("Which papers cite PI?", {"collection": "c"})
    assert res.kind == "citation"
    # 只点名 1 篇：谁引用了它 + 它引用了谁
    runs = res.trace["citation"]["runs"]
    assert [r["case"] for r in runs] == ["cited_by", "cites"]
    assert {"yarn:r6", "pi:r33", "pi:r28"} <= {e.id for e in res.ranked}


async def test_pipeline_numeric_rows_with_table():
    tables = FakeTableStore()
    src = Provenance(paper_id="pi", block_id="pi:b32", block_ids=["pi:b32"])
    await tables.insert_rows([
        ResultRow(method="LoRA", dataset="PG19", metric="perplexity", value=11.44,
                  conditions={"rank": "8"}, source=src),
        ResultRow(method="LoRA", dataset="PG19", metric="perplexity", value=11.82,
                  conditions={"rank": "16"}, source=src),
        ResultRow(method="Full FT", dataset="Books", metric="accuracy", value=8.08, source=src),
    ])  # fmt: skip
    elements = FakeElementStore()
    await elements.upsert(
        [ElementRecord(block_id="pi:b32", paper_id="pi", kind="table", label="Table 2",
                       markdown="| PPL | 11.44 | 11.82 |")],
        chunker="v2",
    )  # fmt: skip
    reply = understanding(
        "numeric",
        slots={"method": "LoRA", "dataset": "PG19", "metric": "perplexity",
               "conditions": {"rank": "8"}},
    )  # fmt: skip
    pipe = await make_pipe(reply, table_store=tables, element_store=elements)
    res = await pipe.retrieve("LoRA rank 8 PG19 perplexity?", {"collection": "c"})
    rows = [e for e in res.ranked if e.role == "row"]
    assert len(rows) == 2 and rows[0].text.endswith("→ 11.44")  # 条件命中的排前面
    assert rows[0].text.startswith("[Table 2 · PI]") and "rank=8" in rows[0].text
    assert res.ranked[0].role == "row" and res.ranked[2].role == "row_table"
    assert res.trace["rows"]["tables"] == ["Table 2"]

    # 槽位全空：跳过这一路
    pipe = await make_pipe(understanding("numeric", slots={}), table_store=tables)
    res = await pipe.retrieve("how much?", {"collection": "c"})
    assert res.trace["rows"] == {"skipped": "no_slots"}


async def test_mode_b_expand_switch():
    graph = FakeGraphStore()
    for p in ("pi", "yarn", "rof"):
        await graph.upsert_work(p)
    await graph.add_citation("yarn", "rof")
    reply = understanding("survey")
    pipe = await make_pipe(reply, graph_store=graph, cfg={"citation_expand": True})
    res = await pipe.retrieve("related work on rotary embedding", {"collection": "c"})
    assert res.trace["expand"]["seeds"]
    assert res.trace["expand"].get("neighbors") or res.trace["expand"].get("skipped")
    # 默认方案不开
    assert not PipelineConfig.final().citation_expand
