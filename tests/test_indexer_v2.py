"""入库编排：v2 切分结果写入向量库、父块、元素、参考文献、引用图、数值行、论文卡片。

全部用 fakes。
"""

import asyncio

from core.adapters.fakes import (
    FakeElementStore,
    FakeEmbedder,
    FakeGraphStore,
    FakeParentStore,
    FakeReferenceStore,
    FakeTableStore,
    FakeVectorStore,
)
from core.domain import Granularity
from core.index.indexer import Indexer
from core.index.registry import InMemoryPaperRegistry
from core.index.structured_chunker import StructuredChunker
from core.index.table_extractor import TableExtractor
from core.ingest.schema import BBox, Block, PaperIR, Reference

ROFORMER = "RoFormer: Enhanced Transformer with Rotary Position Embedding"


def _paper(pid="p", title="YaRN: Efficient Context Window Extension"):
    table = "<table><tr><td>Method</td><td>PPL</td></tr><tr><td>YaRN</td><td>2.37</td></tr></table>"
    bb = [BBox(page=1, x0=0, y0=0, x1=1, y1=1)]
    return PaperIR(
        paper_id=pid,
        title=title,
        abstract="We extend RoPE.",
        blocks=[
            Block(
                id=f"{pid}:b0",
                type="text",
                section_path=["1 Intro"],
                bboxes=bb,
                content=(
                    "RoPE (Su et al., 2022) is popular. As shown in Table 1, YaRN reaches 2.37."
                ),
            ),
            Block(
                id=f"{pid}:b1",
                type="table",
                section_path=["1 Intro"],
                bboxes=bb,
                content=table,
                caption="Table 1: Perplexity.",
                label="Table 1",
                label_no=1,
            ),
        ],
        references=[
            Reference(
                key="ref0",
                raw="J. Su. RoFormer: Enhanced Transformer with Rotary Position Embedding. 2022.",
            ),
            Reference(key="ref1", raw="A. Outside. Some external work. 2020."),
        ],
    )


class _LLM:
    async def structured(self, prompt, schema, *, model=None):
        name = schema.__name__
        if name == "_Refs":
            return schema.model_validate(
                {
                    "refs": [
                        {
                            "idx": 0,
                            "authors": ["J. Su"],
                            "first_author": "Su",
                            "title": ROFORMER,
                        },
                        {
                            "idx": 1,
                            "authors": ["A. Outside"],
                            "first_author": "Outside",
                            "title": "Some external work",
                        },
                    ]
                }
            )
        if name == "PaperCard":
            return schema.model_validate(
                {
                    "aliases": ["YaRN", "yarn"],
                    "methods": ["YaRN"],
                    "datasets": ["PG19"],
                    "metrics": ["perplexity"],
                }
            )
        return schema.model_validate(
            {
                "rows": [
                    {
                        "method": "YaRN (s=16)",
                        "dataset": "PG19",
                        "metric": "ppl",
                        "value": 2.37,
                        "conditions": [{"key": "eval_length", "value": "8192"}],
                    }
                ]
            }
        )


def test_index_v2_writes_every_store_and_is_idempotent():
    llm = _LLM()
    stores = dict(
        vector_store=FakeVectorStore(),
        parent_store=FakeParentStore(),
        element_store=FakeElementStore(),
        reference_store=FakeReferenceStore(),
        graph_store=FakeGraphStore(),
        table_store=FakeTableStore(),
        registry=InMemoryPaperRegistry(),
    )
    indexer = Indexer(
        embedder=FakeEmbedder(),
        chunker=StructuredChunker(),
        llm=llm,
        table_extractor=TableExtractor(llm),
        **stores,
    )
    library = {"rof": "RoFormer: Enhanced Transformer with Rotary Position Embedding"}
    for _ in range(2):  # 重复入库不产生重复数据
        rep = asyncio.run(indexer.index_paper(_paper(), collection="lib", library=library))
    assert rep.chunker == "v2" and rep.skipped == []
    assert (
        rep.n_references == 2
        and rep.n_linked == 1
        and rep.n_table_rows == 1
        and rep.n_citations == 2
    )

    vs = stores["vector_store"]
    chunks = list(vs._chunks.values())
    assert len(chunks) == rep.n_chunks and all(c.collection == "lib" for c in chunks)
    body = next(c for c in chunks if c.level == Granularity.CHUNK)
    assert body.cites == ["p:r0"] and body.mentions == ["Table 1"]

    assert len(stores["parent_store"].items) == rep.n_parents
    found = asyncio.run(stores["element_store"].find(["p"], "table", 1, chunker="v2"))
    assert found[0].markdown.startswith("| Method | PPL |")

    rows = stores["table_store"].rows
    assert (
        len(rows) == 1
        and rows[0].method == "YaRN"
        and rows[0].conditions == {"eval_length": "8192"}
    )

    g = stores["graph_store"]
    assert asyncio.run(g.expand(["p"], 1)) == ["rof"]  # 库外文献不出现在扩展结果里
    assert g.edges[("p", "rof")]["n_contexts"] == 1

    meta = asyncio.run(stores["registry"].get("p"))
    assert meta.aliases == ["YaRN"] and meta.datasets == ["PG19"]


def test_index_without_llm_skips_llm_steps():
    indexer = Indexer(
        embedder=FakeEmbedder(),
        vector_store=FakeVectorStore(),
        chunker=StructuredChunker(),
        parent_store=FakeParentStore(),
        element_store=FakeElementStore(),
        registry=InMemoryPaperRegistry(),
    )
    rep = asyncio.run(indexer.index_paper(_paper()))
    assert {"references", "paper_card"} <= set(rep.skipped) and rep.n_parents >= 1


def test_vectors_only_reuses_stored_references():
    llm = _LLM()
    refs = FakeReferenceStore()
    full = Indexer(
        embedder=FakeEmbedder(),
        vector_store=FakeVectorStore(),
        chunker=StructuredChunker(),
        llm=llm,
        reference_store=refs,
    )
    asyncio.run(full.index_paper(_paper(), library={"rof": ROFORMER}))
    vs = FakeVectorStore()
    vec_only = Indexer(
        embedder=FakeEmbedder(), vector_store=vs, chunker=StructuredChunker(), reference_store=refs
    )
    rep = asyncio.run(vec_only.index_paper(_paper()))
    body = next(c for c in vs._chunks.values() if c.level == Granularity.CHUNK)
    assert body.cites == ["p:r0"] and rep.n_references == 2 and "references" not in rep.skipped
