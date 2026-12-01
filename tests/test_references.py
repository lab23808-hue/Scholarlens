"""参考文献结构化、库内互联、正文引用标记识别。不调用真实 LLM。"""

import asyncio

from core.domain import ReferenceRecord
from core.index.references import (
    CitationIndex,
    detect_style,
    link_library,
    norm_title,
    rule_fields,
    structure_references,
    work_id,
)
from core.ingest.schema import Block, PaperIR, Reference


def _ref(i, first, year, suffix="", title="", paper="p"):
    return ReferenceRecord(
        ref_id=f"{paper}:r{i}",
        paper_id=paper,
        idx=i,
        raw=f"{first}. {title}. {year}{suffix}",
        first_author=first,
        year=year,
        year_suffix=suffix,
        title=title,
        title_norm=norm_title(title),
    )


def test_rule_fields():
    raw = "J. Su et al. RoFormer. arXiv:2104.09864v2, 2021b. doi:10.1016/j.neucom.2023.127063."
    f = rule_fields(raw)
    assert f["year"] == 2021 and f["year_suffix"] == "b"
    assert f["arxiv_id"] == "2104.09864" and f["doi"] == "10.1016/j.neucom.2023.127063"


def test_author_year_citations():
    refs = [
        _ref(0, "Su", 2022),
        _ref(1, "Sun", 2022),
        _ref(2, "bloc97", 2023, "a"),
        _ref(3, "bloc97", 2023, "b"),
        _ref(4, "Together.ai", 2023),
        _ref(5, "Chen", 2023),
    ]
    idx = CitationIndex(refs, "author_year")
    assert idx.find("RoPE (Su et al., 2022), XPos (Sun et al., 2022)") == ["p:r0", "p:r1"]
    assert idx.find("NTK-by-parts (bloc97, 2023b)") == ["p:r3"]
    assert idx.find("as proposed by Chen et al. (2023)") == ["p:r5"]
    assert idx.find("such as Together.ai (Together.ai, 2023)") == ["p:r4"]
    assert idx.find("trained in 2023 on new data") == []  # 年份前面没有作者


def test_numeric_citations_and_style_detection():
    refs = [_ref(i, f"A{i}", 2020) for i in range(10)]
    idx = CitationIndex(refs, "numeric")
    assert idx.find("as shown in [3, 5–7] and [10].") == ["p:r2", "p:r4", "p:r5", "p:r6", "p:r9"]
    paper = PaperIR(
        paper_id="p",
        title="t",
        blocks=[Block(id="p:b0", type="text", content="Prior work [1, 2] and [3].", bboxes=[])],
    )
    assert detect_style(paper, refs) == "numeric"


def test_link_library_by_title():
    refs = [
        _ref(0, "Su", 2022, title="RoFormer: Enhanced Transformer with Rotary Position Embedding"),
        _ref(1, "X", 2020, title="Something else entirely"),
    ]
    lib = {"rof": "RoFormer: Enhanced Transformer with Rotary Position Embedding", "p": "Self"}
    link_library(refs, lib)
    assert refs[0].linked_paper_id == "rof" and refs[1].linked_paper_id is None
    assert work_id(refs[0]) == "rof" and work_id(refs[1]).startswith("title:")


class _LLM:
    async def structured(self, prompt, schema, *, model=None):
        return schema.model_validate(
            {
                "refs": [
                    {
                        "idx": 0,
                        "authors": ["Jianlin Su", "Yu Lu"],
                        "first_author": "Su",
                        "title": "RoFormer",
                        "year": 2021,
                    }
                ]
            }
        )


def test_structure_references_combines_llm_and_rules():
    paper = PaperIR(
        paper_id="p",
        title="t",
        references=[
            Reference(key="ref0", raw="J. Su, Y. Lu. RoFormer. arXiv:2104.09864, 2022."),
            Reference(key="ref1", raw="Unparsed entry, 2019."),
        ],
    )
    refs = asyncio.run(structure_references(paper, _LLM()))
    assert refs[0].first_author == "Su" and refs[0].year == 2022  # 年份以规则（原文最后一个）为准
    assert refs[0].arxiv_id == "2104.09864" and refs[0].title_norm == "roformer"
    assert refs[1].year == 2019 and refs[1].title == ""  # 模型没给的只保留规则字段
