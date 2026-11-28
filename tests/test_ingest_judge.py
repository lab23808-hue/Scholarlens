"""LLM 图表判官：只判有图表的页、输入整理、去重。不调用真实 LLM。"""

import asyncio

from core.ingest.judge import dedupe, judge_paper, page_inputs, summarize
from core.ingest.schema import BBox, Block, PaperIR


def _paper():
    return PaperIR(
        paper_id="p",
        title="t",
        blocks=[
            Block(
                id="p:b0",
                type="text",
                content="body",
                bboxes=[BBox(page=1, x0=0, y0=0, x1=1, y1=1)],
            ),
            Block(
                id="p:b1",
                type="table",
                content="<table><tr><td>Model</td><td>Acc</td></tr><tr><td>A</td><td>1.0</td></tr></table>",
                caption="Table 1: Results",
                label="Table 1",
                bboxes=[BBox(page=2, x0=100, y0=100, x1=480, y1=300)],
            ),
        ],
    )


def test_only_pages_with_figures_or_tables_are_judged():
    texts = ["plain text page", "Table 1: Results\nModel Acc", "Figure 3: Lost figure\nmore text"]
    inputs = page_inputs(_paper(), texts)
    assert set(inputs) == {2, 3}
    assert "Model | Acc" in inputs[2]["elements"] and "左栏" in inputs[2]["elements"]
    assert inputs[3]["elements"] == "（没有解析出图表）"
    assert "Figure 3: Lost figure" in inputs[3]["captions"]


class _FakeLLM:
    def __init__(self):
        self.calls = 0

    async def structured(self, prompt, schema, *, model=None):
        self.calls += 1
        ok = {"label": "pass", "reason": ""}
        bad = {"label": "fail", "reason": "Table 1 丢失"}
        return schema.model_validate({"checks": {"figures": ok, "captions": bad, "tables": bad}})


def test_judge_skips_pages_without_visuals_and_dedupes_captions():
    llm = _FakeLLM()
    pages = asyncio.run(judge_paper(_paper(), ["plain", "Table 1: Results"], llm))
    assert llm.calls == 1
    assert pages[0]["overall"] == "na"
    assert pages[1]["overall"] == "fail"
    assert pages[1]["checks"]["captions"]["label"] == "pass"  # 已记在 tables
    s = summarize(pages)
    assert s["pages_judged"] == 1 and s["by_dimension"]["tables"] == [2]


def test_dedupe_keeps_caption_issue_when_nothing_else_failed():
    ok = {"label": "pass", "reason": ""}
    bad = {"label": "fail", "reason": "x"}
    checks = {"figures": ok, "captions": bad, "tables": ok}
    assert dedupe(dict(checks))["captions"]["label"] == "fail"
