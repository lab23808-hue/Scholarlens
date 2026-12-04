"""第 8 天：阈值拒答、上下文组装（去重 / 合并 / 表格截断 / 预算）、证据格式、拒答常量。"""

from core.domain import Evidence
from core.ingest.schema import BBox, Provenance
from core.llm.prompts import REFUSAL_TEXT, is_refusal
from core.retrieval.context import assemble, format_context, header, truncate_table
from core.retrieval.pipeline import PipelineConfig, RetrievalResult
from core.retrieval.signals import RouteResult, Signals

TITLES = {"pi": "PI", "yarn": "YaRN"}


def ev(eid, paper="pi", text="text", score=0.8, role="hit", level=2, block=None, page=1):
    b = block or f"{paper}:b{eid}"
    return Evidence(
        id=eid,
        text=text,
        score=score,
        provenance=Provenance(
            paper_id=paper,
            block_id=b,
            block_ids=[b],
            bboxes=[BBox(page=page, x0=0, y0=0, x1=1, y1=1)],
        ),  # fmt: skip
        level=level,
        tokens=len(text),
        role=role,
    )


def result(ranked, *, kind="fact", labels=(), numeric=False):
    r = RouteResult(intent="factoid", signals=Signals(labels=list(labels), numeric=numeric))
    return RetrievalResult(route=r, queries={"orig": "q"}, candidates=[], ranked=ranked, kind=kind)


def count(text):
    return max(1, len(text) // 4)


# --------------------------------------------------------------------------- #
# 拒答
# --------------------------------------------------------------------------- #


def test_refuse_when_top_score_low():
    cfg = PipelineConfig.final(refuse_threshold=0.5, keep_threshold=0.0)
    r = result([ev("a", score=0.2), ev("b", score=0.1)])
    pack = assemble(r, "q", cfg, count=count)
    assert pack.refused and "0.200" in pack.refuse_reason
    assert pack.prompt == "" and pack.evidence == {}


def test_structured_hit_not_refused():
    cfg = PipelineConfig.final(refuse_threshold=0.5)
    r = result([ev("pi:r3", role="reference", score=0.0)], kind="citation")
    pack = assemble(r, "q", cfg, count=count)
    assert not pack.refused
    assert list(pack.evidence) == ["e0"]


def test_threshold_off_by_default():
    assert PipelineConfig.final().refuse_threshold == 0.0
    r = result([ev("a", score=0.01)])
    assert not assemble(r, "q", PipelineConfig.final(), count=count).refused


def test_is_refusal():
    assert is_refusal(REFUSAL_TEXT)
    assert is_refusal(f"  {REFUSAL_TEXT}（论文未报告该指标）")
    assert not is_refusal("PI 在 8192 长度下为 11.44 [e1]。")


# --------------------------------------------------------------------------- #
# 低分丢弃、去重、合并
# --------------------------------------------------------------------------- #


def test_keep_threshold_drops_low_score_hits():
    cfg = PipelineConfig.final(keep_threshold=0.3)
    r = result([ev("a", score=0.8), ev("b", score=0.2), ev("c", text="row", role="row", score=0.0)])
    pack = assemble(r, "q", cfg, count=count)
    status = {i.ev.id: i.status for i in pack.items}
    assert status == {"a": "kept", "b": "low_score", "c": "kept"}  # 结构化命中不受影响
    assert pack.evidence["e0"].id == "e0"


def test_dup_text_kept_once():
    same = "rotary position embedding"
    r = result([ev("a", text=same), ev("b", text=same)])
    pack = assemble(r, "q", PipelineConfig.final(), count=count)
    assert len(pack.evidence) == 1
    assert [i.status for i in pack.items] == ["kept", "dup"]


def test_merge_same_block_coverage():
    a = ev("a", text="first half", block="pi:b1")
    b = ev("b", text="second half", block="pi:b1")  # 同一解析块切出的两块
    pack = assemble(result([a, b]), "q", PipelineConfig.final(), count=count)
    assert len(pack.evidence) == 1
    assert pack.evidence["e0"].text == "first half\nsecond half"
    assert [i.status for i in pack.items] == ["kept", "merged"]


# --------------------------------------------------------------------------- #
# 预算与格式
# --------------------------------------------------------------------------- #


def test_budget_is_min_of_kind_and_cap_formula():
    r = result([ev("a")], kind="fact")  # 题型预算 5500
    pack = assemble(r, "q", PipelineConfig.final(), count=count, cap=10000, reserve=1000)
    assert pack.kind_budget == 5500
    assert pack.budget == min(5500, pack.cap_budget)
    big = result([ev("a")], kind="survey")  # 题型预算 8000
    pack = assemble(big, "q", PipelineConfig.final(), count=count, cap=10000, reserve=1000)
    assert pack.budget == min(8000, pack.cap_budget)


def test_over_budget_drops_whole_evidence():
    long_text = "x" * 40000  # 10000 token，超过 8000 档的预算
    r = result([ev("a", text="short"), ev("b", text=long_text)], kind="survey")
    pack = assemble(r, "q", PipelineConfig.final(), count=count)
    assert len(pack.evidence) == 1
    assert pack.items[-1].status == "over_budget"


def test_header_title_and_pages():
    e = ev("a", page=6)
    assert header("e3", e, TITLES) == "[e3] 《PI》 · p.6"
    assert "《YaRN》" in format_context({"e0": ev("a", paper="yarn")}, TITLES)


def test_table_truncated_keeps_header_and_hit_rows():
    rows = "\n".join(f"| LoRA | {i} |" for i in range(40))
    table = "| method | value |\n|---|---|\n" + rows
    out = truncate_table(table, {"lora"})
    assert out is not None and "……（共 40 行" in out and out.count("| LoRA |") <= 28
    assert truncate_table("| a |\n|---|\n| 1 |", {"a"}) is None  # 没超不截断
