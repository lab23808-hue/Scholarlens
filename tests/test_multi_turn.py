"""多轮问答（T4）：追问改写、历史预算注入、降级与兼容。"""

from __future__ import annotations

import pytest
import pytest_asyncio

from core.adapters.fakes import FakeLLM, FakeNLI
from core.config import settings
from core.domain import Evidence, Provenance
from core.memory.conversation import ChatTurn
from core.memory.rewrite import QueryRewriter, RewrittenQuestion
from core.qa import HISTORY_HEADER, QAService, with_history
from core.verify.citation import CitationVerifier

HISTORY = [
    ChatTurn(role="user", content="YaRN 的核心方法是什么？"),
    ChatTurn(role="assistant", content="YaRN 用频率感知插值扩展上下文窗口 [e0]。"),
]


def _ev(
    eid: str = "e0",
    text: str = "YaRN uses frequency-aware interpolation.",
    score: float = 0.9,
) -> Evidence:
    return Evidence(
        id=eid, text=text, score=score,
        provenance=Provenance(paper_id="p1", page=1, block_id="b1"),
    )


class _Recorder:
    """记录检索用的问题（替换 QAService._prepare 的底层检索器）。"""

    def __init__(self) -> None:
        self.queries: list[str] = []


def _service(llm: FakeLLM, rec: _Recorder, rewriter: QueryRewriter | None) -> QAService:
    svc = QAService(
        llm=llm,
        verifier=CitationVerifier(FakeNLI(), None),
        pipeline=None,
        rewriter=rewriter,
    )
    # 旧检索路径用 _retriever；这里注入一个最小桩记录 query 文本并返回一条证据
    svc._retriever = _RecordingRetriever(rec)  # type: ignore[assignment]
    return svc


class _RecordingRetriever:
    def __init__(self, rec: _Recorder) -> None:
        self.rec = rec

    async def retrieve(self, q):
        self.rec.queries.append(q.text)
        return [_ev(score=0.9)]


# ---- QueryRewriter ----

async def test_rewriter_skips_without_history():
    llm = FakeLLM(structured_responses=[RewrittenQuestion(standalone="不应该被调用", changed=True)])
    rw = QueryRewriter(llm)
    res = await rw.rewrite("它是什么？", [])
    assert res.question == "它是什么？" and res.changed is False
    assert llm.calls == []


async def test_rewriter_skips_when_only_user_messages():
    llm = FakeLLM(structured_responses=[RewrittenQuestion(standalone="x", changed=True)])
    res = await QueryRewriter(llm).rewrite("追问", [ChatTurn(role="user", content="上一问")])
    assert res.question == "追问" and llm.calls == []


async def test_rewriter_uses_structured_and_returns_standalone():
    llm = FakeLLM(
        structured_responses=[
            RewrittenQuestion(standalone="YaRN 的第二个贡献是什么？", changed=True)
        ]
    )
    res = await QueryRewriter(llm).rewrite("它的第二个贡献呢", HISTORY)
    assert res.question == "YaRN 的第二个贡献是什么？" and res.changed is True and res.error is None
    assert "YaRN 的核心方法是什么" in llm.calls[0]


async def test_rewriter_limits_turns_and_clips_assistant():
    history: list[ChatTurn] = []
    for i in range(6):
        history.append(ChatTurn(role="user", content=f"问题{i}"))
        history.append(ChatTurn(role="assistant", content=f"回答{i}" + "长" * 1000))
    llm = FakeLLM(structured_responses=[RewrittenQuestion(standalone="改写后", changed=True)])
    rw = QueryRewriter(llm, max_turns=2)
    await rw.rewrite("追问", history)
    prompt = llm.calls[0]
    assert "问题5" in prompt and "问题4" in prompt
    assert "问题3" not in prompt and "问题0" not in prompt
    assert "长" * 601 not in prompt  # assistant 截断到 600 字


@pytest.mark.parametrize("exc", [RuntimeError("boom"), TimeoutError()])
async def test_rewriter_falls_back_on_exception(exc):
    class BoomLLM(FakeLLM):
        async def structured(self, prompt, schema, *, model=None):
            self.calls.append(prompt)
            raise exc

    res = await QueryRewriter(BoomLLM()).rewrite("它的贡献呢", HISTORY)
    assert res.question == "它的贡献呢" and res.changed is False and res.error


@pytest.mark.parametrize("text", ["", "   ", "长" * 401])
async def test_rewriter_falls_back_on_bad_output(text):
    llm = FakeLLM(structured_responses=[RewrittenQuestion(standalone=text, changed=True)])
    res = await QueryRewriter(llm).rewrite("原问题", HISTORY)
    assert res.question == "原问题" and res.changed is False and res.error in ("empty", "too_long")


async def test_rewriter_disabled_by_settings(monkeypatch):
    monkeypatch.setattr(settings, "multi_turn_enabled", False)
    llm = FakeLLM(structured_responses=[RewrittenQuestion(standalone="改写", changed=True)])
    res = await QueryRewriter(llm).rewrite("原问题", HISTORY)
    assert res.question == "原问题" and llm.calls == []


# ---- 历史预算 ----

def test_history_budget_drops_oldest_and_keeps_latest():
    svc = QAService(llm=FakeLLM(), verifier=CitationVerifier(FakeNLI(), None))
    svc._count = len  # 每字符 1 token，便于断言
    old = [
        ChatTurn(role="user", content="旧" * 1200),
        ChatTurn(role="assistant", content="旧答" * 200),
    ]
    recent = [ChatTurn(role="user", content="新问题"), ChatTurn(role="assistant", content="新回答")]
    block, tokens = svc._history_block(old + recent)
    assert tokens <= settings.history_budget_tokens
    assert "新问题" in block and "新回答" in block
    assert "旧" * 1200 not in block  # 最旧的先丢


def test_history_budget_truncates_single_huge_message():
    svc = QAService(llm=FakeLLM(), verifier=CitationVerifier(FakeNLI(), None))
    svc._count = len
    block, tokens = svc._history_block([ChatTurn(role="assistant", content="很" * 5000)])
    assert 0 < tokens <= settings.history_budget_tokens
    assert block.startswith("助手：") and len(block) == tokens


def test_with_history_marks_block_and_keeps_prompt_when_empty():
    p = "问题：它呢？\n\n证据：…"
    assert with_history(p, "") == p
    out = with_history(p, "用户：上一问\n助手：上一答")
    assert out.startswith(HISTORY_HEADER) and "不可作为证据引用" in out
    assert out.endswith(p) and out.index("上一答") < out.index(p)


# ---- QAService 接线 ----

async def test_stream_without_history_does_not_rewrite_and_prompt_unchanged():
    rec = _Recorder()
    llm = FakeLLM(
        responses=["YaRN uses frequency-aware interpolation [e0]."],
        structured_responses=[RewrittenQuestion(standalone="不该出现", changed=True)],
    )
    svc = _service(llm, rec, QueryRewriter(llm))
    events = [ev async for ev in svc.stream("YaRN 的方法？")]
    done = events[-1]
    assert done["event"] == "done"
    assert done["data"]["rewritten_question"] == "YaRN 的方法？"
    assert done["data"]["history_tokens"] == 0
    assert rec.queries == ["YaRN 的方法？"]
    # 没调 structured：FakeLLM 的 structured_responses 还在
    assert len(llm._structured) == 1
    assert HISTORY_HEADER not in llm.calls[0]


async def test_stream_rewrites_search_but_generates_from_original_plus_history():
    rec = _Recorder()
    llm = FakeLLM(
        responses=["YaRN 的第二个贡献是…… [e0]."],
        structured_responses=[
            RewrittenQuestion(standalone="YaRN 的第二个贡献是什么", changed=True)
        ],
    )
    svc = _service(llm, rec, QueryRewriter(llm))
    events = [ev async for ev in svc.stream("它的第二个贡献呢", history=HISTORY)]
    done = events[-1]["data"]
    assert rec.queries == ["YaRN 的第二个贡献是什么"]
    assert done["rewritten_question"] == "YaRN 的第二个贡献是什么"
    assert done["history_tokens"] > 0
    gen_prompt = llm.calls[-1]
    assert "它的第二个贡献呢" in gen_prompt and "【当前问题】" in gen_prompt
    assert "YaRN 的核心方法是什么" in gen_prompt
    assert "YaRN 的第二个贡献是什么" not in gen_prompt  # 生成用原问题，不用改写


async def test_stream_rewrite_failure_uses_original_question():
    rec = _Recorder()

    class BoomLLM(FakeLLM):
        async def structured(self, prompt, schema, *, model=None):
            raise RuntimeError("rewrite down")

    llm = BoomLLM(responses=["回答 [e0]."])
    svc = _service(llm, rec, QueryRewriter(llm))
    events = [ev async for ev in svc.stream("它的贡献呢", history=HISTORY)]
    assert events[-1]["event"] == "done"
    assert rec.queries == ["它的贡献呢"]
    assert events[-1]["data"]["rewritten_question"] == "它的贡献呢"


async def test_answer_with_history_injects_block_into_non_stream_prompt():
    rec = _Recorder()
    llm = FakeLLM(responses=["YaRN 的贡献是频率感知插值 [e0]."])
    svc = _service(llm, rec, QueryRewriter(llm))
    res = await svc.answer("它的贡献呢", history=HISTORY)
    assert res.answer.answer
    assert HISTORY_HEADER in llm.calls[-1] and "它的贡献呢" in llm.calls[-1]


@pytest_asyncio.fixture
async def fake_indexed(paper):
    from core.container import build_container

    c = build_container()
    await c.indexer.index_paper(paper)
    c.qa._pipeline.cfg.refuse_threshold = 0.0
    return c


async def test_container_has_rewriter_and_history_flows(fake_indexed):
    c = fake_indexed
    # 改写返回改写后的问题；流水线的问题理解在同一次空列表后按规则退回
    c.qa._llm = FakeLLM(
        responses=["YaRN reaches lower perplexity at 128K [e0]."],
        structured_responses=[
            RewrittenQuestion(standalone="YaRN perplexity at 128k", changed=True),
        ],
    )
    c.verifier._llm = c.qa._llm
    assert isinstance(c.qa._rewriter, QueryRewriter)
    c.qa._rewriter = QueryRewriter(c.qa._llm)
    events = [
        ev
        async for ev in c.qa.stream(
            "它呢",
            history=[ChatTurn("user", "Yarn 怎样扩展上下文"), ChatTurn("assistant", "做插值")],
        )
    ]
    assert events[-1]["event"] == "done"
    assert events[-1]["data"]["history_tokens"] > 0
    assert any("【当前问题】" in call for call in c.qa._llm.calls)
    assert events[-1]["data"]["rewritten_question"] == "YaRN perplexity at 128k"
