"""T2 LLM 弹性：超时、退避重试、按档位降级、error 事件与指标。"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from core.adapters.litellm_client import LiteLLMClient, classify_error
from core.adapters.multi_llm import FALLBACK_TARGETS, MultiGatewayLLM
from core.config import settings
from core.llm.catalog import ModelSpec

# ---- 测试替身 ----


class _StatusError(Exception):
    def __init__(self, status_code: int, msg: str = "boom") -> None:
        super().__init__(msg)
        self.status_code = status_code


def _resp(text: str, pt: int = 10, ct: int = 5) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(prompt_tokens=pt, completion_tokens=ct),
    )


def _chunk(text: str | None, usage: tuple[int, int] | None = None) -> SimpleNamespace:
    delta = SimpleNamespace(content=text)
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=delta)] if text is not None else [],
        usage=(
            SimpleNamespace(prompt_tokens=usage[0], completion_tokens=usage[1]) if usage else None
        ),
    )


class _Stream:
    """可脚本化的流：item 是字符串（chunk）或异常（抛出）。"""

    def __init__(self, items: list[object]) -> None:
        self._items = list(items)

    def __aiter__(self) -> _Stream:
        return self

    async def __anext__(self) -> SimpleNamespace:
        if not self._items:
            raise StopAsyncIteration
        item = self._items.pop(0)
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, tuple):
            return _chunk(*item)
        return _chunk(item)


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    monkeypatch.setattr(settings, "llm_retry_backoff", 0.0)
    monkeypatch.setattr(settings, "llm_max_retries", 2)
    monkeypatch.setattr(settings, "llm_timeout", 1.0)
    monkeypatch.setattr(settings, "llm_stream_first_token_timeout", 1.0)


def _client(**kw) -> LiteLLMClient:
    """显式指定 api_base/protocol，不继承本地 .env 里的网关配置。"""
    kw.setdefault("default_model", "m")
    kw.setdefault("api_base", "http://gw/v1")
    kw.setdefault("protocol", "openai")
    return LiteLLMClient(**kw)


def _patch_acompletion(monkeypatch, handler):
    """替换 litellm.acompletion；handler(call_index, kwargs) 返回响应/流或抛异常。"""
    import litellm

    calls: list[dict] = []

    async def fake(**kwargs):
        calls.append(kwargs)
        return handler(len(calls) - 1, kwargs)

    monkeypatch.setattr(litellm, "acompletion", fake)
    return calls


# ---- classify ----


def test_classify_error_categories():
    assert classify_error(_StatusError(429)) == "rate_limit"
    assert classify_error(_StatusError(503)) == "server_error"
    assert classify_error(TimeoutError()) == "timeout"
    assert classify_error(TimeoutError()) == "timeout"
    assert classify_error(ConnectionError("reset")) == "connection"
    assert classify_error(_StatusError(400)) is None
    assert classify_error(_StatusError(401)) is None
    assert classify_error(ValueError("x")) is None


# ---- 重试 ----


async def test_complete_retries_then_succeeds(monkeypatch):
    def handler(i, kw):
        if i < 2:
            raise _StatusError(503)
        return _resp("ok")

    calls = _patch_acompletion(monkeypatch, handler)
    out = await _client().complete("hi")
    assert out == "ok"
    assert len(calls) == 3
    assert calls[0]["timeout"] == 1.0


async def test_complete_429_and_timeout_retry(monkeypatch):
    def handler(i, kw):
        if i == 0:
            raise _StatusError(429)
        if i == 1:
            raise TimeoutError()
        return _resp("ok")

    calls = _patch_acompletion(monkeypatch, handler)
    assert await _client().complete("hi") == "ok"
    assert len(calls) == 3


async def test_complete_non_retryable_400_not_retried(monkeypatch):
    def handler(i, kw):
        raise _StatusError(400, "bad request")

    calls = _patch_acompletion(monkeypatch, handler)
    with pytest.raises(_StatusError):
        await _client().complete("hi")
    assert len(calls) == 1


async def test_retry_exhausted_raises_original(monkeypatch):
    def handler(i, kw):
        raise _StatusError(502, "gateway")

    calls = _patch_acompletion(monkeypatch, handler)
    with pytest.raises(_StatusError, match="gateway"):
        await _client().complete("hi")
    assert len(calls) == 1 + 2  # 首次 + max_retries


async def test_retry_metric_incremented(monkeypatch):
    from core.obs.metrics import LLM_RETRIES

    def handler(i, kw):
        if i == 0:
            raise _StatusError(429)
        return _resp("ok")

    _patch_acompletion(monkeypatch, handler)
    before = LLM_RETRIES.labels(model="m", reason="rate_limit")._value.get()
    await _client().complete("hi")
    after = LLM_RETRIES.labels(model="m", reason="rate_limit")._value.get()
    assert after == before + 1


# ---- 超时 ----


async def test_complete_total_timeout_triggers_retry(monkeypatch):
    import litellm

    attempts = {"n": 0}

    async def fake(**kw):
        attempts["n"] += 1
        if attempts["n"] == 1:
            await asyncio.sleep(5)  # 超过 llm_timeout=1.0
        return _resp("late-but-ok")

    monkeypatch.setattr(litellm, "acompletion", fake)
    out = await _client().complete("hi")
    assert out == "late-but-ok"
    assert attempts["n"] == 2


async def test_stream_first_token_timeout_retries(monkeypatch):
    import litellm

    attempts = {"n": 0}

    async def fake(**kw):
        attempts["n"] += 1
        if attempts["n"] == 1:

            async def slow():
                await asyncio.sleep(5)
                yield _chunk("x")

            return slow()
        return _Stream(["he", "llo"])

    monkeypatch.setattr(litellm, "acompletion", fake)
    out = "".join([t async for t in _client().stream("hi")])
    assert out == "hello"
    assert attempts["n"] == 2


# ---- 降级 ----


def _two_clients(monkeypatch, handler_factory):
    """主客户端 opus → 降级 haiku；返回 (opus, calls)。"""
    haiku = _client(
        default_model="haiku-model", api_base="http://h/v1", api_key="k", model_id="haiku"
    )
    opus = _client(
        default_model="opus-model",
        api_base="http://o/v1",
        api_key="k",
        fallback=haiku,
        model_id="opus",
    )
    calls = _patch_acompletion(monkeypatch, handler_factory)
    return opus, calls


async def test_fallback_after_primary_exhausted(monkeypatch):
    from core.obs.metrics import LLM_FALLBACKS

    def handler(i, kw):
        if "opus-model" in kw["model"]:
            raise _StatusError(503)
        return _resp("from-haiku", pt=7, ct=3)

    opus, calls = _two_clients(monkeypatch, handler)
    before = LLM_FALLBACKS.labels(from_model="opus", to_model="haiku")._value.get()
    out = await opus.complete("hi")
    assert out == "from-haiku"
    models = [c["model"] for c in calls]
    assert models == ["openai/opus-model"] * 3 + ["openai/haiku-model"]
    assert LLM_FALLBACKS.labels(from_model="opus", to_model="haiku")._value.get() == before + 1


async def test_fallback_only_one_round(monkeypatch):
    def handler(i, kw):
        raise _StatusError(503)

    opus, calls = _two_clients(monkeypatch, handler)
    with pytest.raises(RuntimeError, match="降级模型 haiku 也失败"):
        await opus.complete("hi")
    # 主 3 次 + 降级 3 次，不继续循环
    assert len(calls) == 6


async def test_no_fallback_on_non_retryable(monkeypatch):
    def handler(i, kw):
        raise _StatusError(400)

    opus, calls = _two_clients(monkeypatch, handler)
    with pytest.raises(_StatusError):
        await opus.complete("hi")
    assert len(calls) == 1  # 直接抛，不降级


async def test_no_fallback_when_unconfigured(monkeypatch):
    def handler(i, kw):
        raise _StatusError(503)

    calls = _patch_acompletion(monkeypatch, handler)
    with pytest.raises(_StatusError):
        await _client().complete("hi")
    assert len(calls) == 3


async def test_stream_fallback_before_first_token(monkeypatch):
    def handler(i, kw):
        if "opus-model" in kw["model"]:
            return _Stream([_StatusError(503)])
        return _Stream(["a", "b", "c"])

    opus, calls = _two_clients(monkeypatch, handler)
    out = "".join([t async for t in opus.stream("hi")])
    assert out == "abc"
    assert [c["model"] for c in calls] == ["openai/opus-model"] * 3 + ["openai/haiku-model"]


async def test_stream_error_after_first_token_not_retried(monkeypatch):
    def handler(i, kw):
        return _Stream(["a", _StatusError(503)])

    opus, calls = _two_clients(monkeypatch, handler)
    got: list[str] = []
    with pytest.raises(_StatusError):
        async for t in opus.stream("hi"):
            got.append(t)
    assert got == ["a"]
    assert len(calls) == 1  # 已开始输出：不重试不降级


async def test_stream_usage_metered(monkeypatch):
    def handler(i, kw):
        return _Stream(["a", ("b", (11, 4))])

    _patch_acompletion(monkeypatch, handler)
    out = "".join([t async for t in _client().stream("hi")])
    assert out == "ab"


# ---- MultiGatewayLLM 降级映射 ----


def _spec(sid, model, base="https://x/v1", key="k", tier="flagship"):
    return ModelSpec(
        id=sid, label=sid, description="", tier=tier, model=model, api_base=base, api_key=key
    )


def test_multi_gateway_injects_fallback_by_tier():
    cat = {
        "opus": _spec("opus", "claude-opus-5-5"),
        "haiku": _spec("haiku", "claude-haiku-5-5", tier="cheap"),
        "deepseek": _spec(
            "deepseek", "deepseek-chat", base="https://api.deepseek.com/v1", tier="cheap"
        ),
    }
    m = MultiGatewayLLM(cat, default_id="opus")
    assert m._resolve("opus")._fallback is m._resolve("haiku")
    assert m._resolve("deepseek")._fallback is m._resolve("haiku")
    assert m._resolve("haiku")._fallback is None
    assert m._resolve("opus")._label == "opus"


def test_multi_gateway_no_fallback_target_when_haiku_missing():
    cat = {"opus": _spec("opus", "claude-opus-5-5")}
    m = MultiGatewayLLM(cat, default_id="opus")
    assert m._resolve("opus")._fallback is None
    assert FALLBACK_TARGETS["opus"] == "haiku"


# ---- QAService.stream error 事件 ----


class _FailingStreamLLM:
    """先吐若干 token 再抛异常，或首个 token 前就抛。"""

    def __init__(self, tokens: list[str], exc: BaseException) -> None:
        self._tokens = tokens
        self._exc = exc

    async def stream(self, prompt, *, model=None, system=None):
        for t in self._tokens:
            yield t
        raise self._exc

    async def complete(self, prompt, **kw):  # pragma: no cover
        raise self._exc

    async def structured(self, prompt, schema, **kw):  # pragma: no cover
        raise self._exc


def _container_with_failing_llm(exc: BaseException, tokens: list[str] | None = None):
    from core.adapters.fakes import FakeLLM
    from core.container import build_container

    c = build_container()
    c.qa._pipeline.cfg.refuse_threshold = 0.0
    # 让检索一定有证据：用假索引装一篇论文
    return c, FakeLLM(), _FailingStreamLLM(tokens or [], exc)


async def test_qa_stream_emits_error_event_on_llm_failure(paper, monkeypatch):
    from core.adapters.fakes import FakeLLM
    from core.container import build_container

    c = build_container()
    await c.indexer.index_paper(paper)
    c.qa._pipeline.cfg.refuse_threshold = 0.0
    c.qa._llm = _FailingStreamLLM(["部分", "回答"], _StatusError(503))
    c.verifier._llm = FakeLLM()
    events = [ev async for ev in c.qa.stream("yarn perplexity")]
    kinds = [e["event"] for e in events]
    assert kinds[:2] == ["token", "token"]
    assert kinds[-1] == "error"
    assert "done" not in kinds
    assert events[-1]["data"]["message"] == "模型服务暂时不可用，请稍后重试"
    assert events[-1]["data"]["code"] == "server_error"


async def test_qa_stream_error_before_first_token(paper):
    from core.container import build_container

    c = build_container()
    await c.indexer.index_paper(paper)
    c.qa._pipeline.cfg.refuse_threshold = 0.0
    c.qa._llm = _FailingStreamLLM([], TimeoutError())
    events = [ev async for ev in c.qa.stream("yarn perplexity")]
    assert [e["event"] for e in events] == ["error"]
    assert events[0]["data"]["code"] == "timeout"
