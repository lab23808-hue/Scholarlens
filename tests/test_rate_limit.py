"""T3 限流 + 向量缓存 TTL。"""

from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient

from core.cache.rate_limit import (
    InMemoryRateLimiter,
    RateLimitDecision,
    RateLimiter,
    RedisRateLimiter,
)
from core.config import settings

# ---- 测试替身 ----


class _FakeRedis:
    """只实现 incr/expire/ttl 的最小桩，记录调用序列。"""

    def __init__(self, ttl_value: int = 42) -> None:
        self.counts: dict[str, int] = {}
        self.expires: dict[str, int] = {}
        self.calls: list[tuple] = []
        self.ttl_value = ttl_value

    async def incr(self, key: str) -> int:
        self.calls.append(("incr", key))
        self.counts[key] = self.counts.get(key, 0) + 1
        return self.counts[key]

    async def expire(self, key: str, seconds: int) -> bool:
        self.calls.append(("expire", key, seconds))
        self.expires[key] = seconds
        return True

    async def ttl(self, key: str) -> int:
        self.calls.append(("ttl", key))
        return self.ttl_value

    async def delete(self, key: str) -> int:
        self.counts.pop(key, None)
        return 1


class _BrokenRedis:
    async def incr(self, key: str) -> int:
        raise ConnectionError("redis down")


def _deps():
    from apps.api import deps

    return deps


@pytest.fixture
def _reset_limiter():
    """每个用例前清空限流器单例与测试用内存限流器。"""
    from apps.api import deps

    deps.get_rate_limiter.cache_clear()
    yield
    deps.get_rate_limiter.cache_clear()


# ---- 内存限流器 ----


async def test_in_memory_limiter_allows_n_then_rejects():
    rl = InMemoryRateLimiter(clock=lambda: 1000.0)
    for i in range(3):
        d = await rl.hit("u", limit=3, window_seconds=60)
        assert d.allowed and d.retry_after == 0 and d.remaining == 2 - i
    d = await rl.hit("u", limit=3, window_seconds=60)
    assert not d.allowed and d.retry_after > 0 and d.remaining == 0


async def test_in_memory_limiter_window_resets():
    now = {"t": 1000.0}
    rl = InMemoryRateLimiter(clock=lambda: now["t"])
    for _ in range(3):
        assert (await rl.hit("u", 3, 60)).allowed
    assert not (await rl.hit("u", 3, 60)).allowed
    now["t"] = 1000.0 + 61  # 进入下一个 60 秒窗口
    assert (await rl.hit("u", 3, 60)).allowed


async def test_in_memory_limiter_keys_independent():
    rl = InMemoryRateLimiter()
    for _ in range(2):
        assert (await rl.hit("a", 2, 60)).allowed
    assert not (await rl.hit("a", 2, 60)).allowed
    assert (await rl.hit("b", 2, 60)).allowed


async def test_in_memory_limiter_satisfies_protocol():
    assert isinstance(InMemoryRateLimiter(), RateLimiter)


# ---- Redis 限流器 ----


async def test_redis_limiter_calls_incr_expire_ttl():
    fake = _FakeRedis(ttl_value=42)
    rl = RedisRateLimiter("redis://x", client=fake)
    d1 = await rl.hit("u", limit=2, window_seconds=60)
    assert d1.allowed and d1.remaining == 1
    # 第一次 INCR 返回 1 → 设置 EXPIRE
    assert [c[0] for c in fake.calls] == ["incr", "expire"]
    assert fake.calls[1][2] == 60
    d2 = await rl.hit("u", limit=2, window_seconds=60)
    assert d2.allowed and d2.remaining == 0
    assert [c[0] for c in fake.calls][2:] == ["incr"]  # 第二次不再 EXPIRE
    d3 = await rl.hit("u", limit=2, window_seconds=60)
    assert not d3.allowed and d3.retry_after == 42
    assert fake.calls[-1] == ("ttl", fake.calls[-1][1])


async def test_redis_limiter_key_shape():
    fake = _FakeRedis()
    rl = RedisRateLimiter("redis://x", namespace="sl", client=fake)
    await rl.hit("/query:alice", limit=5, window_seconds=60)
    key = fake.calls[0][1]
    assert key.startswith("sl:rl:/query:alice:") and key.rsplit(":", 1)[1].isdigit()


async def test_redis_limiter_degrades_open_when_redis_down():
    rl = RedisRateLimiter("redis://x", client=_BrokenRedis())
    d = await rl.hit("u", limit=1, window_seconds=60)
    assert d.allowed and d.retry_after == 0


def test_redis_limiter_satisfies_protocol():
    assert isinstance(RedisRateLimiter("redis://x"), RateLimiter)


# ---- API 级：/query 限流 ----


@pytest.fixture
def api_client(monkeypatch, paper):
    """和 tests/test_api.py 类似的 TestClient，但每个用例独立的容器与内存限流器。"""
    from apps.api import deps

    monkeypatch.setattr(settings, "rate_limit_enabled", True)
    monkeypatch.setattr(settings, "use_db", False)
    deps.get_rate_limiter.cache_clear()
    deps.get_container.cache_clear()
    c = deps.get_container()
    asyncio.run(c.indexer.index_paper(paper))
    from core.adapters.fakes import FakeLLM

    llm = FakeLLM(responses=["YaRN reaches lower perplexity at 128K [e0]."] * 10)
    c.qa._llm = llm
    c.verifier._llm = llm
    from apps.api.main import app

    yield TestClient(app)
    deps.get_rate_limiter.cache_clear()
    deps.get_container.cache_clear()


def test_query_rate_limited_after_n_with_retry_after(monkeypatch, api_client, auth):
    monkeypatch.setattr(settings, "rate_limit_query_per_min", 2)
    h = auth(api_client, "rl_user")
    for i in range(2):
        r = api_client.post("/query", json={"question": "yarn perplexity"}, headers=h)
        assert r.status_code == 200, (i, r.text[:200])
    r = api_client.post("/query", json={"question": "yarn perplexity"}, headers=h)
    assert r.status_code == 429
    assert "Retry-After" in r.headers and int(r.headers["Retry-After"]) >= 1
    assert "频繁" in r.json()["detail"]


def test_rate_limit_disabled_no_reject(monkeypatch, api_client, auth):
    monkeypatch.setattr(settings, "rate_limit_enabled", False)
    monkeypatch.setattr(settings, "rate_limit_query_per_min", 1)
    h = auth(api_client, "rl_off")
    for _ in range(3):
        r = api_client.post("/query", json={"question": "yarn perplexity"}, headers=h)
        assert r.status_code == 200


def test_rate_limit_metric_incremented(monkeypatch, api_client, auth):
    from core.obs.metrics import RATE_LIMIT_REJECTED

    monkeypatch.setattr(settings, "rate_limit_query_per_min", 1)
    h = auth(api_client, "rl_metric")
    api_client.post("/query", json={"question": "yarn perplexity"}, headers=h)
    before = RATE_LIMIT_REJECTED.labels(route="/query")._value.get()
    r = api_client.post("/query", json={"question": "yarn perplexity"}, headers=h)
    assert r.status_code == 429
    assert RATE_LIMIT_REJECTED.labels(route="/query")._value.get() == before + 1


def test_rate_limit_does_not_replace_billing_quota(monkeypatch, api_client, auth):
    """额度用完仍是 billing 的 429 文案，而不是限流文案。"""
    from apps.api import deps
    from core.billing.plans import ACTION_QUERY

    monkeypatch.setattr(settings, "rate_limit_query_per_min", 100)
    h = auth(api_client, "rl_quota")
    # 免费套餐当日问答额度是 20 次：直接按 token 里的 user id 记满
    from core.auth.jwt import decode_token

    uid = decode_token(h["Authorization"].split(" ", 1)[1])
    b = deps.get_billing()

    async def _fill():
        for _ in range(20):
            await b.record(uid, ACTION_QUERY)

    asyncio.run(_fill())
    r = api_client.post("/query", json={"question": "yarn perplexity"}, headers=h)
    assert r.status_code == 429
    assert "额度" in r.json()["detail"] or "配额" in r.json()["detail"]
    assert "频繁" not in r.json()["detail"]


# ---- 向量缓存 TTL ----


def _capture_embedder_ttl(monkeypatch):
    """调 real._embedder()，返回传给 CachedEmbedder 的 ttl_seconds。"""
    from core.adapters import real

    captured: dict = {}

    def _factory(*a, **kw):
        captured.update(kw)
        return object()

    monkeypatch.setattr("core.adapters.cached_embedder.CachedEmbedder", _factory)
    real._embedder()
    return captured.get("ttl_seconds", "missing")


def test_embedder_cache_ttl_from_settings(monkeypatch):
    monkeypatch.setattr(settings, "cache_enabled", True)
    monkeypatch.setattr(settings, "embed_cache_ttl_days", 7)
    assert _capture_embedder_ttl(monkeypatch) == 7 * 86400


def test_embedder_cache_ttl_zero_means_none(monkeypatch):
    monkeypatch.setattr(settings, "cache_enabled", True)
    monkeypatch.setattr(settings, "embed_cache_ttl_days", 0)
    assert _capture_embedder_ttl(monkeypatch) is None


async def test_cached_embedder_passes_ttl_to_cache():
    from core.adapters.cached_embedder import CachedEmbedder
    from core.adapters.fakes import FakeEmbedder

    class _Recorder:
        def __init__(self) -> None:
            self.ttls: list = []

        async def get(self, key):
            return None

        async def set(self, key, value, *, ttl_seconds=None):
            self.ttls.append(ttl_seconds)

        async def delete(self, key):
            pass

    rec = _Recorder()
    emb = CachedEmbedder(FakeEmbedder(), rec, ttl_seconds=604800)
    await emb.embed(["hello"])
    assert rec.ttls == [604800]

    rec2 = _Recorder()
    emb2 = CachedEmbedder(FakeEmbedder(), rec2, ttl_seconds=None)
    await emb2.embed(["hello"])
    assert rec2.ttls == [None]


async def test_decision_dataclass_shape():
    d = RateLimitDecision(True, 3, 0)
    assert d.allowed and d.remaining == 3 and d.retry_after == 0
