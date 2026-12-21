"""按用户 + 路由的固定窗口限流器（T3）。

- `RedisRateLimiter`：纯 Redis 命令（INCR + EXPIRE + TTL），不引新依赖；
- `InMemoryRateLimiter`：单进程回退/测试用。

key 形如 `sl:rl:{route}:{user_id}:{window_index}`，跨窗口自然换新 key。
Redis 连接异常时降级放行（可用性优先），由 API 层记日志。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class RateLimitDecision:
    allowed: bool
    remaining: int  # 本窗口剩余可用次数（>=0）
    retry_after: int  # 被拒时建议等待秒数；允许时为 0


@runtime_checkable
class RateLimiter(Protocol):
    async def hit(self, key: str, limit: int, window_seconds: int) -> RateLimitDecision: ...


class InMemoryRateLimiter:
    """单进程固定窗口：dict[key] -> (窗口起点, 计数)。"""

    def __init__(self, clock: Any = time.time) -> None:
        self._clock = clock
        self._store: dict[str, tuple[int, int]] = {}

    async def hit(self, key: str, limit: int, window_seconds: int) -> RateLimitDecision:
        now = float(self._clock())
        window = max(1, int(window_seconds))
        start = int(now // window) * window
        cur_start, count = self._store.get(key, (start, 0))
        if cur_start != start:
            count = 0
            cur_start = start
        count += 1
        self._store[key] = (cur_start, count)
        if count > limit:
            retry_after = max(1, int(cur_start + window - now + 0.999))
            return RateLimitDecision(False, 0, retry_after)
        return RateLimitDecision(True, max(0, limit - count), 0)


class RedisRateLimiter:
    def __init__(self, url: str, *, namespace: str = "sl", client: Any = None) -> None:
        self._url = url
        self._ns = namespace
        self._client = client

    def _ensure(self) -> Any:
        if self._client is None:
            import redis.asyncio as redis

            self._client = redis.from_url(self._url, decode_responses=True)
        return self._client

    def _key(self, key: str, window_index: int) -> str:
        return f"{self._ns}:rl:{key}:{window_index}"

    async def hit(self, key: str, limit: int, window_seconds: int) -> RateLimitDecision:
        window = max(1, int(window_seconds))
        now = time.time()
        window_index = int(now // window)
        k = self._key(key, window_index)
        try:
            c = self._ensure()
            count = int(await c.incr(k))
            if count == 1:
                await c.expire(k, window)
            if count > limit:
                ttl = int(await c.ttl(k))
                fallback = window_index * window + window - now
                retry_after = ttl if ttl > 0 else max(1, int(fallback + 0.999))
                return RateLimitDecision(False, 0, max(1, retry_after))
            return RateLimitDecision(True, max(0, limit - count), 0)
        except Exception:
            # Redis 不可用：降级放行，不阻断业务（设计 D2）
            return RateLimitDecision(True, limit, 0)
