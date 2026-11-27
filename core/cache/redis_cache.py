"""Redis 缓存（redis.asyncio）。实现 core.cache.ports.Cache。"""

from __future__ import annotations

from typing import Any

from core.config import settings


class RedisCache:
    def __init__(self, url: str | None = None, *, namespace: str = "sl") -> None:
        self._url = url or settings.redis_url
        self._ns = namespace
        self._client: Any = None

    def _key(self, key: str) -> str:
        return f"{self._ns}:{key}"

    def _ensure(self) -> Any:
        if self._client is None:
            import redis.asyncio as redis

            self._client = redis.from_url(self._url, decode_responses=True)
        return self._client

    async def get(self, key: str) -> str | None:
        value = await self._ensure().get(self._key(key))
        return None if value is None else str(value)

    async def set(self, key: str, value: str, *, ttl_seconds: int | None = None) -> None:
        await self._ensure().set(self._key(key), value, ex=ttl_seconds)

    async def delete(self, key: str) -> None:
        await self._ensure().delete(self._key(key))
