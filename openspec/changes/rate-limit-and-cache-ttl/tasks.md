# Tasks: rate-limit-and-cache-ttl

## 1. 配置与指标

- [x] 1.1 `core/config.py` 增加 `rate_limit_enabled: bool = True`、`rate_limit_query_per_min: int = 10`、`rate_limit_research_per_min: int = 3`、`rate_limit_window_seconds: int = 60`、`embed_cache_ttl_days: int = 7`；`.env.example` 与 `deploy/.env.compose.example` 补注释
- [x] 1.2 `core/obs/metrics.py` 增加 `RATE_LIMIT_REJECTED`（label `route`）与 `record_rate_limit_rejected(route)`

## 2. 限流器（core）

- [x] 2.1 新增 `core/cache/rate_limit.py`：`RateLimitDecision`、`RateLimiter` Protocol、`InMemoryRateLimiter`（按 key 记 `(count, expire_at)`，支持窗口过期与 `retry_after` 计算）
- [x] 2.2 `RedisRateLimiter`：key 为 `sl:rl:{route}:{user}:{window_index}`，`INCR` + 首次 `EXPIRE` + `TTL` 求 `retry_after`；Redis 连接异常时降级放行（不抛错）
- [x] 2.3 单测 `tests/test_rate_limit.py`：内存限流 N 次允许 / N+1 拒绝且 `retry_after>0` / 窗口过期恢复 / 不同 key 独立 / Redis 桩的调用序列与 `Retry-After` / Redis 异常降级放行

## 3. API 接线

- [x] 3.1 `apps/api/deps.py` 增加 `get_rate_limiter()`（`@lru_cache`，按配置选 Redis 或内存）与 `enforce_rate_limit(user, route)`：超限 `HTTPException(429, "请求过于频繁，请稍后再试", headers={"Retry-After": ...})` 并调用 `record_rate_limit_rejected(route)`
- [x] 3.2 `apps/api/routers/query.py`：在 `billing.check_model/check_quota` 之前调用 `enforce_rate_limit(user, "/query")`
- [x] 3.3 `apps/api/routers/research.py`：`/research`、`/research/plan`、`/research/resume` 入口调用 `enforce_rate_limit(user, route)`（阈值取 `rate_limit_research_per_min`）
- [x] 3.4 API 级单测：`TestClient` 下把阈值设为 2，连发 3 次 `/query` 第 3 次 429 且带 `Retry-After`；`rate_limit_enabled=false` 时不限流；billing 额度不足时仍是 billing 的 429 文案（两者互不替代）

## 4. 向量缓存 TTL

- [x] 4.1 `core/adapters/real.py::_embedder()`：`CachedEmbedder(..., ttl_seconds=embed_cache_ttl_days * 86400 if >0 else None)`
- [x] 4.2 单测（实际放在 `tests/test_rate_limit.py`）：`embed_cache_ttl_days=7` → 传入 `CachedEmbedder(ttl_seconds=604800)`；`=0` → `None`；`CachedEmbedder` 写入把 `ttl_seconds` 透传给缓存（记录型 Cache 桩）

## 5. 回归与实测

- [x] 5.1 `SL_USE_DB=false SL_USE_REAL_ADAPTERS=0 uv run pytest -q` 全绿；`uv run ruff check core apps eval tests` 与 `uv run mypy core` 零报错
- [x] 5.2 重建 api 镜像实测：在 compose 环境里把 `SL_RATE_LIMIT_QUERY_PER_MIN` 临时设为 2（或直接用默认 10 连发 11 次），脚本连发 `/query`，第 N+1 次返回 429 且响应头有 `Retry-After`，`/metrics` 中 `scholarlens_rate_limit_rejected_total{route="/query"}` 有计数；`redis-cli --scan --pattern 'sl:emb:*'` 取一个 key 查 `TTL` 为正数（约 7 天）；正常问答不受影响

实测记录（2026-12-21，compose 环境 `SL_USE_DB=true` → RedisRateLimiter）：
- 并发 12 次 `/query`（新账号，默认 `SL_RATE_LIMIT_QUERY_PER_MIN=10`）：10 次 200、2 次 429，429 响应头 `retry-after: 60`，body `{"detail":"请求过于频繁，请稍后再试"}`；`/metrics` `scholarlens_rate_limit_rejected_total{route="/query"}` 递增
- 套餐配额与限流互不替代：旧账号日额度用完后 `/query` 返回 billing 的 429 `{"detail":"已达当日配额上限（query: 20）"}`，未带 `Retry-After`；继续发到频率超限后才返回限流 429
- Redis：`sl:rl:/query:<uid>:<window>` key 的 `TTL` 约 17s（窗口 60s 的剩余）；新写入的 `sl:emb:*` key `TTL` 约 604704s（≈7 天）；改动前的 323 个旧 key 仍为 -1，下次重写时获得 TTL
- 全量 `SL_USE_DB=false SL_USE_REAL_ADAPTERS=0 uv run pytest -q`：317 passed（新增 16 例）；ruff、mypy 零报错
