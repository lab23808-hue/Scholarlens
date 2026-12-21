# Design: rate-limit-and-cache-ttl（T3）

## 背景与约束

- 六边形架构：`core/cache/rate_limit.py` 属于 core 层（领域服务/端口实现），不导入任何 adapter；API 层通过 `apps/api/deps.py` 取得限流器实例。
- 现有缓存是 `core/cache/ports.py` 的 `Cache` Protocol（`get/set/delete`），Redis 实现 `RedisCache`（namespace 前缀 `sl:`），内存实现 `InMemoryCache`。限流器直接基于 Redis 客户端实现，不走 `Cache` 接口（需要 INCR/EXPIRE 原子命令与剩余 TTL）。
- 限流阈值是配置项，见 `core/config.py`（`env_prefix="SL_"`）。

## D1 限流算法：固定窗口（INCR + EXPIRE）

- key：`sl:rl:{route}:{user_id}:{window_index}`，`window_index = int(now // window_seconds)`。固定窗口按自然窗口分桶，实现只需两条命令：
  1. `INCR key`（首次调用返回 1 时 `EXPIRE key window_seconds` 兜底，避免 INCR 与 EXPIRE 之间进程崩溃留下永不过期的 key）
  2. `TTL key`：超限时用 `ttl` 作为 `Retry-After`（若 `ttl<0` 退回 `window_seconds`）
- 原子性：`INCR` 本身原子；窗口 key 带 `window_index`，跨窗口自然换新 key，无需清理。`EXPIRE` 失败（例如极小概率的 key 刚创建即过期）不影响正确性，因为下个窗口 key 不同。
- 为什么不用令牌桶/滑动窗口：需求是“每分钟 N 次”的硬上限 + 可测试；固定窗口在窗口边界允许最多 2N 的瞬时突发，对“防脚本刷接口”足够，且实现 20 行内可审查。若以后需要平滑限流再升级为滑动窗口（另开 change）。
- 为什么不用 slowapi：会引入依赖且中间件按 IP/全局，不符合“按 user_id（JWT sub）+ 路由”的要求；现有的 `get_user` 依赖已经解析好了用户。
- `Retry-After`：`max(1, int(ttl))` 秒。

## D2 限流器接口与回退

```python
# core/cache/rate_limit.py
@dataclass(frozen=True)
class RateLimitDecision:
    allowed: bool
    remaining: int        # 本窗口剩余可用次数（>=0）
    retry_after: int      # 被拒时建议等待秒数；允许时为 0

class RateLimiter(Protocol):
    async def hit(self, key: str, limit: int, window_seconds: int) -> RateLimitDecision: ...

class RedisRateLimiter: ...
class InMemoryRateLimiter: ...   # 单进程：dict[key] -> (count, expire_at)；测试与无 Redis 回退
```

- 选择：`settings.rate_limit_enabled` 为真时启用限流；实现按部署模式选——`settings.use_db=true`（compose/生产，带 Redis 服务）用 `RedisRateLimiter(settings.redis_url)`，`use_db=false`（本地/测试）用 `InMemoryRateLimiter`，与 `_build_stores` 用同一开关。在 `apps/api/deps.py` 的 `get_rate_limiter()`（`@lru_cache`）里构造。
- Redis 连接失败时（`redis.exceptions.ConnectionError`）**降级为放行**（限流器内部捕获），API 层不记日志（`hit` 不区分原因），与 LLM 弹性的“降级不阻断”一致。
- 路由/动作到阈值的映射放在 `apps/api/deps.py` 的一个函数 `check_rate_limit(user, route)`，由 query/research 路由调用：
  - `/query` → `settings.rate_limit_query_per_min`
  - `/research`、`/research/plan`、`/research/resume` → `settings.rate_limit_research_per_min`

## D3 在路由里的位置

- `/query`：在 `billing.check_model` / `check_quota` **之前**检查限流（限流先挡住高频脚本，避免每次打到 billing 存储）；被拒时 `raise HTTPException(429, "请求过于频繁，请稍后再试", headers={"Retry-After": str(retry_after)})`。
- `/research`、`/research/plan`、`/research/resume` 同样处理。
- 不改 `EventSourceResponse` 的流内逻辑；限流在建立 SSE 之前返回，前端 `describeError` 会把 429 显示为额度/权限提示（现有行为，不改前端）。

## D4 向量缓存 TTL

- `core/config.py` 增加 `embed_cache_ttl_days: int = 7`。
- `core/adapters/real.py::_embedder()`：
  ```python
  ttl = settings.embed_cache_ttl_days * 86400 if settings.embed_cache_ttl_days > 0 else None
  return CachedEmbedder(base, RedisCache(), model_tag=settings.embedding_model, ttl_seconds=ttl)
  ```
- `CachedEmbedder` 的 `ttl_seconds=None` 已经走 `RedisCache.set(..., ex=None)`（不过期），无需改 `CachedEmbedder` 本身；只加测试验证传入值。
- 注意 `RedisCache` 现有 `set` 签名已支持 `ttl_seconds`，没有需要迁移的旧 key（旧 key 不带 TTL，会在后续写入时被 `EXPIRE` 覆盖吗？不会——`EXPIRE` 只在 key 不存在时 `INCR` 返回 1 才设置；对缓存的旧 key，下次 `set` 会带 `ex` 覆盖并立即获得 TTL。所以不需要清理脚本）。

## D5 指标

- `core/obs/metrics.py` 增加 `RATE_LIMIT_REJECTED = Counter("scholarlens_rate_limit_rejected_total", "被限流拒绝的请求数", ["route"])` 与 `record_rate_limit_rejected(route)`。由 API 层在被拒时调用（core 的限流器不依赖 metrics，保持纯函数/可单测）。

## 测试计划

- `tests/test_rate_limit.py`：
  - `InMemoryRateLimiter`：N 次允许、N+1 次拒绝且 `retry_after>0`、窗口过期后恢复、不同 key 独立。
  - `RedisRateLimiter` 用 fake redis 客户端（`incr/expire/ttl` 简单桩）验证调用序列与 `Retry-After` 计算；Redis 抛连接错误时 `hit` 返回 allowed（降级放行）。
  - API 级：`TestClient` 在 `SL_RATE_LIMIT_QUERY_PER_MIN=2` 下连发 3 次 `/query`，第 3 次 429 且 `Retry-After` 头存在；限流关闭时行为不变；billing 配额与限流互不替代（额度为 0 时仍返回 billing 的 429 文案）。
- `tests/test_cache.py`：`_embedder()` 在 `cache_enabled=true` 且 `embed_cache_ttl_days=7` 时构造的 `CachedEmbedder._ttl == 604800`；`0` 时为 None；`CachedEmbedder` 写入时把 ttl 透传给 cache（用记录型 Cache 桩）。
- `tests/test_metrics.py` 或 `test_rate_limit.py`：被拒后 `RATE_LIMIT_REJECTED` 计数 +1。

## 迁移与回滚

- 纯新增配置项 + 新增模块 + 3 处接线；回滚 = 还原 `apps/api/routers/*.py`、`core/adapters/real.py`、`core/config.py`、`core/obs/metrics.py` 并删除新文件。
- 部署：只改 api 代码，重建 api 镜像即可（web/worker 不需要重建；worker 也不受影响）。
- 注意：`SL_RATE_LIMIT_*` 默认值在 compose 的 `x-backend-env` 没有显式设置，走代码默认（启用、10/3 次每分钟）；在 `deploy/.env.compose.example` 提供注释项。

## Risks / Trade-offs

- [固定窗口边界突发] → 文档说明；验收只要求 N+1 次 429。
- [多 worker 时内存回退不共享] → 默认走 Redis；生产 compose 已带 Redis 服务。内存回退仅用于无 Redis 的本地/单进程与测试。
- [Redis 故障时限流失效] → 选择降级放行（可用性优先），debug 日志留痕；如需“故障时拒绝”可后续加配置。
- [billing 与限流都返回 429] → 二者错误文案不同：billing 的文案是“额度已用完”（`QuotaExceeded`），限流文案是“请求过于频繁，请稍后再试”；前端 `describeError` 对 429 都显示“额度或权限不足”标题，但正文是 message，可区分。不改前端。
