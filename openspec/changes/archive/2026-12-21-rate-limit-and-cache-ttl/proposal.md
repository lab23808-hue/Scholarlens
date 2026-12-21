# Proposal: rate-limit-and-cache-ttl（T3）

## Why

1. **单账号可以无限刷接口**：`/query`、`/research` 目前只有套餐配额（按天/月的次数上限，见 `core/billing/service.py`），在一个窗口内没有频率限制。单个账号（或脚本）可以在几秒内连发几十次 `/query`，每次都会调 LLM 与检索，拖垮上游额度、打满并发；免费套餐一天 20 次问答也是一口气就能刷完，其他用户/演示会被挤掉。
2. **向量缓存永不过期**：`SL_CACHE_ENABLED=true` 时 `core/adapters/real.py` 用 `CachedEmbedder(base, RedisCache(), model_tag=settings.embedding_model)` 包了一层，但没有传 `ttl_seconds`，`RedisCache.set(..., ex=None)` 写入的 key 永不过期。结果是：
   - 换了 embedding 模型（或模型升级），同名的 `emb:<model>:<hash>` key 仍然命中旧向量，检索结果悄悄变差；
   - 重复文本的 key 只增不减，Redis 内存一直涨。
   （注：key 里带了模型名，换 `SL_EMBEDDING_MODEL` 本身不会撞 key；问题在于同模型升级/更换服务端的向量版本时 key 不变，以及无界增长。）

## What Changes

- 新增 `core/cache/rate_limit.py`：纯 Redis 固定窗口限流器（`INCR` + `EXPIRE`，不引新依赖），按 `user_id + 路由/动作` 计 key；超限返回剩余等待秒数。附 `InMemoryRateLimiter` 作为无 Redis 时的回退（单进程/测试）——与 `Cache` 的 Redis/内存实现同构。
- 配置：`SL_RATE_LIMIT_ENABLED`（默认 true）、`SL_RATE_LIMIT_QUERY_PER_MIN`（默认 10）、`SL_RATE_LIMIT_RESEARCH_PER_MIN`（默认 3）、`SL_RATE_LIMIT_WINDOW_SECONDS`（默认 60）、`SL_EMBED_CACHE_TTL_DAYS`（默认 7）。
- `apps/api`：`/query` 与 `/research`（含 `/research/plan`、`/research/resume`）在 billing 检查之前调用限流；超限返回 **429** 并带 `Retry-After` 响应头。限流只管“频率”，不替代 billing 的“额度”；两者互不影响（配额用完仍是 billing 的 429）。
- `core/adapters/real.py`：构造 `CachedEmbedder` 时传 `ttl_seconds=SL_EMBED_CACHE_TTL_DAYS * 86400`（配置为 0 表示不过期，用于回滚/兼容）。
- `.env.example`、`.env` 注释、`deploy/docker-compose.yml`（x-backend-env 里给出默认值注释）同步说明。
- 指标：`scholarlens_rate_limit_rejected_total{route}` 计数被拒绝的请求，`/metrics` 可见。

## Out of Scope

- 不引入 slowapi / 新依赖；不改 billing 套餐配额语义；不做分布式令牌桶（固定窗口已满足“N 次/分钟”的验收）。
- 不改前端；前端现有 `describeError` 已能把 429 显示成额度/权限提示（见 `apps/web/lib/api.ts`）。
- 不处理 `/ingest/upload` 的限流（按页计费的配额已有；如需另开 change）。

## Acceptance

1. 脚本对 `/query` 每分钟限 10：连发第 11 次返回 429，响应头 `Retry-After` 为正整数秒；`/metrics` 中 `scholarlens_rate_limit_rejected_total{route="/query"}` 有增量。
2. Redis 中 `TTL` 对 `sl:emb:*` key 有正数（约 7 天），到期自动消失。
3. 正常请求次数内不受影响；billing 配额行为不变（现有 `tests/test_billing.py`、`tests/test_api.py` 全绿）。
