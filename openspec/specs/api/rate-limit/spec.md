# api/rate-limit Specification

## Purpose

保护 ScholarLens 的模型额度与 Redis 内存：按用户 + 路由对问答/研究接口做频率限制（超限 429 并告知等待时间），并给向量缓存一个明确的过期时间，避免旧向量长期命中与 key 无界增长。

## Requirements

### Requirement: 按用户与路由的频率限制
系统 SHALL 在 `/query` 与 `/research`（含 `/research/plan`、`/research/resume`）入口按“用户 id + 路由”做固定窗口限流（窗口默认 60 秒），阈值由配置决定：`SL_RATE_LIMIT_QUERY_PER_MIN`（默认 10）、`SL_RATE_LIMIT_RESEARCH_PER_MIN`（默认 3）、`SL_RATE_LIMIT_WINDOW_SECONDS`（默认 60）。限流启用时（`SL_RATE_LIMIT_ENABLED=true`，默认），窗口内超过阈值的请求 MUST 返回 HTTP 429，并带 `Retry-After` 响应头（正整数秒，表示距离窗口重置的等待时间）；未超限的请求 SHALL 正常进入 billing 检查与业务处理。

#### Scenario: 超过阈值返回 429 与 Retry-After
- **WHEN** 同一用户在 60 秒窗口内对 `/query` 发出第 `N+1` 次请求（`N = SL_RATE_LIMIT_QUERY_PER_MIN`）
- **THEN** 响应状态为 429，响应体包含可读提示，响应头 `Retry-After` 为正整数秒，且请求不会进入 LLM 调用

#### Scenario: 窗口内未超限不受影响
- **WHEN** 同一用户在同一窗口内发出的请求数 ≤ N
- **THEN** 每个请求都按原有逻辑处理（200 或 billing 的 429/403），限流器不改变响应

#### Scenario: 不同用户互不影响
- **WHEN** 用户 A 已达到限流阈值，用户 B 在同一窗口内第一次请求
- **THEN** 用户 B 的请求正常处理，不被 A 的计数影响

#### Scenario: 窗口过期后恢复
- **WHEN** 窗口时间过去后同一用户再次请求
- **THEN** 计数重新开始，请求正常处理

#### Scenario: 禁用限流
- **WHEN** `SL_RATE_LIMIT_ENABLED=false`
- **THEN** 不检查限流，行为与改动前一致

#### Scenario: 与套餐配额互不替代
- **WHEN** 请求频率未超限但套餐额度已用完
- **THEN** 仍由 billing 返回 429（配额提示），限流器不改写该响应；反之额度充足但频率超限时返回限流 429

### Requirement: 限流拒绝可观测
每次因限流被拒绝的请求 SHALL 使 Prometheus 计数器 `scholarlens_rate_limit_rejected_total{route}` 加 1，`route` 取路由名（`/query`、`/research`、`/research/plan`、`/research/resume`）。

#### Scenario: 指标可抓取
- **WHEN** 触发一次 `/query` 限流拒绝
- **THEN** `GET /metrics` 中 `scholarlens_rate_limit_rejected_total{route="/query"}` 的值增加 1

### Requirement: 向量缓存条目有明确过期时间
启用缓存（`SL_CACHE_ENABLED=true`）时，`CachedEmbedder` 写入的每条向量缓存 SHALL 带 TTL，取值为 `SL_EMBED_CACHE_TTL_DAYS` 天（默认 7 天，配置 0 表示不过期以兼容回滚）；Redis 中对应 key（`sl:emb:<model>:<hash>`）的 `TTL` 命令 SHALL 返回正数（配置为 0 时返回 -1）。

#### Scenario: 写入的缓存 key 带 TTL
- **WHEN** `CachedEmbedder` 在 `SL_EMBED_CACHE_TTL_DAYS=7` 下写入一条新向量
- **THEN** 缓存写入调用带上 `ttl_seconds=604800`，Redis 中该 key 的 `TTL` 在 0 与 604800 之间

#### Scenario: 缓存过期后重新计算
- **WHEN** 一条向量缓存超过 TTL
- **THEN** 再次遇到同一文本时缓存未命中，重新调用底层 Embedder 并回写

#### Scenario: 配置为 0 时不过期
- **WHEN** `SL_EMBED_CACHE_TTL_DAYS=0`
- **THEN** 缓存写入不带过期时间（`ttl_seconds=None`），与改动前行为一致
