# Design: llm-resilience

## Context

- 生产走 `core/adapters/real.py:build_real_container()`：`llm = MultiGatewayLLM(catalog, default_id=cheap_id)`，内部为目录里每个模型各建一个 `LiteLLMClient`；`MultiGatewayLLM.complete/stream/structured` 只是按模型 id 转发。
- `LiteLLMClient`（`core/adapters/litellm_client.py`）目前：`complete`/`structured` 调 `litellm.acompletion`，`stream` 调 `acompletion(stream=True)`；`fallbacks=self._fallbacks or None` 只出现在 `complete` 里且 `MultiGatewayLLM` 从未传 `fallbacks`；无 timeout、无重试。`structured` 没有 fallbacks 参数。
- `litellm` 异常体系：`litellm.exceptions.RateLimitError`(429)、`Timeout`、`APIConnectionError`、`ServiceUnavailableError`(503)、`InternalServerError`(5xx)、`BadRequestError`(400)、`UnsupportedParamsError`；实际错误对象带 `.status_code`。测试里不联网，用 monkeypatch `litellm.acompletion` 构造异常。
- 指标在 `core/obs/metrics.py`（Prometheus Counter，`record_llm` 已被 `LiteLLMClient._meter` 调用）；Langfuse 封装 `core/obs/langfuse.py` 的 `obs.generation(...)` 上下文管理器 `sink(content, pt, ct)`，当前无 metadata 参数。
- `QAService.stream`（`core/qa.py`）直接 `async for tok in self._llm.stream(...)`，异常会冒泡到 `apps/api/routers/query.py` 的 `gen()`，导致 `EventSourceResponse` 连接被掐断、Starlette 记录异常。前端 `apps/web/lib/api.ts:askQuestion` 只处理 `token`/`done` 两种事件；`lib/chat.ts:runQA` 的 catch 会把异常转成 `describeError` 的通用文案。
- `core/config.py` 的 `Settings` 已有很多 `SL_` 字段；超时相关已有 `contextual_timeout`、`retrieval_path_timeout` 的先例。

## Goals / Non-Goals

**Goals:**
- 适配器层统一封装“带超时的调用 + 有限重试 + 一轮降级”，`complete`/`stream`/`structured` 共用同一套策略。
- 不需要真实网络即可单测：把等待函数、sleep 注入/可 patch。
- 不改 `LLMClient` 端口签名；不改 `FakeLLM`；不把重试逻辑放进业务层（`core/qa.py` 只多一个 try/except 产出 error 事件）。

**Non-Goals:**
- 不做熔断器/半开状态（半个月内不需要，简单重试+降级足够）。
- 不做流式“已输出 token 后重试并拼接”（从已输出位置续写不可靠；生成中失败直接降级/报错，由用户重试）。
- 不接入第三方 resilient 库（tenacity 等），用 `asyncio` 实现即可。
- 不改评测用的 `eval/` 代码与 `final.yaml`。

## Decisions

### D1 降级映射放在 `MultiGatewayLLM` 一侧（用 catalog 计算），`LiteLLMClient` 只接收 `fallback_model` 名称

- `MultiGatewayLLM` 已有完整目录，能判断可用模型；为每个主模型算一个降级目标并构造一个对应的 `LiteLLMClient`（同一个 provider/base/key 的档位）。
- `LiteLLMClient` 新增构造参数 `fallback: LiteLLMClient | None = None`（或 `fallback_model` + 复用自身网关配置），在重试耗尽后调用一次 `fallback._call_once(...)`。
- 映射规则：`opus → haiku`（若 `haiku` 在目录且不等于自己）、`deepseek → haiku`、`haiku → None`（最便宜档不再降级）。这是按“档位”降级而不是跨供应商乱跳，避免 429 时把请求甩到另一家 429 的网关。
- 备选：用 litellm 原生 `fallbacks=[...]` 参数。放弃原因：它只接受底层模型名字符串、且依赖 litellm 的 Router 内部重试语义；自建更透明、便于计入 `LLM_FALLBACKS` 指标与测试（此参数继续保留为未使用，不做删改以免影响既有测试 `tests/test_new_adapters.py` 的构造签名）。

### D2 重试策略：可重试分类 + 指数退避 + 注入 sleep

- 可重试：异常带 `status_code` 为 429/5xx，或异常类型为 `litellm.Timeout` / `APIConnectionError` / `asyncio.TimeoutError` / `TimeoutError`。
- 不可重试：400/401/403/404/422 等 4xx，`UnsupportedParamsError` 走原有“去 temperature 重试一次”逻辑（不计入通用重试）。
- 退避：`sleep(min(backoff * 2**attempt, 8))`，`attempt` 从 0 开始；测试通过 monkeypatch `asyncio.sleep` 跳过等待。
- 超时：`litellm.acompletion(..., timeout=self._timeout)`（litellm 原生支持）；`stream` 另用 `asyncio.wait_for` 包一层“拿首个 chunk”，首 token 超时后 `aclose()` 底层流再按重试处理。
- 配置项加在 `core/config.py`：`llm_timeout: float = 60.0`、`llm_stream_first_token_timeout: float = 30.0`、`llm_max_retries: int = 3`、`llm_retry_backoff: float = 0.5`。测试用构造参数或 monkeypatch `settings` 覆盖。

### D3 流式生成中的失败处理：`QAService.stream` 捕获异常并产出 error 事件

- 生成循环包在 `try/except Exception as e` 里：已经 yield 的 token 不回收；捕获后 yield `{"event": "error", "data": {"message": 可读文案, "code": classify(e)}}` 并 `return`（不再产出 `done`）。只对 `LLMError` 类给用户可读文案，其它意外异常仍给通用文案。
- 适配器层的 `stream` 自身做“重试/降级仅限首 token 之前”；一旦已经开始产出 token，后续失败不再重试，直接抛给上层走 error 事件。
- `/query` 路由的 `gen()` 不需要改动：它把 `ev["event"]` 与 json 化的 data 原样转发，error 事件自动透传。
- 前端：`lib/api.ts:askQuestion` 增加 `onError` 回调（`ev.event === "error"` 时解析 data 并调用）；`lib/chat.ts:runQA` 收到 onError 时 `patchMessage(..., { status: "error", error: msg })` 并 `finished = true`（避免又触发“没有收到回答”的兜底）；`components/chat/message.tsx` 已有 `status === "error"` 的渲染，补充可读文案即可。

### D4 指标与可观测

- `core/obs/metrics.py` 新增：`LLM_RETRIES = Counter("scholarlens_llm_retries_total", "LLM 调用重试次数", ["model", "reason"])`、`LLM_FALLBACKS = Counter("scholarlens_llm_fallbacks_total", "LLM 降级次数", ["from_model", "to_model"])`。
- `reason` 取值：`rate_limit`(429)、`server_error`(5xx)、`timeout`、`connection`。
- Langfuse：`obs.generation` 若支持 metadata 则在降级时写 `{"degraded": true, "fallback_model": "..."}`；不支持就只在 debug 日志里记一行（不阻塞）。

## Risks / Trade-offs

- [重试会增加尾延迟] → 只在可重试错误上等待；默认退避 0.5/1/2 秒，总上限约 3.5 秒 + 每次调用超时；正常请求零开销。
- [降级模型能力弱，可能产出质量较低的答案] → 降级只在主模型完全失败时发生，保留原请求的其他参数；在 trace/done 事件中附 `degraded` 字段以便前端/日志可见（不强求前端 UI 展示）。
- [流式首 token 超时后再次调用可能造成重复计费] → 只在零输出时重试；已有输出的情况不重试。
- [测试中 monkeypatch `litellm.acompletion` 需要构造类似响应对象] → 统一用一个小的测试 helper，覆盖成功/429/503/超时/降级/不重试五类路径。
- [`stream` 的 `asyncio.wait_for` 在 Python 3.12 对异步生成器不能直接包裹] → 用 `anext(gen)` 包在 `wait_for` 里取首块，后续正常 `async for`。

## Migration Plan

纯适配器层增强，默认参数即生效；回滚 = 还原 `litellm_client.py`、`multi_llm.py`、`metrics.py` 与前端两文件。部署需重建 api/worker/web 镜像（`docker compose ... up -d --build api worker web`）。

## Open Questions

（无）
