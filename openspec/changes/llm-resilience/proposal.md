# Proposal: llm-resilience

## Why

`core/adapters/litellm_client.py` 调用 `litellm.acompletion` 时没有设置任何超时，也没有对 429 / 5xx / 超时做重试；`fallbacks` 参数虽然有，但从未被传入。生产环境里模型网关（airouter / DeepSeek / SiliconFlow 等）偶发抖动时，`/query` 占位调用直接抛异常返回 500，`/structured`（问题理解、判官、研究计划）同样失败；流式回答生成到一半出错时连接直接断开，前端只看到通用的 "Internal Server Error"。结果是一次上游抖动就变成用户可见的失败。

## What Changes

- `core/adapters/litellm_client.py`：
  - `complete` / `structured` / `stream` 统一加超时（单次调用超时 `timeout`，流式另加首 token 超时 `stream_first_token_timeout`）；
  - 对 429、5xx 与超时做指数退避重试（次数可配，默认 3 次，指数退避基数可配）；
  - 接入 `fallbacks`：主模型重试耗尽后按 `tier` 降级（`opus → haiku`、`deepseek → haiku`），每次降级与每次重试记入 Prometheus 指标；
  - 是否降级在当前请求的 trace / Langfuse 中可见。
- `core/obs/metrics.py`：新增 `LLM_RETRIES`（按 `model`、`reason` 标签）与 `LLM_FALLBACKS`（按 `from_model`、`to_model` 标签）两个计数器。
- `core/adapters/multi_llm.py` + `core/llm/catalog.py`：为多网关模型计算降级映射（同协议、同网关之外的备用档，优先 `haiku`，没有则 `deepseek`），传给每个 `LiteLLMClient`；不支持的模型保持空映射。
- `core/config.py`：新增 `llm_timeout`、`llm_max_retries`、`llm_retry_backoff`、`llm_stream_first_token_timeout` 配置项（环境变量 `SL_LLM_TIMEOUT` 等，有默认值）。
- `core/qa.py`：流式生成在异常时不再让 `EventSourceResponse` 连接崩溃，而是产出 `{"event": "error", "data": {...}}` 事件并结束；`/query` 路由同步转发该事件。
- 前端 `apps/web/lib/api.ts` 的 `askQuestion` 与 `apps/web/components/chat/message.tsx`：收到 `event: error` 时把消息标记为错误并展示可读原因（如“模型服务暂时不可用，请稍后重试”），不显示原始堆栈。

## Capabilities

### New Capabilities

- `llm/resilience`：LLM 调用的超时、重试、按档位降级与流式错误事件，对外表现为“上游抖动时请求不 500、流式连接不中断、降级与重试可观测”。

### Modified Capabilities

（无）

## Impact

- 修改：`core/adapters/litellm_client.py`、`core/adapters/multi_llm.py`、`core/llm/catalog.py`、`core/config.py`、`core/obs/metrics.py`、`core/qa.py`、`apps/api/routers/query.py`、`apps/web/lib/api.ts`、`apps/web/components/chat/message.tsx`。
- 新增测试：`tests/test_llm_resilience.py`（fake 掉 `litellm.acompletion`，不访问网络）；不需要改 `eval/configs/final.yaml`（不改变线上默认检索行为）。
- 兼容性：`fakes.FakeLLM` 与既有调用方签名不变；重试/超时默认值对正常调用无感（成功路径不加额外等待）。
