# Tasks: llm-resilience

## 1. 配置与指标

- [x] 1.1 `core/config.py` 增加 `llm_timeout`（默认 60s）、`llm_stream_first_token_timeout`（默认 30s）、`llm_max_retries`（默认 3）、`llm_retry_backoff`（默认 0.5s）；`.env.example` 补注释说明——验证：`uv run python -c "from core.config import settings; print(settings.llm_timeout, settings.llm_max_retries)"`
- [x] 1.2 `core/obs/metrics.py` 增加 `LLM_RETRIES`（label: `model`, `reason`）与 `LLM_FALLBACKS`（label: `from_model`, `to_model`）及 `record_llm_retry` / `record_llm_fallback` 辅助函数——验证：`curl localhost:8000/metrics | grep llm_` 能看到两个新指标名（类型 Counter）

## 2. 适配器：超时、重试、降级

- [x] 2.1 `core/adapters/litellm_client.py`：新增可重试分类 `_classify(exc) -> str | None`（429→rate_limit、5xx→server_error、Timeout/APIConnectionError→timeout/connection、其余 None；`UnsupportedParamsError` 仍走原逻辑不重试）——验证：单测覆盖 429 / 503 / Timeout / 400 四类
- [x] 2.2 `LiteLLMClient` 的 `complete` / `structured` / `stream` 加 `timeout=settings.llm_timeout`；`stream` 用 `asyncio.wait_for` 取首个 chunk，超过 `llm_stream_first_token_timeout` 视为 timeout 并按重试处理（仅首 token 之前重试）——验证：单测 fake 一个永不返回的 `acompletion`，断言在设定超时后抛出且未挂起
- [x] 2.3 重试循环：可重试错误最多重试 `llm_max_retries` 次，退避 `min(backoff * 2**attempt, 8)`；每次重试 `record_llm_retry(model, reason)`；成功路径无等待——验证：单测 monkeypatch `asyncio.sleep` 记录调用次数，429→成功 场景 `LLM_RETRIES` +1；503 连续失败场景重试次数 == `llm_max_retries` 且最终抛原异常
- [x] 2.4 降级：`LiteLLMClient` 增加 `fallback: LiteLLMClient | None = None` 构造参数；主模型重试耗尽后调用一次 `fallback`（同一套超时/重试），成功则 `record_llm_fallback(from_id, to_id)` 并返回结果，失败则抛降级模型的异常——验证：单测主模型 503 耗尽 + 降级模型成功 → 返回降级结果、`LLM_FALLBACKS` +1；两者都失败 → 抛异常不循环

## 3. 多网关降级映射

- [x] 3.1 `core/adapters/multi_llm.py`：根据 `catalog` 为每个模型计算降级目标（`opus → haiku`、`deepseek → haiku`、`haiku → None`；只取目录里存在且可用、且不等于自己的模型），构造对应的 `LiteLLMClient` 并传入 `fallback`；`MultiGatewayLLM` 记录每个模型 id 的降级目标供指标使用——验证：`tests/test_model_catalog.py` 增加用例：目录含 opus/haiku/deepseek 时 `opus` 降级到 `haiku`、`haiku` 无降级；目录只有 `opus` 时无降级
- [x] 3.2 降级发生后在 Langfuse generation 元数据中标记 `degraded=true`（若 `obs.generation` 不支持 metadata 则记一条 debug 日志）——验证：单测或手工检查日志

## 4. 流式错误事件与前端

- [x] 4.1 `core/qa.py` 的 `QAService.stream`：生成循环包 `try/except Exception`，捕获后 yield `{"event": "error", "data": {"message": 可读文案, "code": 分类}}` 并 return，不再 yield `done`；已产出的 token 保留——验证：单测注入一个会抛异常的 FakeLLM，断言事件序列为若干 token 后接 error、无 done
- [x] 4.2 `apps/web/lib/api.ts` 的 `askQuestion` 增加 `onError?: (msg: string) => void`（`ev.event === "error"` 时调用）；`apps/web/lib/chat.ts` 的 `runQA` 传入 onError 并 `patchMessage(status: "error")`、`finished = true`；`components/chat/message.tsx` 错误状态显示可读文案——验证：`cd apps/web && npm run typecheck && npm run lint`
- [x] 4.3 `LLM_ERRORS` 可选项：本变更不做——错误已由 `error` 事件与 `scholarlens_llm_retries_total`/`fallbacks_total` 覆盖，不新增指标

## 5. 回归与实测

- [x] 5.1 `uv run pytest -q`（`SL_USE_DB=false SL_USE_REAL_ADAPTERS=0`）全绿；`uv run ruff check core apps eval tests` 与 `uv run mypy core` 零报错；新增 `tests/test_llm_resilience.py` 覆盖 2.1–2.4 全部场景——验证：命令输出
- [x] 5.2 重建镜像并实测：`docker compose -f deploy/docker-compose.yml up -d --build api worker web`；正常提问一次确认 `token`→`done` 不受影响；把 `SL_LLM_API_BASE` 临时改成一个不可达地址重启 api 后提问，前端出现可读错误提示而非 "Internal Server Error"，`/metrics` 中 `scholarlens_llm_retries_total` 有计数——验证：记录日志与指标输出

实测记录（2026-12-21）：正常提问 deepseek → 197 个 token + 1 个 done；临时容器 `SL_LLM_API_BASE/SL_DEEPSEEK_API_BASE=http://127.0.0.1:1`、`SL_LLM_MAX_RETRIES=2` 提问 deepseek → SSE 返回 `event: error` + `data: {"message":"模型服务暂时不可用，请稍后重试","code":"server_error"}`（HTTP 200，非 500）；`/metrics` 出现 `scholarlens_llm_retries_total{model="deepseek-chat",reason="server_error"} 4.0`。
