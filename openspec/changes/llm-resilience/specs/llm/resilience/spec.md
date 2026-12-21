# Spec Delta

## Purpose

让 ScholarLens 对上游 LLM 的偶发抖动（超时、429 限流、5xx 服务端错误）具备弹性：调用有超时、失败会重试、重试耗尽按档位降级、流式出错时前端能收到明确错误事件而不是连接断开。对用户表现为回答更可靠、错误可读；对运维表现为重试与降级在 Prometheus 指标中可见。

## ADDED Requirements

### Requirement: 每次 LLM 调用都有超时
`complete`、`structured` 以及 `stream` 的建立连接与首 token 等待 SHALL 受配置的超时约束（`SL_LLM_TIMEOUT`、`SL_LLM_STREAM_FIRST_TOKEN_TIMEOUT`），而不是无限等待。

#### Scenario: 单次调用超时后抛出超时异常
- **WHEN** `complete` 的底层调用超过 `SL_LLM_TIMEOUT` 仍未返回
- **THEN** 该次尝试被中止并视为一次可重试失败（进入重试计数），不会无限挂起

#### Scenario: 流式首 token 超时
- **WHEN** `stream` 建立后在 `SL_LLM_STREAM_FIRST_TOKEN_TIMEOUT` 内没有收到第一个 token
- **THEN** 当前尝试中止并按重试规则处理；已成功产生的 token 不会重复输出

### Requirement: 对 429 / 5xx / 超时做有限次退避重试
对可重试错误（HTTP 429、HTTP 5xx、超时/连接错误），适配器 SHALL 最多重试 `SL_LLM_MAX_RETRIES` 次（默认 3），每次重试前等待指数退避时间（`SL_LLM_RETRY_BACKOFF` 为基数，默认 0.5 秒，最多 8 秒）；每次重试 SHALL 使 `scholarlens_llm_retries_total{model,reason}` 加 1。不可重试的错误（如 400 参数错误、`UnsupportedParamsError`）MUST NOT 重试。

#### Scenario: 429 后重试成功
- **WHEN** 第一次 `acompletion` 返回 429，第二次返回正常响应
- **THEN** 调用返回第二次的内容，不抛异常，`LLM_RETRIES{model="…",reason="rate_limit"}` 增加 1

#### Scenario: 重试耗尽后向上抛出
- **WHEN** 连续 `1 + SL_LLM_MAX_RETRIES` 次调用都返回 503
- **THEN** 适配器抛出最后一次异常，`LLM_RETRIES` 增加 `SL_LLM_MAX_RETRIES` 次

#### Scenario: 参数错误不重试
- **WHEN** 底层返回 400 BadRequest（非 `UnsupportedParamsError`）
- **THEN** 不重试，`LLM_RETRIES` 不变，立即抛出

#### Scenario: 成功路径不增加等待
- **WHEN** 第一次调用就成功
- **THEN** 没有任何退避等待，`LLM_RETRIES` 不变

### Requirement: 重试耗尽后按档位自动降级
当主模型的重试耗尽后，适配器 SHALL 按档位降级到备用模型继续尝试（`opus → haiku`、`deepseek → haiku`；若目录中没有 `haiku` 则取另一个可用模型）；降级成功时本次调用 SHALL 正常返回结果，并让 `scholarlens_llm_fallbacks_total{from_model,to_model}` 加 1；降级后的模型同样受超时与重试约束（最多一轮降级，不循环）。

#### Scenario: 主模型不可用时降级成功
- **WHEN** `opus` 的 `complete` 在重试耗尽后仍失败，目录中存在 `haiku`
- **THEN** 适配器改用 `haiku` 重新调用，返回其结果，`LLM_FALLBACKS{from_model="opus",to_model="haiku"}` 增加 1

#### Scenario: 降级模型也失败则抛出
- **WHEN** 主模型与降级模型都失败
- **THEN** 适配器抛出降级模型最后一次异常，不无限循环

#### Scenario: 无降级映射时行为不变
- **WHEN** 当前目录只有一个模型，或该模型没有可降级的候选
- **THEN** 重试耗尽后直接抛出异常，不尝试降级

### Requirement: 流式生成异常时发送 error 事件
`QAService.stream` 在生成阶段发生异常时 MUST 产出 `{"event": "error", "data": {"message": "...", "code": "..."}}` 事件并结束流，而不是让 SSE 连接异常断开；`/query` 路由 SHALL 将该事件原样转发；前端收到 `error` 事件 SHALL 将消息标记为错误并显示可读原因，而不是 "Internal Server Error"。

#### Scenario: 流式中途模型失败
- **WHEN** `stream` 在产出若干 token 后底层抛出异常且重试/降级都失败
- **THEN** 前端已显示的部分文本保留，随后显示一条可读错误提示，流正常结束（不出现网络错误）

#### Scenario: 首个 token 之前就失败
- **WHEN** `stream` 在第一个 token 之前失败
- **THEN** 前端收到 `event: error`，消息状态变为错误，提示“模型服务暂时不可用，请稍后重试”

#### Scenario: 正常流式不受影响
- **WHEN** 生成成功
- **THEN** 事件序列仍为先 `token` 后 `done`，`error` 事件不出现

### Requirement: 重试与降级可观测
每次重试与降级 SHALL 计入 Prometheus 指标（`scholarlens_llm_retries_total`、`scholarlens_llm_fallbacks_total`），并在当前请求的 Langfuse generation 元数据中标记是否发生过降级。

#### Scenario: 指标可抓取
- **WHEN** 触发一次重试和一次降级
- **THEN** `GET /metrics` 输出中能看到对应计数器增量
