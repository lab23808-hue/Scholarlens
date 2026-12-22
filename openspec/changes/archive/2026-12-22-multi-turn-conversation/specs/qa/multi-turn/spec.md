# qa/multi-turn Specification

## Purpose

让快速问答理解同一会话内的追问：检索前把带指代的追问改写为可独立检索的问题，并把最近几轮对话按固定 token 预算注入生成阶段，同时不改变单轮问答的行为。

## ADDED Requirements

### Requirement: 追问改写仅在存在历史时发生
当 `/query` 提供 `conversation_id` 且该会话已有至少一条助手回答时，系统 SHALL 在检索前用便宜模型把当前问题改写为可独立理解的问题（补全指代与省略），并在 `done` 事件中通过 `rewritten_question` 返回改写结果；改写后的问题 SHALL 用于检索，原文 SHALL 保留给生成与展示。当没有历史、会话尚无助手回答、或 `SL_MULTI_TURN_ENABLED=false` 时，系统 MUST 跳过改写（不调用改写模型），检索直接使用原问题。

#### Scenario: 有历史时改写用于检索
- **WHEN** 会话第一轮问了“YaRN 的核心方法是什么”，第二轮追问“它的第二个贡献呢”
- **THEN** 第二轮 `done` 事件中 `rewritten_question` 与原文不同且明确提到第一轮的论文/方法，检索使用改写后的问题

#### Scenario: 无历史不改写
- **WHEN** 新会话的第一次 `/query`（或未带 `conversation_id`）
- **THEN** 不调用改写模型，`rewritten_question` 缺省或等于原问题，检索使用原问题

#### Scenario: 历史只放最近若干轮且不含证据
- **WHEN** 会话已有 6 轮对话后发起第 7 轮
- **THEN** 改写请求的历史只包含最近 `SL_REWRITE_MAX_TURNS`（默认 3）轮的用户与助手文本，不包含证据与引用内容

### Requirement: 改写结果参与 trace
每次执行改写 SHALL 产生一个名为 `qa-rewrite` 的 trace span，输出改写后的问题，并记录是否发生改写（`changed`）与 token 数。

#### Scenario: trace 中可见改写
- **WHEN** 带历史的 `/query` 触发改写（开启 Langfuse 时）
- **THEN** trace 中存在 `qa-rewrite` span，其输出为改写后的问题

### Requirement: 改写失败降级为原问题
改写调用抛异常、返回空字符串或改写结果超过 400 字时，系统 MUST 记录警告并改用原问题进行检索与生成，不得因此中断问答或返回错误。

#### Scenario: 改写异常不影响回答
- **WHEN** 改写模型的调用抛出异常
- **THEN** `/query` 仍正常返回 `token` 与 `done` 事件，检索使用原问题

### Requirement: 历史按固定配额注入生成
生成阶段 SHALL 接收当前会话最近的历史消息（仅用户与助手文本，不含证据），按 `SL_HISTORY_BUDGET_TOKENS`（默认 1500）从最近往前装入：超出配额时丢弃更旧的消息，历史以带明确标记的文本块放在当前问题之前；系统提示词与证据格式保持不变。实际装入历史的 token 数 SHALL 通过 `done` 事件的 `history_tokens` 字段返回。

#### Scenario: 历史超出预算时丢弃旧消息
- **WHEN** 会话历史累计超过 1500 token 后发起新一轮问答
- **THEN** 本轮 `done` 事件的 `history_tokens` ≤ 1500，更旧的消息不出现在生成 prompt 中，最近一轮优先保留

#### Scenario: 历史 token 中位数满足验收
- **WHEN** 按验收问题的多轮会话逐轮记录 `history_tokens`
- **THEN** 其中位数 ≤ 1500

#### Scenario: 历史不作为证据
- **WHEN** 历史中出现某篇论文的结论，而本轮检索证据里没有它
- **THEN** 历史块带有“仅用于理解提问，不可作为证据引用”的标记，引用校验只接受本轮证据 id

### Requirement: 改写可观测
改写器每次实际调用模型后 SHALL 使 `scholarlens_rewrite_total{changed}` 计数器加 1（`changed` 为 `true` 或 `false`）。

#### Scenario: 指标可抓取
- **WHEN** 一次带历史的 `/query` 触发改写
- **THEN** `GET /metrics` 中 `scholarlens_rewrite_total` 的对应 label 值增加 1
