# api/conversations Specification

## Purpose

让每个登录用户拥有服务端持久化的会话与消息：可新建、列出、改名、删除会话，刷新或重启 api 后历史仍在；`/query` 能挂到指定会话上，并把本轮问答写回会话。

## ADDED Requirements

### Requirement: 会话的创建与列表
系统 SHALL 为通过 JWT 鉴权的用户提供服务端会话：`POST /conversations` 创建会话（未给标题时标题为「新对话」），`GET /conversations` 返回当前用户的全部会话，按 `updated_at` 倒序排列。会话 MUST 只对创建者可见：用户 B 的列表不包含用户 A 的会话。

#### Scenario: 创建并列出会话
- **WHEN** 用户 A 调用 `POST /conversations`（body 为空或 `{"title": "方法对比"}`），再调用 `GET /conversations`
- **THEN** 创建返回会话对象（含 `id`、`title`、`created_at`、`updated_at`）；列表中包含该会话，标题为给定值或「新对话」

#### Scenario: 用户隔离
- **WHEN** 用户 A 创建了会话，用户 B 调用 `GET /conversations`
- **THEN** 用户 B 的列表不包含 A 的会话

#### Scenario: 未登录被拒
- **WHEN** 不带 `Authorization: Bearer <jwt>` 调用任一 `/conversations` 接口
- **THEN** 返回 401

### Requirement: 会话的改名与删除
系统 SHALL 支持 `PATCH /conversations/{id}` 修改标题（去除首尾空白后不能为空，否则 422）与 `DELETE /conversations/{id}` 删除会话及其全部消息（成功 204）。访问不存在或属于他人的会话 MUST 返回 404。

#### Scenario: 改名成功
- **WHEN** 用户 A 对自己会话调用 `PATCH /conversations/{id}`，body `{"title": "新的标题"}`
- **THEN** 返回更新后的会话对象，`GET /conversations` 中标题已变

#### Scenario: 空白标题被拒
- **WHEN** `PATCH /conversations/{id}` 的标题为空白字符串
- **THEN** 返回 422，原会话不变

#### Scenario: 删除会话连同消息
- **WHEN** 用户 A 对含消息的会话调用 `DELETE /conversations/{id}`，随后 `GET /conversations/{id}/messages`
- **THEN** 删除返回 204；随后读取返回 404；`GET /conversations` 不再有该会话

#### Scenario: 越权与不存在统一 404
- **WHEN** 用户 B 对用户 A 的会话 id 调用 `GET .../messages`、`PATCH ...` 或 `DELETE ...`
- **THEN** 返回 404，且不泄露该会话是否存在

### Requirement: 读取会话消息
系统 SHALL 通过 `GET /conversations/{id}/messages` 返回该会话的消息，按 `created_at` 正序；每条消息含 `id`、`role`（`user` 或 `assistant`）、`content`、`trust`、`citations`、`created_at`。其中 `citations` 保存助手消息的 `claims`、`evidence`、`refused` 等引用数据，用户消息该字段为 null。

#### Scenario: 消息包含引用数据
- **WHEN** 用户在会话内完成一次有证据的回答后调用 `GET /conversations/{id}/messages`
- **THEN** 返回两条消息（user 在前、assistant 在后），assistant 消息的 `trust` 为数值，`citations` 含 `evidence` 与 `claims`

### Requirement: /query 挂接会话并持久化
`POST /query` SHALL 接受可选字段 `conversation_id`。当提供时：请求在建立 SSE 前校验会话归属，不存在或非本人 MUST 返回 404；本轮用户问题与助手回答 MUST 写入该会话（`done` 事件中的 `message_id` 为助手消息 id、`conversation_id` 回传会话 id），并更新会话的 `updated_at`；会话标题为「新对话」时 SHALL 用问题的前 30 个字符作为标题。当未提供 `conversation_id` 时，`/query` 的行为 MUST 与改动前一致：不读写任何会话，`done` 事件不要求包含会话字段。

#### Scenario: 带会话的两轮问答被持久化
- **WHEN** 用户在同一 `conversation_id` 下先后发两次 `/query`
- **THEN** `GET /conversations/{id}/messages` 返回 4 条消息（按 user、assistant、user、assistant 排列），第一轮问题成为会话标题的前 30 个字符；`done` 事件中的数据包含本轮助手消息的 `message_id`

#### Scenario: 不存在的会话被拒
- **WHEN** `POST /query` 的 `conversation_id` 不存在或属于其他用户
- **THEN** 返回 404，不调用 LLM，不创建任何消息

#### Scenario: 不带会话的兼容
- **WHEN** `POST /query` 只含 `question`（无 `conversation_id`）
- **THEN** 流式输出与改动前一致（有 `token` 与 `done` 事件），不产生任何会话或消息记录

#### Scenario: 流内失败仍保存已生成内容
- **WHEN** 带会话的 `/query` 在已输出部分 token 后收到 `error` 事件
- **THEN** 已生成的文本作为 assistant 消息写入会话，`citations` 标记中断，`trust` 为 null

### Requirement: 会话历史在重启后仍在
当 `SL_USE_DB=true` 时，会话与消息 MUST 存放在 PostgreSQL（通过启动时的幂等建表创建 `conversations`、`messages` 表），重启 api 后 `GET /conversations` 与 `GET /conversations/{id}/messages` 返回与重启前一致的数据。

#### Scenario: 重启后读取历史
- **WHEN** 用户创建会话并完成一轮问答后重启 api 容器，再以同一用户调用 `GET /conversations` 与 `GET /conversations/{id}/messages`
- **THEN** 会话与其两条消息均仍在，内容与重启前相同

#### Scenario: 无库模式使用内存实现
- **WHEN** `SL_USE_DB=false`
- **THEN** 会话接口仍可用（进程内内存存储），进程重启后清空
