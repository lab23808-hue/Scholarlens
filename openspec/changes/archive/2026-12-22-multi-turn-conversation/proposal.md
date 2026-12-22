# Proposal: multi-turn-conversation（T4）

## Why

1. **每次提问都是孤立的**：`/query` 不接收任何前文，用户追问“它的第二个贡献呢”“这篇论文的实验设置呢”时，检索只拿得到这一句，指代无法解析，要么召回错误论文、要么证据不足拒答。
2. **历史只存在浏览器里**：前端 `store/app.ts` 把 `sessions` 整个存进 localStorage（上限 40 条、单浏览器有效），换设备、清缓存、换浏览器即丢失；刷新后还在只是因为存在本地，服务端对“会话”一无所知，无法做后续的会话级能力（分享、导出、基于历史记忆的研究）。
3. **没有会话的服务端模型**：数据库里只有 users/subscriptions/usage_events/orders，没有 conversations/messages 表，也就无法持久化问答历史与引用。

## What Changes

- **存储**：`core/db/schema.py` 新增 `conversations(id, user_id, title, created_at, updated_at)` 与 `messages(id, conversation_id, role, content, trust, citations, created_at)`，沿用可移植列类型（`citations` 用 `Text` 存 JSON 字符串，不用 PG 专有的 JSONB，保证 SQLite 测试与 Postgres 生产同一套代码）。
- **端口与实现**：新增 `core/memory/`：`Conversation`、`StoredMessage`、`ConversationStore` Protocol、`InMemoryConversationStore`（测试/无库）；`core/db/stores.py` 增加 `SqlConversationStore`。
- **追问改写**：新增 `core/memory/rewrite.py`：有历史时用便宜模型（`structured` 输出）把当前问题补全为可独立检索的问题，只取最近 K 轮且只放用户/AI 文本、不放证据；改写文本用于检索，原问题保留给生成与展示；无历史直接跳过；改写失败降级为原问题，不阻断问答。改写结果进 trace。
- **多轮上下文**：`QAService.answer/stream` 接受 `history` 参数，历史按固定 token 配额（默认 1500）从最近往前装入 prompt，超出部分丢弃最旧的消息；历史只含角色 + 文本，不含证据。
- **会话 API**：新增 `apps/api/routers/conversations.py`：`GET /conversations`（当前用户，按更新时间倒序）、`POST /conversations`、`GET /conversations/{id}/messages`、`PATCH /conversations/{id}`（改标题）、`DELETE /conversations/{id}`；访问他人或不存在的会话返回 404。
- **`POST /query`**：请求体增加可选 `conversation_id`。带该字段时：校验归属 → 读取历史做改写与多轮生成 → 持久化用户消息与助手消息（含 trust、claims/evidence 引用 JSON）→ `done` 事件回传 `message_id`、`conversation_id`、`rewritten_question`、`history_tokens`。不带该字段时行为与改动前完全一致（不读历史、不写库）。
- **前端**：`page.tsx` 与 `composer.tsx` 及会话列表的读写改为调会话接口（首次发送时 `POST /conversations`，之后带 `conversation_id`；刷新后从 `GET /conversations` 和 `GET /conversations/{id}/messages` 恢复历史）；localStorage 只保留界面偏好（当前会话 id、模式、模型、范围、主题），不再存消息正文。
- **配置与指标**：`SL_MULTI_TURN_ENABLED`（默认 true）、`SL_REWRITE_MAX_TURNS`（默认 3）、`SL_HISTORY_BUDGET_TOKENS`（默认 1500）；指标 `scholarlens_rewrite_total{changed}`。

## Capabilities

- `api/conversations`（新增）：会话与消息的持久化、归属校验、`/query` 的会话接线与 `done` 回传字段。
- `qa/multi-turn`（新增）：追问改写、历史注入与预算、降级行为、无 `conversation_id` 的兼容性。

## Impact

- 依赖 T1（compose 内有 PostgreSQL）与 T2（改写走 `LLMClient.structured`，自动享受超时/重试/降级）。
- 需重建镜像：`api`（建表在启动时 `create_all` 幂等完成，无需手工迁移）、`web`。
- 不改 `research` 路由；研究模式的会话持久化不在本次范围。
- 新增表，不影响既有表与数据；回滚只需回退代码（新表保留无害）。

## Acceptance

1. 5 条多轮问题（含“它”“这篇论文的第二个贡献呢”等指代）单独跑改写，指代正确率 ≥ 4/5；改写前后各跑一次检索，结果记录到实测记录。
2. 同一会话第 2 轮检索能召回第 1 轮提到的论文。
3. 重启 api 容器后 `GET /conversations` 与消息仍在。
4. 不带 `conversation_id` 的 `/query` 行为不变（现有 `tests/test_api.py` 全绿）。
5. 历史占用的 token 中位数 ≤ 1500。
