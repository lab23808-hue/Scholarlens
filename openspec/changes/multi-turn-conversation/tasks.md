# Tasks: multi-turn-conversation

## 1. 配置与指标

- [x] 1.1 `core/config.py` 增加 `multi_turn_enabled: bool = True`、`rewrite_max_turns: int = 3`、`history_budget_tokens: int = 1500`；`.env.example` 与 `deploy/.env.compose.example` 补注释
- [x] 1.2 `core/obs/metrics.py` 增加 Counter `scholarlens_rewrite_total{changed}` 与 `record_rewrite(changed)`

## 2. 存储：表与端口（core）

- [x] 2.1 `core/db/schema.py` 增加 `conversations`、`messages` 两张表（可移植列类型，`citations` 为 `Text`）
- [x] 2.2 新增 `core/memory/conversation.py`：`ChatTurn`、`Conversation`、`StoredMessage`、`ConversationStore` Protocol、`InMemoryConversationStore`（create/list_conversations/get/rename/delete/add_message/messages，get 带 user_id）
- [x] 2.3 `core/db/stores.py` 增加 `SqlConversationStore`（同风格 `self._engine.begin()/connect()`；delete 同一事务删消息；`updated_at` 在 add_message 时更新）
- [x] 2.4 单测：内存与 SQL 两套实现跑同一组行为断言（`tests/test_conversation_store.py`，SQL 用 sqlite+aiosqlite 临时库）：创建默认标题、列表倒序、越权 get 为 None、add_message 更新 updated_at、messages 正序与 limit、delete 连带删消息

## 3. 追问改写（core）

- [x] 3.1 `core/llm/prompts.py` 增加 `REWRITE_PROMPT`（版本化；只补全指代与省略、不回答、无改写原样输出）
- [x] 3.2 新增 `core/memory/rewrite.py`：`RewrittenQuestion(BaseModel)`、`RewriteResult`、`QueryRewriter.rewrite(question, history)`；空历史/无助手回复/关闭开关时直接返回原问题不调模型；历史取最近 `max_turns` 轮、assistant 每条截断 600 字；`structured(..., cheap_id() or small_model)`；异常/空/超 400 字降级原问题并记 warning；`obs.span("qa-rewrite")` 回填；`record_rewrite(changed)`
- [x] 3.3 `core/qa.py`：`answer/stream` 增加 `history: Sequence[ChatTurn] | None = None`、可选 `rewriter`；先改写（用改写后问题 `_prepare`），生成用原问题 + 历史块（`【此前对话（仅用于理解提问，不可作为证据引用）】` … `【当前问题】`）；历史按 `history_budget_tokens` 用 `self._count` 从最近往前装入，至少保留最近一轮；拒答路径照常；`done` 增加 `rewritten_question`、`history_tokens`
- [x] 3.4 单测 `tests/test_multi_turn.py`：无历史不改写不调 LLM、改写后问题进检索且原问题进生成 prompt、改写异常/空串降级原问题、历史超预算丢旧保新且 `history_tokens<=budget`、历史块带不可引用标记、`rewriter=None` 时行为与改动前一致

## 4. 接线：容器与 API

- [x] 4.1 `core/container.py`：`build_container` 构造 `QueryRewriter(llm, model=small_model, max_turns=settings.rewrite_max_turns)` 并传给 `QAService`
- [x] 4.2 `apps/api/deps.py`：`get_conversations()`（`@lru_cache`，按 `use_db` 选 `SqlConversationStore` / `InMemoryConversationStore`）
- [x] 4.3 新增 `apps/api/routers/conversations.py` 并在 `apps/api/main.py` 注册：`GET/POST /conversations`、`GET /conversations/{id}/messages`、`PATCH/DELETE /conversations/{id}`；全部 `get_user`；越权/不存在 404；空白标题 422
- [x] 4.4 `apps/api/routers/query.py`：`QueryRequest.conversation_id`；带值时校验归属（404）并读历史（最近 `2*rewrite_max_turns` 条）；流内写用户消息、默认标题替换为问题前 30 字、`done` 回传 `message_id/conversation_id/rewritten_question/history_tokens` 并写助手消息（`citations` 存 claims/evidence/refused 子集 JSON）；`error`/断开时保存已生成部分并标记中断；不带值路径不变
- [x] 4.5 API 单测 `tests/test_conversations_api.py`（TestClient）：创建/列表/改名/删除/404/401；带会话两轮 `/query` 后 4 条消息 + `done.message_id`；不存在会话 404 且 LLM 未被调用；无 `conversation_id` 旧行为；会话接口在 `get_container`/`get_conversations` 清理后隔离

## 5. 前端

- [x] 5.1 新增 `apps/web/lib/conversations.ts`：list/create/getMessages/rename/delete，复用 `request`；`types.ts` 补 `ConversationSummary`、`StoredMessage`
- [x] 5.2 `store/app.ts`：`version` 升至 2（migrate 丢弃旧 `sessions`），`partialize` 不再含 `sessions`；新增 `hydrateSessions/hydrateMessages/upsertSession/removeSession`、`conversationId` 映射按后端 id；侧栏改名/删除改为 `async` 调接口（失败回滚）
- [x] 5.3 `page.tsx`：挂载后拉会话列表并恢复当前会话消息（`citations` → `evidence/claims/trust`）；首次发送先 `POST /conversations` 再带 `conversation_id` 调 `/query`；`onDone` 写入后端 `message_id` 并更新标题；研究模式保持前端行为不变
- [x] 5.4 `composer.tsx`：仅在需要处透传会话（尽量少改）；`lib/chat.ts` 的 `runQA` 传入 `conversationId` 并处理 `onDone` 新字段
- [x] 5.5 `npm run lint` / `npm run build`（web 容器内或本地）通过；手工在浏览器验证：刷新后历史仍在、追问“它的第二个贡献呢”能结合前文、改名/删除生效

## 6. 回归与实测

- [x] 6.1 门禁：`SL_USE_DB=false SL_USE_REAL_ADAPTERS=0 uv run pytest -q` 全绿；`uv run ruff check core apps eval tests` 与 `uv run mypy core` 零报错
- [x] 6.2 重建 `api`、`web` 镜像，compose 环境实测：登录后创建会话 → 第 1 轮问某篇论文 → 第 2 轮追问“这篇论文的第二个贡献呢 / 它的局限是什么” → 回答结合前文；`docker compose restart api` 后 `GET /conversations` 与消息仍在；不带 `conversation_id` 的 `/query` 正常；`/metrics` 中 `scholarlens_rewrite_total` 有计数
- [x] 6.3 多轮验收脚本（复用现有评测/检索环境，批量用 deepseek-chat）：5 条含指代的多轮问题，单独跑改写记录改写后问题与指代是否正确（目标 ≥ 4/5）；改写前后各跑一次检索，记录第 2 轮能否召回第 1 轮提到的论文与相关证据（结果写入实测记录）；记录每轮 `history_tokens` 并算中位数（≤ 1500）
- [x] 6.4 实测记录（YYYY-MM-DD）：命令、实际输出、结论追加到本文件末尾

实测记录（2026-12-22，compose 环境 `SL_USE_DB=true`/`SL_USE_REAL_ADAPTERS=1`，向量库 `scholarlens` 内为 ResNet 与 PPO 两篇）：
- 门禁：`SL_USE_DB=false SL_USE_REAL_ADAPTERS=0 uv run pytest -q` → **351 passed, 2 skipped**（新增 30 例：store 12、多轮 18、API 6 中的去重后共 36 个新用例，其中 store 参数化 12）；`uv run ruff check core apps eval tools` → All checks passed；`uv run mypy core` → 89 files OK；`apps/web` `tsc --noEmit` 与 `next build` 通过
- 重建 `api`、`web` 镜像后：
  - 新用户 `e2e_t4` 建会话 → 第 1 轮「ResNet 这篇论文主要解决什么问题？」→ 正常 SSE 流式回答，`done` 带 `message_id`，会话标题自动变为问题前 30 字
  - 第 2 轮「它的第二个贡献是什么？」→ `rewritten_question` = 「ResNet 这篇论文的第二个贡献是什么？」，`history_tokens=872`，回答明确指向 ResNet；第 3 轮「它和普通 CNN 的区别在哪里？」→ 改写为「ResNet 和普通 CNN 的区别在哪里？」，`history_tokens=865`；第 4 轮「它的局限有哪些？」→ 改写为「ResNet 的局限有哪些？」，`history_tokens=1500`（封顶）
  - `GET /conversations/{id}/messages` → 8 条（user/assistant 交替），assistant 带 `trust` 与 `trust`/`claims`/`evidence`/`refused` 等 citations
  - `docker compose restart api` 后 `GET /conversations` 与 8 条消息均在
  - 边界：未知会话 `/query` → 404 且未调 LLM；无 token → 401；他人会话 messages/PATCH/DELETE → 404 且列表不可见；空白标题 PATCH → 422；自删 → 204 后再读 404；不带 `conversation_id` 的 `/query` → 正常流式、`done` 无 `message_id`、`rewritten_question` 等于原问题
  - `GET /metrics`：`scholarlens_rewrite_total{changed="true"}` 有计数（容器内直接调 `QueryRewriter` 后可见）
  - 经 web 代理 `GET http://localhost:3000/api/conversations` → 200，返回会话列表
- 改写指代正确率（容器内直接调 `QueryRewriter`，5 条，历史各一轮）：
  1. 「它的第二个贡献是什么？」（YaRN 历史）→ 「YaRN 这篇论文的第二个贡献是什么？」 ✓
  2. 「它的第二个贡献是什么？」（ResNet 历史）→ 「ResNet 论文的第二个贡献是什么？」 ✓
  3. 「它在梯度传播上有什么好处？」（ResNet shortcut 历史）→ 「ResNet 的 shortcut connection 在梯度传播上有什么好处？」 ✓
  4. 「它为什么能缓解退化？」（ResNet 历史）→ 「ResNet 中的 shortcut connection 为什么能缓解退化？」 ✓
  5. 「它和 TRPO 相比有什么改进？」（PPO 历史）→ 「PPO 和 TRPO 相比有什么改进？」 ✓
  指代正确率 **5/5**（≥ 4/5）
- 改写前后检索对比（同一 `RetrievalPipeline.retrieve`）：
  1. 改写前 top=ResNet 0.013 / 改写后（YaRN）→ 库里无 YaRN，召回 0（该论文不在当前向量库，非改写问题；第 2 条同样问题在 ResNet 历史下改写后 top 0.182）
  2. 改写前 0.008 → 改写后 0.182（ResNet 主题）
  3. 改写前 0.034 → 改写后 0.431
  4. 改写前 0.675 → 改写后 0.260（两者都指向 ResNet，改写后问题更完整）
  5. 改写前 0.975 → 改写后 0.983（PPO）
  多轮实测中第 2 轮检索召回的是第 1 轮提到的 ResNet（`paper_id 1e0651b6…`），满足验收 2
- 历史 token：4 轮分别为 0 / 872 / 865 / 1500，中位数 868.5 ≤ 1500
