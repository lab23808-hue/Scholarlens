# Design: multi-turn-conversation（T4）

## 背景与约束

- 六边形：`core/memory/` 与 `core/memory/rewrite.py` 属于 core 层，只依赖 `LLMClient` / `ConversationStore` 等端口，不导入 adapter、不导入 FastAPI；SQL 实现放在 `core/db/stores.py`（与现有 `Sql*Store` 同风格），由 `apps/api/deps.py` 按 `settings.use_db` 选择 SQL 或内存实现。
- `core/db/schema.py` 约定只用可移植列类型（Postgres 生产 / SQLite 测试同一套查询）。计划卡片中写的 `citations JSONB` 改为 `Text` 存 JSON 字符串。
- 表在 `apps/api/main.py` 启动时 `create_all(get_engine())` 幂等创建，与现有四张表一致。

## D1 表结构

```python
conversations = Table(
    "conversations", metadata,
    Column("id", String(32), primary_key=True),
    Column("user_id", String(64), nullable=False, index=True),
    Column("title", String(200), nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, index=True),
    Column("updated_at", DateTime(timezone=True), nullable=False, index=True),
)
messages = Table(
    "messages", metadata,
    Column("id", String(32), primary_key=True),
    Column("conversation_id", String(32), nullable=False, index=True),
    Column("role", String(16), nullable=False),          # user | assistant
    Column("content", Text, nullable=False),
    Column("trust", Float, nullable=True),
    Column("citations", Text, nullable=True),            # JSON 字符串：claims/evidence/refused 等
    Column("created_at", DateTime(timezone=True), nullable=False, index=True),
)
```

- `citations` 存 `done` 事件里非文本部分的 JSON 子集：`{"claims": [...], "evidence": {...}, "refused": bool, "missing_citation": [...], "invalid_citations": [...]}`，前端恢复历史时可直接渲染引用与右侧证据面板。
- 不用外键（与现有表一致，SQLite/Postgres 行为差异小）；删除会话时在同一事务里删消息。
- `updated_at` 在追加消息时更新，用于会话列表倒序。时间统一 UTC（`datetime.now(UTC)`）。

## D2 会话端口（core/memory）

```python
# core/memory/conversation.py
@dataclass(frozen=True)
class ChatTurn:          # 给改写与 prompt 用的轻量历史
    role: str            # user | assistant
    content: str

@dataclass(frozen=True)
class Conversation:
    id: str; user_id: str; title: str; created_at: datetime; updated_at: datetime

@dataclass(frozen=True)
class StoredMessage:
    id: str; conversation_id: str; role: str; content: str
    trust: float | None; citations: dict[str, Any] | None; created_at: datetime

class ConversationStore(Protocol):
    async def create(self, user_id: str, title: str) -> Conversation: ...
    async def list_conversations(self, user_id: str) -> list[Conversation]: ...
    async def get(self, conversation_id: str, user_id: str) -> Conversation | None: ...  # 归属校验合一
    async def rename(self, conversation_id: str, user_id: str, title: str) -> bool: ...
    async def delete(self, conversation_id: str, user_id: str) -> bool: ...
    async def add_message(self, conversation_id: str, role: str, content: str,
                          *, trust: float | None = None,
                          citations: dict[str, Any] | None = None) -> StoredMessage: ...
    async def messages(self, conversation_id: str, *, limit: int | None = None) -> list[StoredMessage]: ...  # 时间正序
```

- id 用 `uuid4().hex`；`get` 带 `user_id` 条件，已存在但属于别人与不存在都返回 `None` → 路由统一 404（不泄露会话是否存在）。
- 标题：创建时未给则用 `"新对话"`；`/query` 首次写入用户消息时若标题仍为默认值，则替换为问题前 30 个字符。
- `InMemoryConversationStore` 与 SQL 版行为一致，供 `use_db=false` 与单测使用；`apps/api/deps.py::get_conversations()` `@lru_cache`，按 `settings.use_db` 选实现（与 `_build_stores` 同一开关）。

## D3 追问改写（core/qa/rewrite.py）

```python
class RewrittenQuestion(BaseModel):
    standalone: str     # 补全指代后的独立问题；无需改写时原样返回
    changed: bool       # 是否发生了改写（用于指标与 trace）

class QueryRewriter:
    def __init__(self, llm: LLMClient, model: str | None = None, max_turns: int = 3): ...
    async def rewrite(self, question: str, history: Sequence[ChatTurn]) -> RewriteResult: ...
```

- `RewriteResult(question: str, changed: bool, tokens: int, error: str | None)`；`history` 为空、`SL_MULTI_TURN_ENABLED=false`、或历史里没有 assistant 回复时，直接返回原问题（`changed=False`，不调模型）。
- 历史只取最近 `max_turns` **轮**（每轮 = 一条 user + 其后的 assistant），每条 assistant 文本截断到 600 字符（避免历史答案过长把改写 prompt 撑爆）；只放文本，不放证据与引用。
- Prompt 放 `core/llm/prompts.py::REWRITE_PROMPT`（版本化集中管理）：要求“只把指代和省略补全成可独立检索的问题，不要回答问题、不要添加历史里没有的信息，无需改写就原样输出”。通过 `llm.structured(..., RewrittenQuestion, model=cheap_id() or small_model)` 调用——自动享受 T2 的超时/重试/降级。
- 失败处理：任何异常或 `standalone` 为空/过长（> 400 字）→ 记 warning，返回原问题（`error` 非空）。改写是增强项，**不能**阻断问答。
- trace：`obs.span("qa-rewrite", question)` 的 handle 回填 `output=result.question, changed, error, tokens`。
- 检索用改写后的问题；生成与前端展示仍用原问题（`问答：{原问题}`，证据按改写后问题召回/组装）。

## D4 历史注入与预算

- `QAService.answer(question, *, filters, model, history=None)`、`stream(..., history=None)`；默认 `None` 时与当前逻辑逐字节一致。
- 历史只包含 `ChatTurn(role, content)`（用户与助手文本，不含证据）。装入顺序：从最近一条往前累加，用 `self._count`（真实 token 计数）计每条 `"用户：…\n助手：…\n"` 的 token，超过 `settings.history_budget_tokens`（默认 1500）即停止（**至少保留最近一轮，哪怕超过预算也不截断单轮以外的旧内容**；单条内容先截断到 1500 token 上限）。
- 拼法：`pack.prompt` 由 `assemble` 生成，格式为 `问题：…\n证据：…`。当历史非空时得到 `历史 = 用户：…\n助手：…\n\n` 前缀并放到 `问题：` 之前一起传给 LLM（保留原 `问题：{原问题}` 行）；`system` 不变（`QA_SYSTEM_PROMPT` 已有“只依据证据”的约束，另加一句“历史只用于理解问题，不作为证据来源”到 `QA_SYSTEM_PROMPT` 末尾会改变既有评测基线，因此**不改** system，而是在历史块前后加明确标记：`【此前对话（仅用于理解提问，不可作为证据引用）】…【当前问题】`）。旧 `_retriever` 路径同理拼在 `QA_PROMPT` 的 `问题：` 之前。
- `history_tokens`（实际装入的 token 数）通过 `done` 事件字段回传，并写入 trace span，用于验收“中位 ≤ 1500”。
- 拒答路径（pack.refused / 证据不足）不调 LLM，但历史照常计算/回传。

## D5 `/query` 接线与持久化时机

- `QueryRequest` 增加 `conversation_id: str | None = None`。
- 有 `conversation_id` 时，在建立 SSE **之前**（路由函数内）校验归属，失败 `404 "会话不存在"`；然后用 store 读最近 `2 * rewrite_max_turns` 条消息作为 `history`（过滤掉空内容的 assistant 消息）。
- 流内（`gen()`）：先 `add_message(conversation_id, "user", question)`；若会话标题为默认值则改为问题前 30 字。调用 `c.qa.stream(original_q, filters, model, history=history, rewrite=True)`（改写由 `QAService` 内部经注入的 `QueryRewriter` 完成，也可 `rewrite=False` 用于旧行为）。路由层累计 `token` 文本直到收到 `done`/`error`：
  - 收到 `done`：`add_message(conversation_id, "assistant", answer_text, trust=..., citations=子集)`，给 `done.data` 加上 `message_id / conversation_id / rewritten_question / history_tokens` 后再 `yield`。
  - 收到 `error` 或流中断：已累计的文本非空则保存为 assistant 消息（`trust=None`，`citations={"refused": False, "interrupted": True}`）；不额外发事件。
  - 客户端断开（GeneratorExit/CancelledError）：`finally` 中保存已累计文本（尽力而为），重新抛出。
- `QAService` 构造增加可选 `rewriter: QueryRewriter | None`；容器 `build_container` 传入共享 `llm` 与 `small_model` 建 `QueryRewriter`（`real.py::build_real_container` 走同一 `build_container`，无需单独改）。
- 不带 `conversation_id`：不创建/不读/不写，`done` 事件不新增字段，走原有路径（测试覆盖）。

## D6 会话 API

- 路由前缀 `/conversations`，`apps/api/main.py` 注册；全部要求 `get_user`（JWT sub）。
  - `GET /conversations` → `[{"id","title","created_at","updated_at"}]`（按 `updated_at` 倒序）。
  - `POST /conversations` body `{"title"?: str}` → 201 会话对象。
  - `GET /conversations/{id}/messages` → `[{"id","role","content","trust","citations","created_at"}]` 时间正序；不存在/非本人 404。
  - `PATCH /conversations/{id}` body `{"title": str}` → 会话对象；404 同上；标题空白 strip 后为空返回 422。
  - `DELETE /conversations/{id}` → 204；404 同上。
- 不挂限流（轻量读写接口）；`/query` 的限流与配额逻辑位置不变。

## D7 前端

- 新增 `apps/web/lib/conversations.ts`：`listConversations / createConversation / getMessages / renameConversation / deleteConversation`，复用 `api.ts` 的 `request` 与错误描述。
- `store/app.ts`：`sessions` 仍是 `Session[]`（侧栏、右面板不改结构），但 `partialize` 去掉 `sessions`，只持久化 `currentId`、`mode`、`model`、`collection`、`theme`、`sidebarOpen`；新增 `hydrateSessions(list)`、`hydrateMessages(sessionId, msgs)`、`upsertSession(s)`、`removeSession(id)` 等动作。**不再**在每次 token 时写 localStorage（`throttledStorage` 可保留给偏好键，体积已很小）。
- `page.tsx`：挂载后 `listConversations` → `hydrateSessions`；`currentId` 变化且本地该会话 `messages` 为空时 `getMessages` 并映射为 `Message`（`citations.evidence` → `evidence`，`trust`，`claims`，`refused` 映射为 `status: "done"`/拒答文本）；发送时若无 `currentId` 先 `POST /conversations` 再带 `conversation_id` 调 `/query`，`onDone` 写回后端 `message_id` 并更新会话标题；`stopMessage` 保留本地停止（已生成部分由后端在断开时保存，刷新后可见）。
- `composer.tsx`：只在 `send` 回调签名上透传当前会话（或复用 store `currentId`，尽量不改 UI）；研究模式（`mode === "research"`）保持现有仅前端行为（不持久化），发送 QA 才会调会话接口。
- `sidebar.tsx` 的改名/删除改为调 `PATCH`/`DELETE`（失败时回滚并提示）；其余不动。

## D8 配置与指标

- `core/config.py`：`multi_turn_enabled: bool = True`、`rewrite_max_turns: int = 3`、`history_budget_tokens: int = 1500`。
- `core/obs/metrics.py`：`ConversationRewrites` Counter `scholarlens_rewrite_total{changed}`（`true`/`false`），被 `QueryRewriter`（或其调用方 `QAService`）在每次尝试改写后递增；无历史跳过不计。

## D9 被否决的方案

- **把历史塞进 system prompt**：会改变现有 `QA_SYSTEM_PROMPT` 与评测基线；改为在 user prompt 里加带标记的历史块。
- **每轮都截断改写历史为“最近一条”**：多轮指代（“它”“这两个方法”）常跨 2–3 轮，取最近 3 轮且受 1500 token 总预算约束更稳。
- **citations 用 JSONB**：破坏 SQLite 测试与现有可移植约定；用 `Text` + `json.dumps/loads`。
- **把历史存在 localStorage 同时双写服务端**：两份真源冲突（尤其多设备/重启）；以前端只留偏好、服务端为唯一真源。
- **改写用 `complete` + 正则解析**：结构化输出更稳，且与 `_extract_json` 风格一致；失败仍降级。

## D10 迁移与回滚

- 迁移：无需手工脚本；`api` 启动 `create_all` 自动建新表（幂等）。重建 `api`、`web` 两个镜像。
- 回滚：回退代码并重建镜像；新表保留不影响旧代码。前端 localStorage 里的旧 `sessions` 字段在 `partialize` 变更后不再写入，读取时忽略（`version` 升至 2 并在 `migrate` 中丢弃旧 `sessions`）。
