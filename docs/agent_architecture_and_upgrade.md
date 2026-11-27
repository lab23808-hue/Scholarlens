# ScholarLens Agent 现状分析与升级方案

> 日期：2026-11-26　｜　范围：`core/agent/`、`core/qa.py`、`core/verify/`、`core/llm/`、`core/adapters/`（LLM 相关）、`apps/api/routers/{query,research}.py`
> 本文只做分析与设计，没有改动业务代码。文中标注「已实测」的结论，都用项目自己的 `.venv` 跑过验证脚本（脚本见文末附录）；完整测试集 `SL_USE_DB=false pytest` 结果为 135 passed / 2 skipped。

---

## 0. 一页结论

- **项目里真正称得上 agent 的只有一个：深度研究 Agent**。它是一个**固定流程的工作流**（Plan → Research → Reflect → Write → Verify，Research/Reflect 最多循环 3 轮），有两套等价的编排实现：普通 Python 协调器 `ResearchCoordinator` 和 LangGraph 状态机 `build_research_graph`。前端实际走的是 LangGraph 那套（`/research/plan` + `/research/resume`）。
- 除此之外，还有 5 个**由 LLM 驱动的功能组件**：快速问答链路、引用校验判官（含句子重写）、入库时的上下文前缀生成、表格四元组抽取、问题意图路由（目前是纯规则，LLM 兜底没有实现）。它们都不是自主决策的 agent，而是单次调用。
- **没有原生工具调用（function calling）**：LLM 只有 `complete / stream / structured` 三种用法，Researcher 也不经过 LLM 决策，直接把子问题丢给混合检索。
- **状态和记忆**：只有单次研究任务内的 `GraphState`，存在进程内的 `MemorySaver` 里；没有会话记忆（追问时不会带上前文）、没有跨任务的研究记忆、没有用户记忆。
- **几个现存缺陷会直接拖累 agent 质量（已实测）**：
  1. LangGraph 路径下证据跨轮**不去重**：跑满 3 轮时 15 条证据里只有 4 条不同（`graph.py:38`），写作 prompt 被重复证据撑大。
  2. 覆盖度判定用**词重叠**，对纯中文信息点几乎永远判「未覆盖」，对只含一个英文实体名的信息点又容易误判「已覆盖」（`coverage.py:51-61`）。
  3. 切分正则会把**小数切断**：`3.2` 入库后变成 `3. 2`，导致引用校验的数值硬规则把正确论断判为无据（`chunker.py:42`、`citation.py:24`）。
  4. SSE 所谓的「推送研究过程」其实是**整个流程跑完后一次性吐出**（`research.py:44-56`、`116-125`），用户在几十秒到几分钟内看不到任何进度。
- **升级建议的优先顺序**：先修地基（P0：上述缺陷、真实流式进度、LLM 重试与降级、持久化 checkpoint）→ 再升级智能核心（P1：LLM 判定覆盖度、工具调用式 Researcher、计划 DAG 与重规划、分段写作与证据预算、校验结果回流再检索）→ 最后做多 agent 与记忆（P2）和预算/评测（P3）。详见第 5 节。

---

## 1. Agent 与 LLM 组件清单

### 1.1 总览表

| # | 名称 | 类型 | 源码位置 | 模型（真实模式） | 调用方式 |
|---|---|---|---|---|---|
| A1 | Planner（规划） | Agent 节点 | `core/agent/coordinator.py:71-75`，图节点 `core/agent/graph.py:51-57` | 强模型，或用户选择的模型 | `structured()` → `ResearchPlan` |
| A2 | Researcher（检索） | Agent 节点（无 LLM） | `coordinator.py:77-89`，图节点 `graph.py:59-73` | 无 | 调 `HybridRetriever.retrieve` |
| A3 | Reflector（反思/覆盖度） | Agent 节点 | `coordinator.py:91-106`，图节点 `graph.py:75-85` | 小模型 | `structured()` → `InfoPoints`，再用词重叠判覆盖 |
| A4 | Writer（综述写作） | Agent 节点 | `coordinator.py:155-163`，图节点 `graph.py:87-100` | 强模型，或用户选择的模型 | `complete()` |
| A5 | Verifier（引用校验 + 重写） | Agent 节点 | `core/verify/citation.py:53-111`，图节点 `graph.py:102-116` | 判官：小模型；重写：默认模型（=强模型） | NLI 端口 + `complete()` |
| O1 | ResearchCoordinator.run | 编排器（纯 Python） | `coordinator.py:108-182` | — | 被 `POST /research` 调用（`apps/api/routers/research.py:29-72`） |
| O2 | build_research_graph / ResearchGraphRunner | 编排器（LangGraph） | `graph.py:47-145`、`graph.py:163-209` | — | 被 `/research/plan`（`research.py:81-99`）和 `/research/resume`（`research.py:107-141`）调用；**前端用的是这一套**（`apps/web/lib/api.ts:34-54`） |
| C1 | QAService（快速问答） | 单次 RAG 链路 | `core/qa.py:24-97` | 强模型，或用户选择的模型 | `stream()` / `complete()` |
| C2 | LLMJudgeNLI（引用判官） | LLM 组件 | `core/adapters/llm_nli.py:30-55` | 小模型 | `complete()`，并发 8 |
| C3 | Contextual 前缀生成 | 入库时 LLM 组件 | `core/index/chunker.py:60-64`、`146-169` | 小模型 | `complete()`，并发 5，超时 30s |
| C4 | TableExtractor（表格四元组抽取） | 入库时 LLM 组件 | `core/index/table_extractor.py:41-73` | 默认模型（=强模型） | `structured()` → `_RawRows` |
| C5 | Query 路由 | 规则分类器 | `core/retrieval/router.py:35-60` | 无（LLM 兜底只声明了参数，`route()` 并没有用它） | 正则 |

「强模型 / 小模型」在真实模式下由模型目录决定：`build_real_container`（`core/adapters/real.py:30-46`）调用 `default_strong_id`（优先 `opus`）和 `default_cheap_id`（优先 `haiku`），见 `core/llm/catalog.py:77-90`。所有 LLM 调用都经过 `MultiGatewayLLM`（`core/adapters/multi_llm.py:21-59`）按模型 id 路由到对应网关的 `LiteLLMClient`（`core/adapters/litellm_client.py:25-148`）。

### 1.2 逐个说明

#### A1 Planner

- **职责**：把用户的研究问题拆成 2–5 个可以独立检索取证的子问题。
- **输入**：`question`，可选的 `model`。
- **输出**：`list[str]` 子问题。结构化模式是 `ResearchPlan{subquestions: [PlanItem{text, rationale}]}`（`core/agent/schemas.py:8-18`），但 `rationale` 生成后被丢弃，只保留 `text`（`coordinator.py:75`）。
- **提示词**：`PLAN_PROMPT`（`core/llm/prompts.py:12-15`）。
- **模型调用**：`LLMClient.structured()`。真实实现是在 prompt 末尾拼上 JSON Schema 并打开 `response_format={"type":"json_object"}`，再用 Pydantic 校验（`litellm_client.py:124-148`）。JSON 不合法会直接抛异常，没有重试。
- **人机协同**：LangGraph 编排在 planner 之后中断（`graph.py:145` 的 `interrupt_after=["planner"]`），前端的 `plan-editor` 让用户增删改子问题，再调用 `/research/resume` 带着 `approved_plan` 继续（`graph.py:194-203`）。

#### A2 Researcher

- **职责**：对每个（子）问题跑一次混合检索，把证据按 id 合并去重。
- **输入**：`queries`（第一轮是全部子问题，之后是上一轮缺失的信息点）、`filters`（目前只有 `collection`）。
- **输出**：`list[Evidence]`。
- **工具**：只有一个隐式工具，就是 `HybridRetriever.retrieve`（`core/retrieval/hybrid.py:108-170`）；意图由 `classify_rule` 决定（`router.py:35-46`），意图只影响是否启用表格检索路径。
- **特点**：子问题是**串行**检索的（`coordinator.py:82-88` 的 for 循环）；LLM 不参与，因此不会改写查询、不会根据检索结果决定下一步。

#### A3 Reflector

- **职责**：为每个子问题列出 2–4 个「回答它需要的信息点」，判断这些信息点是否被已有证据覆盖，算出总覆盖度，把未覆盖的信息点作为下一轮的补充查询。
- **输入**：子问题列表、已有证据。
- **输出**：`(coverage: float, missing: list[str])`。
- **提示词**：`INFO_POINTS_PROMPT`（`prompts.py:17-20`），输出 `InfoPoints{points}`（`schemas.py:21-24`）。
- **覆盖判定**：`compute_coverage`（`core/agent/coverage.py:28-48`）+ 默认谓词 `token_overlap_covered`（`coverage.py:51-61`）：信息点的词有一半以上出现在任一证据里就算覆盖。容器里没有注入别的判定函数（`core/container.py:98-104`），所以**真实模式下也是词重叠**。
- **循环条件**：覆盖度 ≥ 0.8、或没有缺失项、或已满 3 轮就去写作（`coordinator.py:151-152`，图里是 `graph.py:118-125`）。
- **注意**：信息点**每一轮都重新生成一次**（`coordinator.py:98-104` 在循环内被调用），不同轮之间信息点可能不同，覆盖度并不是在同一把尺子上量的。

#### A4 Writer

- **职责**：根据全部证据写带 `[eid]` 引用的综述。
- **输入**：问题、证据映射 `{e0: Evidence, ...}`（`enumerate_evidence`，`coordinator.py:185-190`）。
- **提示词**：`WRITE_PROMPT`（`prompts.py:22-34`），证据格式化为 `[eid] (paper_id) 正文`（`prompts.py:62-68`）。
- **特点**：一次性把所有证据塞进 prompt，没有 token 预算、没有按子问题组织证据、没有大纲。

#### A5 Verifier

- **职责**：把答案切成「论断 + 引用」，逐句判断引用的证据是否蕴含该论断；不达标的论断依据证据重写一次；最后计算可信度。
- **流程**（`citation.py:77-111`）：`split_claims`（`28-41`）→ 对每句只在它声明的 eid 范围内做 NLI（`_score_claim`，`65-75`）→ 阈值 0.5（`59`）且数字必须在证据中出现（`numbers_grounded`，`44-50`）→ 不达标就用 `_REWRITE_PROMPT`（`114-118`）重写并复判 → `trust = 有据的引用句 / 带引用的句子`（`108-109`）。
- **NLI 后端**：默认 `LLMJudgeNLI`，让小模型输出 0–1 的支持度（`llm_nli.py:19-27`）；`SL_NLI_MODE=deberta` 时用本地 DeBERTa（`core/adapters/nli.py`）。
- **两处与文档描述不一致的地方**：
  - 重写调用没有传 `model`（`citation.py:93-95`），真实模式下会落到 `MultiGatewayLLM` 的默认模型，也就是**强模型**，而不是 `container.py:66` 注释里说的小模型。
  - 重写后的句子只写进 `claim.text`，**不回写答案正文**（`citation.py:111` 返回的 `answer` 仍是原草稿）。
  - 句子是串行校验的（`citation.py:85` 的 for 循环），长综述的校验延迟和句子数线性相关。

#### O1 / O2 两套编排器

两者共用 A1–A5 的业务逻辑，区别在于：

| 维度 | `ResearchCoordinator.run`（O1） | LangGraph（O2） |
|---|---|---|
| 入口 | `POST /research`（一次跑完） | `POST /research/plan` → 用户编辑 → `POST /research/resume` |
| 谁在用 | README 示例和测试 | **前端** |
| 中断/恢复 | 不支持（只能直接传 `approved_plan`） | planner 后中断，按 `thread_id` 恢复 |
| 状态 | 局部变量 | `GraphState`（`graph.py:33-44`）+ `MemorySaver` |
| 跨轮证据去重 | 有（`coordinator.py:134-135` 用 dict 按 id 合并） | **没有**（`evidence` 字段用 `operator.add` 直接拼接，`graph.py:38`） |

#### C1 QAService（快速问答）

`classify_rule` 分意图 → 混合检索 → 过滤 `score > 0`（`qa.py:46`）→ 证据数少于 1 就拒答（`qa.py:54-61`、`75-78`）→ 带 `QA_SYSTEM_PROMPT` 流式生成（`prompts.py:38-46`）→ 生成完再整体校验，最后一个 SSE `done` 事件带上校验结果（`qa.py:89-97`）。没有查询改写，没有「证据不够时换个说法再查」的纠错回路。

#### C3 / C4 入库时的 LLM 组件

- C3 为每个 L2 段落生成 50–100 字的上下文前缀，拼在正文前面一起做 embedding（`core/domain.py:49-52`）。前缀只影响向量，不出现在交给 Writer 的证据文本里（Qdrant payload 只存 `chunk.text`，`qdrant_store.py:73`）。
- C4 对每个表格块抽取 `(方法, 数据集, 指标, 数值)`，数值必须在原表出现（`table_extractor.py:34-38`、`59-61`），写入 Postgres `result_rows`。

#### LLM 接入层的能力边界

- `LLMClient` 协议只有 `complete / stream / structured`（`core/ports.py:74-92`），**没有工具调用、没有多轮消息**。
- 失败处理：`LiteLLMClient` 支持 `fallbacks` 参数，但 `MultiGatewayLLM` 构造客户端时没有传（`multi_llm.py:32-37`），因此默认**没有任何重试或降级**；`structured()` 的 JSON 解析失败直接抛出。
- 计量与可观测：每次调用把 token 记入请求级累加器（`litellm_client.py:64-78` → `core/llm/usage.py`），并上报 Langfuse generation（`core/obs/langfuse.py:79`）和 Prometheus 指标。

---

## 2. 整体架构

### 2.1 组件与调用关系

```mermaid
flowchart TB
  subgraph Web["前端 Next.js"]
    Chat["对话 / 计划编辑器"]
  end

  subgraph API["FastAPI apps/api"]
    Q["/query"]
    RP["/research/plan"]
    RR["/research/resume"]
    R1["/research（一次跑完）"]
    ING["/ingest/upload"]
  end

  subgraph Core["core（只依赖 ports）"]
    QA["QAService<br/>core/qa.py"]
    GR["ResearchGraphRunner<br/>LangGraph"]
    CO["ResearchCoordinator"]
    RET["HybridRetriever"]
    VER["CitationVerifier"]
    IDX["Indexer + Chunker"]
  end

  subgraph Adapters["adapters（真实 / fake 可互换）"]
    LLM["LLM 网关<br/>MultiGatewayLLM → LiteLLM<br/>引用判官 LLMJudgeNLI / DeBERTa"]
    EMB["向量化与重排<br/>SiliconFlow bge-m3 + 词法 sparse<br/>bge-reranker-v2-m3"]
    STORE[("存储<br/>Qdrant 向量 · Postgres 表格<br/>Neo4j 引用图")]
    MINERU["MinerU 云解析"]
  end

  Chat -->|快速问答| Q --> QA
  Chat -->|深度研究| RP --> GR
  Chat --> RR --> GR
  R1 --> CO
  GR -->|节点复用方法| CO
  QA --> RET
  QA --> VER
  CO --> RET
  CO --> VER
  CO --> LLM
  QA --> LLM
  VER -->|NLI 判定 + 重写| LLM
  RET --> EMB
  RET --> STORE
  ING --> MINERU
  ING --> IDX --> EMB
  IDX --> STORE
  IDX -->|上下文前缀 / 表格抽取| LLM
```

组装入口：`apps/api/deps.py:16-28` 根据 `SL_USE_REAL_ADAPTERS` 选择 `build_real_container()`（`core/adapters/real.py:30`）或全 fake 的 `build_container()`（`core/container.py:53`）。LangGraph 驱动器是进程级单例（`deps.py:91-96`）。

### 2.2 深度研究状态机（前端实际走的路径）

```mermaid
stateDiagram-v2
  [*] --> planner
  planner --> 中断等待用户: interrupt_after
  中断等待用户 --> researcher: /research/resume（可带修改后的计划）
  researcher --> reflector
  reflector --> researcher: 覆盖度 < 0.8 且 rounds < 3 且有缺失项（查询=缺失信息点）
  reflector --> writer: 否则
  writer --> verifier
  verifier --> [*]
```

`GraphState` 字段（`graph.py:33-44`）：

| 字段 | 写入者 | 合并方式 |
|---|---|---|
| `question` / `model` / `filters` | 调用方 | 覆盖 |
| `plan` | planner；`resume` 时用户可改写 | 覆盖 |
| `evidence` | researcher | `operator.add` 追加（**无去重**） |
| `coverage` / `missing` | reflector | 覆盖 |
| `rounds` | researcher | 覆盖 |
| `draft` | writer | 覆盖 |
| `answer` | verifier | 覆盖 |
| `trace` | 每个节点 | `operator.add` 追加 |

### 2.3 快速问答时序

```mermaid
sequenceDiagram
  participant U as 前端
  participant A as /query
  participant S as QAService
  participant R as HybridRetriever
  participant L as LLM
  participant V as CitationVerifier
  U->>A: question, collection, model
  A->>S: stream()
  S->>R: Query(intent=classify_rule)
  R-->>S: top-10 Evidence（已重排）
  alt 证据为 0
    S-->>U: 拒答文本 + done
  else
    S->>L: QA_PROMPT（流式）
    L-->>U: token...
    S->>V: verify(全文, 证据)
    V-->>U: done{trust, claims, evidence}
  end
```

### 2.4 状态与记忆

| 层次 | 现状 | 位置 |
|---|---|---|
| 单次研究任务内 | `GraphState` + `MemorySaver`，按 `thread_id` 存取；进程内存，**重启丢失**，多 worker 部署时不同进程看不到彼此的 thread | `graph.py:145`、`deps.py:91-96` |
| 会话（多轮追问） | **没有**。前端把对话存在浏览器本地，每次只把当前这一句 `question` 发给后端（`apps/web/lib/chat.ts:32-82`），后端不知道上下文 | — |
| 跨任务研究记忆 | **没有**。同一个文献库上的相似问题每次从零检索 | — |
| 用户长期记忆 | **没有** | — |
| 请求级上下文 | token 用量累加器、Langfuse 上下文（contextvars） | `core/llm/usage.py:45-55`、`core/obs/langfuse.py:68-77` |

另外，`/research/resume` 只凭 `thread_id` 恢复，没有校验 thread 是否属于当前用户（`research.py:107-120`）。这是安全问题，不在本文范围内，单独列出供后续处理。

### 2.5 Agent 和 RAG 的衔接点

- 唯一接口是 `HybridRetriever.retrieve(Query) -> list[Evidence]`。Agent 能控制的只有 `Query.text`、`intent`（由规则算出）和 `filters`。`Query.top_k`（默认 10，`core/domain.py:71`）、`seed_papers`（引用图扩展的种子）都没有被 agent 用到——`seed_papers` 在整个代码库里**从未被赋值**，所以引用图那一路检索实际上永远不会触发。
- 证据编号：`enumerate_evidence` 把检索返回的 `Evidence.id`（原本是 `paper:L2:3` 这样的 chunk id）**就地改写**成 `e0, e1, ...`（`coordinator.py:185-190`）。Writer 用 `[eid]` 引用，Verifier 再用同一套 eid 回查证据和 `provenance`（页码、bbox），前端据此高亮原文。
- 检索层的细节（四路召回、RRF、重排、切分）见同目录的 `rag_pipeline_and_evaluation.md`。

---

## 3. 现状问题（按对 agent 智能程度的影响排序）

| # | 问题 | 证据 | 影响 |
|---|---|---|---|
| P1 | **覆盖度判定不可靠**。词重叠对纯中文信息点（中文没有分词，整句是一个 token）几乎不可能命中英文证据；而「YaRN 的训练成本」这种只要实体名出现就有 50% 重叠，会被误判为已覆盖 | 已实测：`'位置插值方法的困惑度' → False`，`'YaRN 的训练成本' → True`（证据里根本没有训练成本） | 中文提问时 agent 常常白跑满 3 轮；英文实体明确时又会过早停止。反思环节形同虚设 |
| P2 | **LangGraph 路径证据跨轮重复** | 已实测：3 轮后 15 条证据，文本去重后 4 条；同场景 `coordinator.run` 是 5 条 | Writer 的 prompt 变成 3 倍长，同一段话有多个 eid，成本和干扰都增加 |
| P3 | **小数被切分正则切断** | 已实测：`_split_text("...3.2...")` 输出 `"3. 2"`；`split_claims` 把 `"3.2 [e0]."` 切成 `"…of 3."` 和 `"2 at 128K"`；`numbers_grounded("3.2", 切分后的证据) = False` | 数值类论断被系统性判为「无据」并被强制重写，trust 偏低；数值问答是学术场景的高频问题 |
| P4 | **没有真实的进度流式** | `research.py:49-56`、`119-125`：先 `await` 整个流程，再循环 `yield` trace | 深度研究要几十秒到几分钟，用户全程只看到加载状态 |
| P5 | **Researcher 不会思考**：没有查询改写、没有工具选择、不会根据检索结果追问；表格路和引用图路基本不生效 | `coordinator.py:77-89`；`seed_papers` 从未赋值；表格检索用整句 `ILIKE`（`postgres_tables.py:86-93`）；引用图没有边（MinerU 不给 Semantic Scholar id，见 `docs/modification.md` 末尾） | 多跳、对比、数值问题的检索质量完全取决于原问题的措辞 |
| P6 | **规划是一次性的平铺列表**：子问题之间没有依赖关系，执行过程中不能增删子问题；`rationale` 被丢弃 | `schemas.py:15-18`、`coordinator.py:75` | 「先找出有哪些方法，再逐个比较」这类需要前一步结果的问题做不好 |
| P7 | **写作没有结构和预算** | `coordinator.py:156-162` 一次塞入全部证据 | 证据多时超长、重点不突出；证据少时没有回头补检索的机制 |
| P8 | **校验结果不回流**：Verifier 只打分、重写单句，不会针对无据论断去补检索，也不会检查答案是否回答了每个子问题；重写结果不回写正文 | `citation.py:77-111` | 「反思与自我校验」只做了一半 |
| P9 | **没有重试和降级**：LLM 调用失败、JSON 解析失败、检索全挂（`RetrievalUnavailable`）都会让整个研究任务失败 | `multi_llm.py:32-37` 未传 fallbacks；coordinator 未捕获异常 | 长流程里任何一步抖动都会浪费前面所有开销 |
| P10 | **全部串行**：子问题检索、信息点生成、逐句校验都是 for 循环 | `coordinator.py:82`、`98`；`citation.py:85` | 延迟随子问题数和句子数线性增长 |
| P11 | **没有记忆**（见 2.4） | — | 不支持追问；重复问题重复花钱 |
| P12 | 真实表格库每次查询都从 `table-0` 编号，多个子问题的表格证据在 `_research` 的去重字典里会互相覆盖 | `postgres_tables.py:97-101` + `coordinator.py:87-88`（代码阅读结论，fake 实现用全局行号所以测试里不出现） | 数值证据丢失 |

---

## 4. 目标形态

升级后的深度研究 Agent 建议长成下面这样（P0–P2 全部完成后的形态，节点名对应第 5 节的改进项）：

```mermaid
flowchart TD
  START([用户问题 + 会话上下文]) --> CTX["上下文改写<br/>（U2.2 会话记忆）"]
  CTX --> MEM{"研究记忆命中？<br/>（U2.2）"}
  MEM -->|命中| REUSE["复用已有证据/结论"] --> PLAN
  MEM -->|未命中| PLAN["Planner：子问题 DAG<br/>+ 每个子问题的信息点（U1.1/U1.3）"]
  PLAN --> HITL["人工确认计划"]
  HITL --> FAN["按 DAG 拓扑并行派发（Send）"]
  FAN --> RA1["Researcher 子图：ReAct 工具循环<br/>search / table / citation / read_section（U1.2）"]
  FAN --> RA2["Researcher 子图 ..."]
  RA1 --> JUDGE["覆盖判定：LLM/NLI 逐信息点（U1.1）"]
  RA2 --> JUDGE
  JUDGE -->|缺口| REPLAN["Replanner：增删子问题（U1.3）"] --> FAN
  JUDGE -->|充分或预算用尽| OUTLINE["大纲 + 分段证据选择（U1.4）"]
  OUTLINE --> WRITE["分段写作"]
  WRITE --> VERIFY["引用校验（并行）"]
  VERIFY --> CRITIC{"Critic：无据句比例 / 子问题是否都回答（U1.5）"}
  CRITIC -->|不达标且有预算| TARGET["针对无据论断定向补检索"] --> WRITE
  CRITIC -->|达标| DONE([综述 + 研究记忆写回])
```

---

## 5. 升级方案（按优先级）

优先级的判断依据：**先修会污染后续一切评估结果的缺陷，再加能力**。没有 P0，后面任何「更智能」的改动都无法被可靠地衡量。每项都写了解决的问题、怎么改、收益和代价。工作量是按一名熟悉代码的工程师估的人日。

### P0：修地基（建议 1–2 周内完成）

#### U0.1 修复三个已实测的正确性缺陷

- **解决**：P2（证据重复）、P3（小数切断）、P12（表格 id 冲突）。
- **怎么改**：
  - `core/agent/graph.py`：`evidence` 字段换成自定义 reducer，按 chunk id（或 `paper_id + block_id + 文本哈希`）合并；或者 researcher 节点只返回「state 里还没有的证据」。同时注意 `enumerate_evidence` 会就地改写 `Evidence.id`，建议改成**返回副本**，并在 `Evidence` 上新增 `chunk_id` 字段保留原始 id，避免改写后的 `e0` 在下一轮和新的 `e0` 混淆。
  - `core/index/chunker.py:42` 和 `core/verify/citation.py:24`：句子切分正则要求标点后面跟空白或结尾，并排除数字间的小数点与常见缩写（`e.g.`、`i.e.`、`et al.`、`Fig.`、`Eq.`）。例如 `(?<=[。！？])|(?<=[.!?])(?=\s+[A-Z一-鿿\[]|$)`。切分后用原文切片拼接，而不是 `" ".join`。修完需要**重新入库**。
  - `core/adapters/postgres_tables.py:97-101`：证据 id 用 `table:{paper_id}:{block_id}:{row_id}`。
- **收益**：数值类论断的 trust 回到真实水平；Writer prompt 缩短（已实测场景下 15 条 → 5 条）；为后续评测提供可信基线。
- **代价**：约 1–2 人日；需要重新索引全部论文；需要补单测（小数、缩写、跨轮去重）。

#### U0.2 真实的进度流式

- **解决**：P4。
- **怎么改**：
  - `core/agent/graph.py` 的 `ResearchGraphRunner` 新增 `astream_resume()`，内部用 `self._app.astream(None, cfg, stream_mode="updates")`，每个节点完成就产出一条事件（节点名 + 本节点新增的 trace）。
  - `apps/api/routers/research.py` 的 `/resume` 改成边跑边 `yield`；`POST /research` 同理（或直接废弃，统一走图）。
  - Writer 节点可以进一步用 `stream()` 逐 token 推送草稿（LangGraph 的 `stream_mode="messages"` 或自定义 `StreamWriter`）。
  - 前端 `research-progress.tsx` 已经按事件渲染，只要事件早到即可，改动很小。
- **收益**：体验提升最明显的一项；用户可以在早期发现计划跑偏并中止。
- **代价**：约 1–2 人日；SSE 中途出错时要补一个 `error` 事件。

#### U0.3 LLM 调用的重试、超时与降级

- **解决**：P9。
- **怎么改**：
  - 新增 `core/adapters/resilient_llm.py`：一个包装任意 `LLMClient` 的装饰器，提供指数退避重试（只对 429/5xx/超时重试）、单次超时、按模型档位降级（`opus → deepseek-pro → haiku`，顺序来自 `catalog.py` 的 tier）。在 `core/adapters/real.py:34` 包一层即可，业务代码不变。
  - `structured()` 解析失败时，把错误信息和原输出回传给模型做一次「修复 JSON」重试；再失败就返回 schema 的空实例并在 trace 中记录。
  - `ResearchCoordinator` / 图节点捕获 `RetrievalUnavailable`：单个子问题检索失败就记入 trace 并跳过，全部失败才终止。
  - checkpoint 从 `MemorySaver` 换成 `langgraph-checkpoint-postgres` 的 `AsyncPostgresSaver`（`deps.py:91-96` 传入），顺便解决重启丢失和多 worker 问题；同时在 `/research/resume` 校验 thread 归属（thread 元数据里存 user_id）。
- **收益**：长流程的成功率显著提升；失败时不再白付前面所有 token 的钱。
- **代价**：约 2–3 人日；降级会让同一请求可能由不同模型完成，需要在 trace 和计费里记录实际模型。

#### U0.4 并行化

- **解决**：P10。
- **怎么改**：`coordinator._research` 的子问题检索、`_reflect` 的信息点生成用 `asyncio.gather` + 信号量；`CitationVerifier._verify` 的逐句打分并行，重写阶段也可并行（彼此独立）。
- **收益**：典型 4 个子问题、30 句综述的场景，墙钟时间大致可降到原来的 1/3 左右（以实测为准）。
- **代价**：约 1 人日；并发会更快触到网关限流，必须和 U0.3 的退避重试一起上。

### P1：让 agent 真正「会想」（建议 3–5 周）

#### U1.1 覆盖度判定改成语义判定，信息点只生成一次

- **解决**：P1。
- **怎么改**：
  - Planner 一次输出子问题**和**它们的信息点（扩展 `schemas.py` 的 `PlanItem`，新增 `info_points: list[str]`、`intent`），用户在计划编辑器里能看到并修改；Reflector 不再每轮重新生成信息点。
  - 新增 `core/agent/coverage.py` 的 `NLICoverageJudge`：对每个信息点，先用 embedding 相似度从证据里取 top-3 候选，再调用现有的 `NLIModel` 端口（LLM 判官）判断是否能回答，返回「已覆盖 / 部分覆盖 / 未覆盖 + 理由」。通过 `ResearchCoordinator` 已有的 `is_covered` 注入点接入（`coordinator.py:60`），需要把它改成 async。
  - 未覆盖信息点生成补充查询时，让小模型把「信息点 + 子问题 + 已有证据摘要」改写成检索友好的英文查询（论文多为英文），解决中文信息点直接拿去检索的问题。
- **收益**：反思真正起作用：该停的时候停，不该停的时候针对性补检索；中文提问不再白跑满 3 轮。
- **代价**：每轮多 `信息点数 × 1` 次小模型调用（可批量成一次调用判多个点）；约 3 人日。

#### U1.2 Researcher 改为工具调用循环（ReAct）

- **解决**：P5。
- **怎么改**：
  - `core/ports.py` 的 `LLMClient` 增加 `chat(messages, *, tools, model) -> ChatResult`（带 `tool_calls`）；`litellm_client.py` 用 `litellm.acompletion(..., tools=...)` 实现；`fakes.py` 的 `FakeLLM` 支持脚本化 tool call，保证仍可离线单测。
  - 新增 `core/agent/tools.py`，定义一组以现有端口为后端的工具，每个工具都有 JSON Schema、超时和结果截断：

    | 工具 | 后端 | 用途 |
    |---|---|---|
    | `search_passages(query, collection?, paper_ids?, level?)` | `HybridRetriever` | 主检索，可指定粒度（L1 定位章节、L2 段落、L3 表格公式） |
    | `lookup_results(method?, dataset?, metric?)` | `TableStore`，需把 `query()` 改成结构化槽位查询 | 数值与对比 |
    | `expand_citations(paper_ids, direction)` | `GraphStore.expand` | 找相关工作；依赖 ingest 时对齐 Semantic Scholar id |
    | `read_section(paper_id, section_path)` | 按 payload 过滤取 L1 块 | 父块扩展：看到一个段落后读整节 |
    | `list_papers(collection)` / `paper_meta(paper_id)` | `PaperRegistry` | 了解库里有什么，避免问库外的东西 |

  - 新增 `core/agent/researcher.py`：每个子问题跑一个有上限的循环（例如最多 4 步工具调用、最多 N 条证据），系统提示词要求它先想好要找什么、再选工具、看到结果后决定继续还是结束；结束时输出「本子问题的证据列表 + 一段小结」。
  - 在 LangGraph 中把它做成子图，用 `Send` API 对每个子问题并行派发（见第 4 节图）。
- **收益**：这是「更智能」的核心一步：查询改写、多查询、按需读整节、数值问题走表格、相关工作走引用图，都由模型按情况决定。
- **代价**：最大的一项，约 1–1.5 周；每个子问题的 token 消耗会上升到原来的数倍，必须配合 U3.1 的预算控制；ReAct 循环的可测试性比固定流程差，需要用脚本化 FakeLLM 写轨迹测试，并在第 6 节的 agent 评测里跟踪。

#### U1.3 计划改为 DAG，并允许执行中重规划

- **解决**：P6。
- **怎么改**：
  - `schemas.py`：`PlanItem` 增加 `id`、`depends_on: list[str]`、`kind`（定义 / 方法枚举 / 对比 / 数值 / 时间线）。Planner 提示词给出几个学术场景的拆解示例。
  - 图里新增 `scheduler` 节点：按拓扑序把「依赖都已完成」的子问题派发给 Researcher；下游子问题的提示里带上上游子问题的小结（例如「上一步找到的方法有 PI、NTK、YaRN」）。
  - 新增 `replanner` 节点（在 reflector 之后）：根据覆盖缺口和中间发现，允许新增、删除、合并子问题，但每次重规划要在 trace 中记录原因，且总子问题数和轮数有上限。
  - 计划编辑器前端要支持显示依赖关系（可以先只读显示）。
- **收益**：「先枚举后对比」「先找基线再找改进」这类典型综述问题能被正确执行。
- **代价**：约 4–5 人日；计划可解释性要求更高，需要更好的前端展示。

#### U1.4 分段写作与证据预算

- **解决**：P7。
- **怎么改**：
  - `writer` 拆成两步：先由强模型基于子问题小结生成大纲（每节对应哪些子问题），再逐节写作，每节只给与它相关的证据。
  - 新增 `core/agent/evidence_select.py`：按节做证据选择——同一论文同一 block 只保留一条、MMR 去冗余、按 token 预算截断（预算按所选模型上下文窗口的一定比例设置）；数值对比节优先使用表格证据，并允许生成 Markdown 对比表。
  - `format_evidence`（`prompts.py:62-68`）补上论文标题和章节路径，现在只给了一个哈希形式的 `paper_id`，模型无法在正文里自然地说出「YaRN 论文第 4 节指出」。
- **收益**：长综述结构更清楚、引用更集中；单次 prompt 不再随证据量无限增长。
- **代价**：写作调用次数从 1 次变成「1 + 节数」次；约 3 人日。

#### U1.5 校验结果回流：Critic 与定向补检索

- **解决**：P8。
- **怎么改**：
  - Verifier 之后新增 `critic` 节点，检查三件事：无据句比例是否超过阈值；每个子问题是否在正文中被回答（用信息点逐条比对）；不同来源之间有没有相互矛盾的数值或结论。
  - 不达标且预算允许时，把无据论断转成定向检索请求（「找能支持 X 的证据」），交给 Researcher 一轮，再只重写受影响的段落；达不到就在正文里显式标注「证据不足」。
  - `CitationVerifier` 把重写后的句子回写到答案正文（按 claim 在原文中的位置替换），前端不需要再自己拼。
  - 重写调用显式传小模型（修复 `citation.py:93-95` 与注释不一致的问题），或者通过配置决定。
- **收益**：把「生成后校验」变成「校验驱动修正」的闭环，trust 和答案完整性同时提升。
- **代价**：最坏情况下多一轮检索加局部重写；必须有最大回流次数（建议 1 次）；约 3 人日。

### P2：多 agent 协作与记忆（建议在 P1 稳定后，3–4 周）

#### U2.1 Supervisor + 专职 agent

- **解决**：单一 Researcher 提示词既要懂检索又要懂数值和引用关系，提示词越来越长、行为越来越难控。
- **怎么改**：在 U1.2 的工具层之上，把 Researcher 拆成几个专职子图，由 Planner 产出的 `kind` 决定派给谁：
  - **文献检索员**：`search_passages` + `read_section`，负责定义、方法、结论类子问题；
  - **数值分析员**：`lookup_results` + 表格 L3 块，负责对比、排名，输出结构化对比表；
  - **引用关系探索员**：`expand_citations` + `paper_meta`，负责「相关工作」「演进脉络」；
  - **Critic**：即 U1.5，独立于写作者，最好用与写作者不同的模型，减少自我偏好。
  - LangGraph 里每个专职 agent 是一个子图，Supervisor 就是 U1.3 的 scheduler。
- **收益**：每个 agent 的提示词短而专，可以单独评测和替换模型（数值分析员可以用便宜模型）。
- **代价**：协作开销（agent 之间传小结要花 token）和调试复杂度明显增加。**只有在 U1.2 之后的评测显示单一 Researcher 在某类问题上明显吃亏时才值得做**，不建议提前上。

#### U2.2 记忆机制

- **解决**：P11。
- **怎么改**（按收益从高到低）：
  1. **会话记忆（多轮追问）**：后端新增会话表（Postgres，`core/db/schema.py`），`/query` 和 `/research/plan` 接收 `conversation_id`。开头加一个「问题改写」步骤：用小模型把「它和 PI 比呢？」这类追问结合前几轮改写成完整问题，再进入检索。前一轮的证据 id 可作为本轮的候选优先项。
  2. **研究记忆（跨任务复用）**：深度研究完成后，把「子问题 → 小结 + 证据 chunk id」写入一个按文献库划分的记忆集合（可以直接复用 Qdrant，新建一个 collection）。新研究的 Planner 先查相似子问题，命中且文献库没有新增论文时直接复用小结和证据，只做增量检索。注意文献库新增论文后要让相关记忆失效。
  3. **论文笔记**：入库时为每篇论文生成结构化摘要（问题、方法、数据集、主要结果、局限），作为增强版 L0 块入库，Planner 可以先读笔记再拆问题。这部分在 `core/index/chunker.py` 的 `_paper_chunk` 扩展。
  4. **用户偏好记忆**（关注领域、偏好的写作风格、常用文献库）：收益最低、隐私要求最高，放在最后，且必须让用户可见、可删除。
- **收益**：支持自然的追问；重复和相近的研究问题成本大幅下降。
- **代价**：会话改写有误改风险（需要在前端显示「理解为：……」）；研究记忆有过期一致性问题；约 1–1.5 周。

#### U2.3 入口路由智能化

- **解决**：路由只有正则，`QueryRouter` 的 LLM 兜底没实现（`router.py:55-57`），survey 意图也不会自动转深度研究（模块注释里这么说，但代码没做）。
- **怎么改**：规则判为 `factoid` 时用小模型复核；判为 `survey` 时前端提示「建议使用深度研究」；快速问答加一个「纠错回路」：证据不足或重排分数都很低时，自动改写查询再检索一次，仍不足才拒答（Corrective RAG 思路），改在 `core/qa.py:42-47`。
- **收益**：快速问答的召回率和拒答准确率提高；模式选择对用户更友好。
- **代价**：每次问答可能多一次小模型调用；约 2 人日。

### P3：可控性与可评测性（贯穿全程，和 P1 并行推进）

#### U3.1 预算控制

- 每次研究设置 token / 金额 / 墙钟时间预算（与套餐挂钩，`core/billing/plans.py`）。预算放在 `GraphState` 里，每个节点完成后扣减，路由函数在预算不足时直接转到写作。现有的 `usage.UsageAccumulator` 已经能实时拿到累计成本，接上即可。
- 这是 U1.2 / U1.5 / U2.1 能安全上线的前提。

#### U3.2 Agent 层评测与可观测

- 在 Langfuse 中为每个节点建 span（现在只有检索、校验和 LLM generation 有），记录轮数、工具调用序列、每节点成本。
- 评测除了最终答案质量（见 RAG 文档），还要看轨迹指标：计划质量（人工或 LLM 评分）、信息点覆盖率、平均轮数、工具调用次数、无效调用比例、每题成本和耗时。每个升级项上线前后都跑同一套题对比，避免「更复杂但没更好」。

#### U3.3 扩展人机协同

- 除计划确认外，可在 reflector 后增加可选中断：展示「目前找到的证据和缺口」，让用户补充指定论文或排除某些来源；最终答案也可以让用户对单句标「不对」，触发 U1.5 的定向修正。

### 5.1 路线图汇总

| 优先级 | 改进项 | 主要文件 | 估计工作量 | 依赖 |
|---|---|---|---|---|
| P0 | U0.1 修复证据去重 / 小数切分 / 表格 id | `graph.py`、`coordinator.py`、`chunker.py`、`citation.py`、`postgres_tables.py` | 1–2 天 | — |
| P0 | U0.2 真实进度流式 | `graph.py`、`routers/research.py`、前端 `research-progress.tsx` | 1–2 天 | — |
| P0 | U0.3 重试、降级、持久化 checkpoint | 新 `adapters/resilient_llm.py`、`real.py`、`deps.py` | 2–3 天 | — |
| P0 | U0.4 并行化 | `coordinator.py`、`citation.py` | 1 天 | U0.3 |
| P1 | U1.1 语义覆盖判定 | `schemas.py`、`coverage.py`、`coordinator.py`、`prompts.py` | 3 天 | U0.1 |
| P1 | U1.2 工具调用式 Researcher | `ports.py`、`litellm_client.py`、`fakes.py`、新 `agent/tools.py`、`agent/researcher.py`、`graph.py` | 1–1.5 周 | U0.3、U3.1 |
| P1 | U1.3 计划 DAG + 重规划 | `schemas.py`、`graph.py`、前端计划编辑器 | 4–5 天 | U1.2 |
| P1 | U1.4 分段写作 + 证据预算 | `graph.py`、新 `agent/evidence_select.py`、`prompts.py` | 3 天 | U0.1 |
| P1 | U1.5 Critic + 定向补检索 | `graph.py`、`citation.py` | 3 天 | U1.1 |
| P2 | U2.1 Supervisor + 专职 agent | `graph.py` 子图化 | 1–1.5 周 | U1.2、U1.3，且评测证明必要 |
| P2 | U2.2 会话 / 研究 / 论文笔记记忆 | `db/schema.py`、`routers/query.py`、`routers/research.py`、`chunker.py` | 1–1.5 周 | U0.3 |
| P2 | U2.3 入口路由 + 纠错回路 | `router.py`、`qa.py` | 2 天 | — |
| P3 | U3.1 预算控制 | `graph.py`、`billing/plans.py` | 2 天 | 与 U1.2 同步 |
| P3 | U3.2 Agent 评测与可观测 | `obs/langfuse.py`、`eval/` | 3 天 | 与 RAG 评测共用框架 |
| P3 | U3.3 扩展人机协同 | `graph.py`、前端 | 3 天 | U0.2 |

建议的落地节奏：**第 1–2 周**做完 P0 和 RAG 评测基线；**第 3–6 周**按 U1.1 → U1.4 → U1.2 → U1.5 → U1.3 的顺序推进（先做便宜且确定有效的，再做 ReAct 这种大改），每项都用评测集验证；**第 7 周以后**根据评测结果决定是否做 U2.1，记忆机制（U2.2）可以与 P1 并行由另一人推进。

---

## 附录：验证方法

验证脚本位于本次会话的共享笔记目录 `verify_findings.py`（不在项目内，未修改任何业务代码），在项目根目录用项目自带的虚拟环境运行：

```powershell
$env:SL_USE_DB="false"; $env:SL_CONTEXTUAL_CHUNK="false"; .venv\Scripts\python.exe <脚本路径>\verify_findings.py
```

全部基于内存 fake 实现，不调用任何外部 API。关键输出摘录：

```text
chunker._split_text -> ['YaRN reaches a perplexity of 3. 2 at 128K, e. g. on PG19. ...']
split_claims -> [('YaRN reaches a perplexity of 3.', []), ('2 at 128K .', ['e0']), ...]
numbers_grounded('perplexity of 3.2', 切分后文本) = False
'位置插值方法的困惑度'  covered=False
'YaRN 的训练成本'       covered=True
graph: rounds=3, coverage=0.00, evidence=15, 文本去重后=4
coordinator.run: rounds=3, evidence=5, 文本去重后=4
```
