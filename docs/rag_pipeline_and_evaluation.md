# ScholarLens RAG 全流程说明与评测方案

> 日期：2026-11-26　｜　范围：入库（`apps/api/routers/ingest.py`、`core/adapters/mineru_cloud.py`、`core/index/`）、检索（`core/retrieval/`、各存储 adapter）、生成与校验（`core/qa.py`、`core/llm/prompts.py`、`core/verify/citation.py`）、现有评测代码（`eval/`）
> 本文只做分析与设计，没有改动业务代码。标注「已实测」的结论用项目 `.venv` 跑过验证脚本（见同目录 `agent_architecture_and_upgrade.md` 附录），其余为代码阅读结论。描述的是**真实模式**（`SL_USE_REAL_ADAPTERS=1`）下的行为；fake 模式只用于测试。

---

## 0. 一页结论

- **流程**：MinerU 云解析 PDF → 归一化为 `PaperIR` → 四层切分（论文 / 章节 / 段落 / 表格公式图）+ 段落级上下文前缀 → 硅基流动 bge-m3 稠密向量 + 本地词法稀疏向量 → 写入 Qdrant 单一集合；表格另抽四元组写 Postgres，参考文献写 Neo4j。查询时规则判意图 → **四路并发召回**（dense / sparse / 表格 / 引用图，每路 100 条）→ **RRF 融合**取前 50 → **bge-reranker-v2-m3 重排**取前 10 → 编号 `e0…e9` 拼进 prompt → 流式生成 → 逐句 NLI 引用校验与重写。
- **混合检索和 rerank 都有**，但在真实模式下实际生效的只有 dense + sparse 两路：
  - 表格路用**整句问题**做 `ILIKE '%问题%'`（`postgres_tables.py:86-93`），自然语言问题几乎匹配不到；
  - 引用图路需要 `Query.seed_papers`，而这个字段**全代码库从未被赋值**，加上 MinerU 不返回 Semantic Scholar id，Neo4j 里也没有引用边；
  - sparse 编码器只认 ASCII 字母数字，**中文查询的稀疏向量是空的**（已实测 `encode('位置插值的困惑度') -> {}`），中文提问时实际只剩 dense 一路。
- **影响质量的已实测缺陷**：段落切分把小数切断（`3.2` 入库后成了 `3. 2`），引用校验的数值规则因此误判；同一节只有一个段落时 L1 章节块和 L2 段落块内容重复，两条都会进入 top-10。
- **现有评测框架**（`eval/`）有指标函数、消融矩阵定义和 runner，但不能直接用来做可信评测：`citation_precision` 拿系统内部编号 `e0` 和标注的 chunk id 比较，**正确答案也得 0 分**（已实测）；`recall_at_k` 写了没被调用；CLI 固定用 fake 容器；消融开关没有接到任何组件上。
- **评测方案要点**：检索层看 Recall@k / Hit@k / MRR / nDCG@k / 上下文精确率与召回率；生成层看忠实度（幻觉率）/ 答案相关性 / 答案正确性 / 引用精确率与召回率 / 数值准确率 / 拒答准确率 / 可信度校准。数据集由「公开集映射（QASPER、SciFact）+ 人工标注 150 题 + LLM 合成并人工抽检」组成，**gold 证据锚定到 `(paper_id, block_id, 原文片段)` 而不是 chunk id**，这样换切分参数时标注不失效。以自建评测为主（复用 `eval/` 和 ports），RAGAS 作为交叉校验。消融分「只评检索（便宜，可大范围扫参数）」和「端到端（贵，小规模）」两档，用配对 bootstrap 给出置信区间，最后接成 `python -m eval.cli` 子命令 + Makefile 目标 + CI 冒烟门禁。

---

# 第一部分：当前 RAG 全流程

## 1. 总体数据流

```mermaid
flowchart TD
  subgraph 离线入库
    PDF["PDF 上传<br/>POST /ingest/upload"] --> PARSE["MinerU 云解析<br/>content_list.json"]
    PARSE --> IR["PaperIR<br/>标题/摘要/blocks/参考文献"]
    IR --> CHUNK["四层切分 L0-L3"]
    CHUNK --> CTX["L2 上下文前缀<br/>小模型，并发 5"]
    CTX --> EMB["bge-m3 dense 1024 维<br/>+ 词法 sparse"]
    EMB --> QD[("Qdrant 集合 scholarlens")]
    IR --> TAB["表格 → 四元组<br/>强模型抽取"] --> PG[("Postgres result_rows")]
    IR --> REF["参考文献"] --> NEO[("Neo4j<br/>实际无边")]
  end

  subgraph 在线问答
    Q["问题"] --> INTENT["规则意图分类"]
    INTENT --> QEMB["查询向量化"]
    QEMB --> P1["dense top100"]
    QEMB --> P2["sparse top100"]
    INTENT -->|numeric| P3["表格 ILIKE"]
    INTENT -->|seed_papers 非空| P4["引用图扩展 + dense"]
    P1 & P2 & P3 & P4 --> RRF["RRF k=60 → 前 50"]
    RRF --> RR["bge-reranker-v2-m3 → 前 10"]
    RR --> ASM["编号 e0..e9 + 拼接证据块"]
    ASM --> GEN["LLM 流式生成（要求 [eid]）"]
    GEN --> VER["逐句 NLI 校验 + 数值规则 + 重写"]
    VER --> OUT["答案 + trust + claims + 证据坐标"]
  end
  QD -.-> P1 & P2 & P4
  PG -.-> P3
  NEO -.-> P4
```

## 2. 文档加载与解析

| 项目 | 说明 | 源码 |
|---|---|---|
| 入口 | `POST /ingest/upload`，逐个文件**同步**执行解析 → 配额检查 → 索引 → 存原件 → 登记。Celery 版流水线存在但 API 没有使用 | `apps/api/routers/ingest.py:26-67`；`apps/worker/celery_app.py:20-46` |
| 解析器选择 | 有 `SL_MINERU_API_TOKEN` 用云端 MinerU，否则用本地 MinerU；**本地版是未实现的骨架**（直接 `NotImplementedError`） | `core/adapters/real.py:60-62`；`core/adapters/mineru_parser.py:40-49` |
| 云解析流程 | 申请上传链接 → PUT 上传 → 每 3 秒轮询，最长 600 秒 → 下载 zip 取 `*_content_list.json` | `core/adapters/mineru_cloud.py:194-276`（参数在 `199-203`） |
| 模型版本 | `SL_MINERU_MODEL_VERSION=vlm` | `core/config.py:55` |
| paper_id | PDF 字节 SHA-256 的前 16 位，同一文件重复上传天然幂等 | `mineru_cloud.py:262` |
| 归一化 | `content_list_to_paper_ir`：第一个 1 级标题为论文标题；按章节编号（`2`、`2.1`、`A.1`）维护章节栈；`Abstract` 标题下的正文作摘要；标题与第一个章节之间的文字当作者；页眉页脚页码旁注丢弃；表格保留 HTML 与表题；图用图注（或 VLM 描述）作内容；代码块当正文；公式去掉 `$$` | `mineru_cloud.py:75-176`（跳过类型 `32`，章节层级 `59-62`） |
| 坐标 | bbox 保留 MinerU 的 0–1000 归一化坐标，页码从 1 开始，供前端高亮 | `mineru_cloud.py:48-52`；`core/ingest/schema.py:18-29` |
| 参考文献 | 只取原文字符串和最后出现的年份，**`s2_paper_id` 永远为空** | `mineru_cloud.py:69-72` |
| 存储 | PDF 原件写对象存储（真实模式下当前仍是内存 fake，重启丢失）；论文登记表是内存实现 | `ingest.py:46-55`；`core/container.py:76-77`；`docs/modification.md`「已知限制」 |

## 3. 切分策略

实现类：`MultiGranularityChunker`（`core/index/chunker.py:67-174`），由 `Indexer` 调用（`core/index/indexer.py:55-62`）。

| 层级 | 内容 | 长度控制 | 源码 |
|---|---|---|---|
| L0 论文 | 标题 + 摘要 | 无 | `chunker.py:83-91` |
| L1 章节 | 同一 `section_path` 下所有 text 和 caption 块直接拼接；无章节路径的块不生成 L1 | **无上限**（整节原文） | `chunker.py:93-113` |
| L2 段落 | 每个 text 块单独按句子切，单片不超过 `chunk_tokens=400`（估算 token：中文按字、英文约 4 字符 1 token）；**不跨块合并、无重叠** | ≤ 400 估算 token | `chunker.py:115-131`；`_split_text` `38-57`；`estimate_tokens` `27-31` |
| L3 元素 | 每个 table / equation / figure 块一条，表格是 HTML，图用图注 | 无 | `chunker.py:132-143` |

**Contextual Chunking**：对每个 L2 块调用小模型生成 50–100 字的背景说明（出自哪篇论文哪一节、在讨论什么），拼在正文前作为 `indexed_text` 参与 embedding 与稀疏编码（`chunker.py:60-64`、`146-169`；`core/domain.py:49-52`）。开关与参数：`SL_CONTEXTUAL_CHUNK=true`、`SL_CONTEXTUAL_CONCURRENCY=5`、`SL_CONTEXTUAL_TIMEOUT=30`（`core/config.py:19-21`）。单个失败只是该块没有前缀。前缀**不存入 payload**，交给 LLM 的证据里看不到它。

**问题**：

1. **小数被切断（已实测）**：句子切分正则 `(?<=[。！？.!?])\s*` 在任何句点后都切，切完又用空格拼回，`3.2` 变成 `3. 2`，`e.g.` 变成 `e. g.`。所有 L2 段落都受影响，而数值问答主要依赖 L2。
2. **L1 与 L2 内容重复（已实测）**：一节只有一个段落时，L1 和 L2 文本几乎相同，检索 top-5 里同时出现 `p1:L1:0` 和 `p1:L2:0`。四层在同一集合里检索、没有按层过滤或去重。
3. **L1 无长度上限**：长章节可能超过 embedding 模型的输入上限（bge-m3 为 8192 token）而被服务端截断或报错（未实测，属于风险）。
4. **MinerU 的 text 块常常很短**（一段话甚至一行），L2 不跨块合并，会产生大量过短的块，语义不完整。

## 4. Embedding

| 项目 | 说明 | 源码 |
|---|---|---|
| 稠密向量 | 硅基流动 `/embeddings`，模型 `BAAI/bge-m3`，1024 维。一篇论文的**所有块在一次请求里发出** | `core/adapters/siliconflow.py:22-54`；`config.py:43` |
| 稀疏向量 | 本地 `LexicalSparseEncoder`：正则 `[a-z0-9]+(?:[-_][a-z0-9]+)*` 分词，权重为 BM25 词频饱和 `tf·(k1+1)/(tf+k1)`，`k1=1.5`，token id 为 md5 取模 2²⁰。**没有 IDF、没有停用词、不处理中文** | `core/adapters/bm25_sparse.py:16-36` |
| 缓存 | `SL_CACHE_ENABLED=1` 时按「模型名 + 文本哈希」在 Redis 缓存 (dense, sparse) | `core/adapters/cached_embedder.py:21-62`；`real.py:65-73` |
| 查询侧 | 与文档侧同一个 embedder，查询**不加** bge-m3 推荐的指令前缀（bge-m3 本身不强制要求） | `core/retrieval/hybrid.py:81-85` |
| 备选 | 本地 `BGEM3Embedder` 能给出 bge-m3 学习型稀疏权重，但只在可选依赖里，真实容器没有接它 | `core/adapters/bge.py:15-40` |

另外，`pyproject.toml` 声明了 `rank-bm25` 依赖，但代码里没有使用。

## 5. 向量库与索引

| 项目 | 说明 | 源码 |
|---|---|---|
| 向量库 | Qdrant，单一集合 `scholarlens`，命名向量 `dense`（余弦，1024 维）+ `sparse`（未开启 IDF modifier） | `core/adapters/qdrant_store.py:16-50` |
| 点 id | `uuid5(chunk_id)`，重复入库覆盖写 | `qdrant_store.py:146-150` |
| payload | `chunk_id`、`paper_id`、`level`、`text`（不含前缀）、`section_path`、`collection`、`provenance` | `qdrant_store.py:69-77` |
| 过滤 | 支持 `paper_id`、`paper_ids`、`collection`；没有建 payload 索引；`level`、年份、会议不能过滤 | `qdrant_store.py:82-104` |
| 多租户 | `collection` 只是文献库名，所有用户共享同一个 Qdrant 集合 | `docs/modification.md`「已知限制」 |
| 表格库 | Postgres `result_rows(method, dataset, metric, value, paper_id, block_id)`；重新入库先按论文删除 | `core/adapters/postgres_tables.py:15-77`；`indexer.py:66-73` |
| 引用图 | Neo4j `(:Paper)-[:CITES]->(:Paper)`，但因为没有 `s2_paper_id`，只写入孤立的论文节点 | `core/adapters/neo4j_graph.py:29-50`；`indexer.py:76-82` |

## 6. 检索

### 6.1 意图路由

`classify_rule`（`core/retrieval/router.py:35-46`）按正则把问题分成 `paper_specific / survey / numeric / factoid`。意图对检索的**唯一影响**是：`numeric` 时启用表格路。`QueryRouter` 的 LLM 兜底只声明了参数、没有实现（`router.py:49-57`）。

### 6.2 混合检索 `HybridRetriever.retrieve`（`core/retrieval/hybrid.py:108-170`）

1. **查询向量化**：失败抛 `RetrievalUnavailable`（`111-113`）。
2. **四路并发召回**（`asyncio.gather`，每路超时 `SL_RETRIEVAL_PATH_TIMEOUT=15` 秒，`config.py:23`；`recall_limit=100`，`hybrid.py:59`）：

   | 路 | 启用条件 | 实现 | 真实模式下是否有效 |
   |---|---|---|---|
   | dense | 总是 | Qdrant 稠密检索 | 有效 |
   | sparse | 总是 | Qdrant 稀疏点积 | 英文有效；**中文查询为空向量** |
   | table | 意图为 numeric | `PostgresTableStore.query`：`method/dataset/metric ILIKE '%整句问题%'`，最多 50 行 | **几乎无效**（要求某个字段包含整句问题） |
   | graph | `seed_papers` 非空 | 引用图 1 跳扩展后在邻居论文里做 dense | **从不触发** |

3. **容错**：某一路失败记日志和 Prometheus 指标后按空结果处理；所有启用的路都失败才抛错（`130-150`）。
4. **RRF 融合**：`score = Σ 1/(k + rank)`，`k=60`，同 id 合并，取前 `fuse_top=50`（`25-42`、`154`）。
5. **重排**：硅基流动 `/rerank`，模型 `BAAI/bge-reranker-v2-m3`，`top_n = Query.top_k = 10`（`siliconflow.py:57-96`；`core/domain.py:71`）。重排只看 `chunk.text`，看不到上下文前缀。
6. **没有父块扩展**：模块注释写了「父块扩展」（`hybrid.py:1`），但代码没有实现。

### 6.3 证据过滤与拒答

快速问答只保留 `score > 0` 的证据（`core/qa.py:46`，`min_score=0.0`），证据数少于 `min_evidence=1` 才拒答（`qa.py:54-61`）。重排分数几乎总是正数，所以**实际上只有召回为空才会拒答**，「证据不相关」不会触发拒答。

## 7. 上下文组装

- `enumerate_evidence` 按重排顺序把证据 id 就地改成 `e0…e9`（`core/agent/coordinator.py:185-190`）。
- `format_evidence` 渲染为每行 `[e0] (paper_id) 正文`（`core/llm/prompts.py:62-68`）。只给了哈希形式的 `paper_id`，**没有论文标题、章节路径、页码**；没有 token 预算控制；L1/L2 重复内容会同时出现。

## 8. 生成

| 链路 | 提示词 | 模型 | 源码 |
|---|---|---|---|
| 快速问答 | 系统提示 `QA_SYSTEM_PROMPT`（只依据证据、每个论断后标 `[eid]`、证据不足要拒答）+ 用户提示 `QA_PROMPT` | 用户所选模型，默认强模型（`opus`） | `prompts.py:38-46`；`qa.py:80-87` |
| 深度研究写作 | `WRITE_PROMPT`（每个论断标 `[eid]`、不编造、证据不足写「现有文献未覆盖」） | 同上 | `prompts.py:22-34` |

调用经 `MultiGatewayLLM → LiteLLMClient`，OpenAI 兼容网关时自动加 `openai/` 前缀（`core/adapters/litellm_client.py:39-44`）；没有显式设置 temperature，用网关默认值；流式时开启 `include_usage` 计量。

## 9. 生成后的引用校验

`CitationVerifier.verify`（`core/verify/citation.py:77-111`）：

1. `split_claims` 按中英文句末标点切句，抽出 `[e1]`、`[e1][e2]`、`[e1, e2]` 形式的引用（`28-41`）。**同样会把小数和缩写切开（已实测）**。
2. 每句只在它引用的证据里做 NLI，取最高蕴含概率（`65-75`）。默认 NLI 是 `LLMJudgeNLI`：小模型输出 0–1 支持度，并发 8（`core/adapters/llm_nli.py:19-55`）。
3. 判定通过：概率 ≥ 0.5 **且** 句中每个数字都在最佳证据里出现（`44-50`、`88-89`）。
4. 不通过则依据最佳证据重写一次再判（`92-102`）；重写结果只体现在 `claims`，不回写答案正文。
5. `trust = 通过的引用句数 / 带引用的句数`，无引用的句子不计（`107-109`）。
6. 每个论断附上最佳证据的 `provenance`（页码 + bbox），前端据此高亮（`104-105`）。

## 10. 关键参数速查

| 参数 | 默认值 | 位置 |
|---|---|---|
| L2 块大小 | 400 估算 token，无重叠 | `chunker.py:72` |
| 上下文前缀并发 / 超时 | 5 / 30 秒 | `config.py:20-21` |
| embedding 模型 / 维度 | `BAAI/bge-m3` / 1024 | `config.py:43`；`qdrant_store.py:23` |
| 稀疏编码 k1 / 哈希空间 | 1.5 / 2²⁰ | `bm25_sparse.py:17`、`25` |
| 每路召回数 | 100 | `hybrid.py:59` |
| 每路超时 | 15 秒 | `config.py:23` |
| RRF k / 融合后保留 | 60 / 50 | `hybrid.py:25`、`60` |
| 重排模型 / 最终 top_k | `BAAI/bge-reranker-v2-m3` / 10 | `config.py:44`；`domain.py:71` |
| 拒答阈值 | score > 0，至少 1 条 | `qa.py:32-33` |
| NLI 阈值 / 判官并发 | 0.5 / 8 | `citation.py:59`；`llm_nli.py:36` |
| 深度研究最大轮数 / 覆盖度目标 | 3 / 0.8 | `coordinator.py:58-59` |

## 11. RAG 侧问题汇总（按影响排序）

| # | 问题 | 依据 | 建议 |
|---|---|---|---|
| R1 | 小数与缩写被切分正则切断，影响证据文本和引用校验 | 已实测 | 修正正则并用原文切片拼接；重新入库 |
| R2 | 中文查询没有稀疏向量 | 已实测 | 稀疏编码加中文分词（jieba 或 bge-m3 学习型稀疏），或查询先翻译/改写成英文 |
| R3 | 表格路用整句 ILIKE，基本无效 | 代码阅读（`postgres_tables.py:86-93`）；fake 实现用分词求交，所以单测发现不了 | 先用小模型从问题中抽 `(method, dataset, metric)` 槽位再查；或给四元组文本建向量 |
| R4 | 引用图路从不触发 | 代码阅读（`seed_papers` 无赋值，图无边） | 入库时用标题检索 Semantic Scholar/OpenAlex 对齐 id；检索时把 top 证据所在论文作为种子 |
| R5 | L1/L2 重复、L1 无长度上限、L2 块过短 | 已实测（重复） | L1 改成章节摘要或只用于定位；L2 在同一节内合并相邻短块并加 10–15% 重叠；融合后按 `(paper_id, block_id)` 去重 |
| R6 | 拒答实际只看召回是否为空 | 代码阅读 | 用重排分数的校准阈值或 LLM 可答性判断 |
| R7 | 证据缺少标题/章节/页码，上下文前缀不进 prompt | 代码阅读 | `format_evidence` 补元数据；payload 存前缀 |
| R8 | 没有父块扩展 | 代码阅读 | 命中 L2 后按需带上相邻块或所在节 |

这些问题会直接影响评测结果，建议**先建立评测基线，再逐项修复并用评测量化收益**；其中 R1 属于正确性缺陷，可以先修。

---

# 第二部分：RAG 评测方案

## 12. 目标与原则

1. **分层**：检索、生成、引用校验分开评测，出了问题能定位是哪一层。
2. **可复现**：固定语料快照（解析结果落盘）、固定题集版本、固定模型与 temperature=0、记录配置哈希；每次运行产出一份带配置的 JSON 报告。
3. **标注与切分解耦**：gold 证据锚定到原文位置，换切分参数后标注依然有效，消融才有意义。
4. **评委独立**：做评判的 LLM 不使用系统自己的引用判官配置，最好与生成模型不同家族，减少自我偏好；评委本身要用人工标注做一致性校准。
5. **先便宜后昂贵**：只评检索不需要调生成模型，可以大范围扫参数；端到端评测只在少量候选配置上跑。

## 13. 现有评测代码的状况

| 文件 | 现状 | 问题 |
|---|---|---|
| `eval/metrics.py` | `recall_at_k`、`answer_token_f1`、`citation_precision/recall`、`refusal_correct` 纯函数 | 分词只认 ASCII（`_TOKEN`）：中文字符被丢掉，纯中文的预测和参考答案都变成空，`answer_token_f1` 直接返回 1.0（`metrics.py:31-32`），中英混合时只比较英文和数字；缺 MRR、nDCG、忠实度等 |
| `eval/runner.py` | 对每题调 `qa.answer()`，算答案 F1、引用精确率、拒答准确率 | **引用精确率计算错误（已实测）**：预测对是 `(句子, "e0")`，gold 对是 `(句子, chunk_id)`，两者永远不相交，正确引用也得 0；`recall_at_k` 未使用；不支持 `collection` 过滤 |
| `eval/dataset.py` | JSONL：`qid, question, gold_answer, gold_evidence_ids, answerable` | gold 证据绑定 chunk id，换切分就失效；没有题型、语言、文献库字段 |
| `eval/ablation.py` | 7 行消融矩阵（B0 → +Agent） | 开关没有接到任何组件，需要调用方自己实现 `build_qa` |
| `eval/cli.py` | `python -m eval.cli dev.jsonl` | 固定 `build_container()`（全 fake），无法评真实系统 |
| `apps/api/routers/eval.py` | `/eval/ablation-matrix`、`/eval/runs` | `/runs` 返回空列表占位 |

## 14. 指标体系

记号：对问题 *q*，系统返回排好序的证据列表 *R = [r₁…r_K]*；gold 证据集合 *G*（每条是一个原文区间）；`rel(r)` 表示 *r* 与某条 gold 区间重叠（字符区间重叠率 ≥ 0.5，或同一 `block_id`），分级相关度 `g(r) ∈ {2: 直接回答, 1: 部分相关, 0: 无关}`。

### 14.1 检索层

| 指标 | 定义 | 说明 |
|---|---|---|
| Recall@k | 前 k 条覆盖到的 gold 证据数 / gold 总数 | 主指标，k ∈ {5, 10, 20, 50}；k=50 衡量「融合后、重排前」的召回上限 |
| Hit@k | 前 k 条中至少有 1 条相关则为 1 | 对只有 1 条 gold 的题更直观 |
| MRR | 第一条相关证据排名的倒数，取平均 | 衡量重排效果 |
| nDCG@k | `DCG@k = Σ (2^{g(rᵢ)} − 1) / log₂(i+1)`，除以理想排序的 IDCG | 用分级相关度，区分「直接回答」和「沾边」 |
| 上下文精确率 | 前 k 条中相关证据的比例；RAGAS 版本按排名加权（`Σ precision@i · rel(rᵢ) / 相关数`） | 低说明给生成模型的噪声多 |
| 上下文召回率 | gold 答案拆成若干陈述，能在前 k 条证据中找到依据的陈述比例（LLM 判定） | 不依赖证据标注，只依赖参考答案，适合合成数据 |
| 冗余率 | 前 k 条中与更靠前证据重复（同 block 或文本相似度 > 0.9）的比例 | 专门用来量化 L1/L2 重复问题 |
| 分路贡献 | 只开 dense / 只开 sparse / 双路时的 Recall@50 | 定位哪一路在拖后腿 |
| 延迟 | 检索 p50 / p95 | 来自 Langfuse span 或本地计时 |

### 14.2 生成层

| 指标 | 定义 | 实现方式 |
|---|---|---|
| 忠实度 / 幻觉率 | 答案拆成原子论断，能被**提供给模型的证据**支持的比例；幻觉率 = 1 − 忠实度 | 独立评委 LLM，逐论断判「支持 / 不支持 / 矛盾」 |
| 答案相关性 | 答案是否切题、是否回答了问题的每个部分（1–5 分） | 评委 LLM；也可用 RAGAS 的「从答案反推问题再算相似度」做交叉验证 |
| 答案正确性 | 与参考答案的一致性 | 短答案：token F1 / 精确匹配（中文按字或分词）；长答案：参考答案拆要点，计算**要点召回率**和**错误要点数** |
| 数值准确率 | 数值题中，答案数值与 gold 一致（相对误差 < 1%，单位一致）的比例 | 规则抽取 + 评委复核 |
| 引用精确率 | 带引用的论断中，引用证据确实支持该论断的比例 | 评委 LLM 对 `(论断, 被引证据)` 判定；**不要和系统内的 trust 用同一个判官配置** |
| 引用召回率 | 需要引用的事实性论断中，带了**正确**引用的比例 | 同上 |
| 引用覆盖率 | 事实性句子中带有引用的比例 | 规则 |
| 引用定位准确率 | 引用证据与 gold 证据区间重叠的比例 | 有证据标注的题才能算 |
| 拒答准确率 | 可答题不拒答、不可答题拒答的比例；分别报告误拒率和应拒未拒率 | 规则判定是否拒答 |
| trust 校准 | 系统输出的 `trust` 与评委忠实度之间的 Spearman 相关；按 trust 分桶的期望校准误差（ECE） | 检验引用校验模块本身是否可靠 |
| 成本与延迟 | 每题 token、人民币成本（`core/llm/usage.py`）、首 token 时间、总时间 | 现有计量直接可用 |

### 14.3 深度研究（多跳）补充指标

信息点覆盖率（参考要点在综述中被覆盖的比例）、子问题计划质量（评委 1–5 分）、平均轮数、每题成本。这部分和 agent 升级共用，详见 `agent_architecture_and_upgrade.md` 的 U3.2。

## 15. 评测数据集构建

### 15.1 语料快照

- 选一个学术主题建**固定语料库**，建议 30–50 篇，例如「长上下文大模型」（RoPE、Position Interpolation、NTK-aware、YaRN、LongLoRA、LongBench、Ring Attention 等），加上项目里已有的 `paper.pdf`、`paper2.pdf`。主题集中可以自然产生对比题和多跳题。
- 每篇只用 MinerU **解析一次**，把 `PaperIR` 存成 `eval/corpus/<paper_id>.json`，之后所有实验都从这里重新切分入库。这样能排除解析的随机性，也省钱。
- 再选 5–10 篇无关领域论文作为干扰项，检验检索的抗干扰能力，也用于构造不可答题。

### 15.2 三种来源

| 来源 | 规模建议 | 做法 | 适合评什么 |
|---|---|---|---|
| 公开集映射 | QASPER 抽 100–200 题；SciFact 抽 100 条 | QASPER 是 NLP 论文问答，带证据段落和「不可答」标记：下载对应论文 PDF 入库，用模糊文本匹配把证据段落映射到 `block_id`。SciFact 是科学论断 + 支持/反驳证据句，正好用来单独评测**引用校验器**（NLI 判官的准确率） | 检索、答案正确性、拒答、校验器 |
| 人工标注 | 150 题起步（dev 100 + test 50） | 按 15.3 的题型配额出题，标注参考答案、gold 证据（`paper_id + block_id + 原文引用`）、要点列表、是否可答。20% 双人标注，计算一致性（Cohen's κ ≥ 0.7 才算合格的标注规范） | 全部指标，作为最终裁决集 |
| LLM 合成 | 300–500 题，人工抽检 20% | 见 15.4 | 扩大检索评测样本量、做消融 |

### 15.3 学术场景题型与配额

| 题型 | 示例 | 占比 | 主要考察 |
|---|---|---|---|
| 事实型 | 「Position Interpolation 把位置索引按什么比例缩放？」 | 20% | 单段召回 |
| 数值型 | 「YaRN 在 PG19 上 128k 长度的困惑度是多少？」 | 15% | 表格路、L3 块、数值校验 |
| 指定论文 / 指定位置 | 「这篇论文表 3 的实验设置是什么？」「公式 2 中的 β 是什么？」 | 10% | 过滤、L3 块 |
| 方法原理 | 「NTK-aware 插值为什么能避免高频信息丢失？」 | 15% | 多段综合、忠实度 |
| 对比型 | 「PI 与 YaRN 在微调成本上有何区别？」 | 15% | 跨论文召回、多跳 |
| 综述 / 演进 | 「梳理 RoPE 外推方法从 2023 年到现在的演进」 | 10% | 深度研究 agent |
| 跨语言 | 用中文问英文论文的内容 | 10%（可与上面各类交叉） | 稀疏路中文问题、改写 |
| 不可答 | 语料中不存在的方法、或论文没报告的数值 | 10% | 拒答 |

### 15.4 LLM 合成流程

1. **按块出题**：对每个 L2/L3 块（或相邻 2–3 块），让强模型生成 1–2 个「只能用这段内容回答」的问题 + 答案 + 原文引用片段。提示中要求避免出现「本文」「这段」这类脱离上下文就无法理解的指代。
2. **多跳题**：随机配对同主题不同论文中的两个块，让模型出需要同时用到两块的对比题。
3. **跨语言**：把一部分问题翻译成中文，答案保持不变。
4. **不可答题**：把问题里的方法名、数据集或数值替换成语料中不存在的，再确认确实无法回答。
5. **过滤**：
   - 可答性检查：另一个模型**只看原文片段**能否答对，答不对就丢弃；
   - 去重：问题之间 embedding 相似度 > 0.9 去重；
   - 难度分层：用 BM25 检查，问题与原文词面重叠过高的标为「简单」，统计时分开报告，避免合成题全是词面匹配题而高估系统；
   - **不要**用本系统检索能否命中来过滤，否则会把系统找不到的难题全部筛掉，评测结果系统性偏高。
6. **人工抽检** 20%：不合格率超过 15% 就回头改出题提示词再生成。

### 15.5 数据格式

在现有 JSONL 基础上扩展（`eval/dataset.py` 保持向后兼容，旧字段继续可读）。下例只示意格式，id、数值和引文都是占位，不代表论文中的真实结果：

```json
{
  "qid": "lc-num-0012",
  "question": "YaRN 在 PG19 上 128k 长度的困惑度是多少？",
  "lang": "zh",
  "type": "numeric",
  "collection": "eval-longctx",
  "answerable": true,
  "gold_answer": "<标注者从原文抄录的数值及条件>",
  "key_points": ["<数值>", "评测长度 128k", "<缩放因子等条件>"],
  "gold_evidence": [
    {"paper_id": "<paper_id>", "block_id": "<paper_id>:b57",
     "quote": "<原文中包含该数值的句子>", "grade": 2}
  ],
  "source": "human",
  "split": "test"
}
```

## 16. 工具与框架选型

**建议：自建评测为主，RAGAS 作为交叉校验，Langfuse 记录实验。**

| 选项 | 优点 | 缺点 | 用法 |
|---|---|---|---|
| 自建（扩展 `eval/`） | 直接复用 ports 和 fake，离线可测；能做学术场景特有的指标（数值准确率、引用定位、trust 校准）；评委提示词可控、可版本化 | 要自己写评委提示词并校准 | 主框架 |
| RAGAS | 忠实度、上下文精确率/召回率、答案相关性有现成实现，业界可比 | 默认提示词偏英文；版本迭代快、接口常变；评委模型要通过 LiteLLM 适配 | 每次大版本评测时对同一批结果再算一遍，看两套指标的趋势是否一致 |
| Langfuse Datasets / Experiments | 项目已接入 Langfuse；每次评测运行可关联到完整 trace，方便看 bad case | 依赖 Langfuse 服务 | 记录与回看 |

**LLM 评委的要求**：

- 评委模型与被测生成模型尽量**不同家族**（例如生成用 Claude，评委用 DeepSeek，或反之）；至少不能与系统内引用判官使用同一模型和同一提示词。
- 全部用 `structured()` 输出 JSON（判定 + 理由），temperature=0。
- **校准**：从人工标注集抽 100 个 `(论断, 证据)` 对，人工判定支持与否，评委与人工的一致率 ≥ 85% 才启用；不达标就改提示词或换模型。SciFact 也可以拿来校准。
- 评委提示词和模型 id 写进报告，任何改动都视为新的评测版本，不和旧结果直接比较。

忠实度评委提示词示例：

```text
你是严格的事实核查员。下面给出若干「证据」和一条「论断」。
只根据证据判断论断是否成立，不要使用外部知识。
- supported：证据明确支持论断的全部内容（含数值、对象、条件）
- partial：只支持一部分，或缺少关键限定条件
- unsupported：证据没有提到
- contradicted：证据与论断矛盾
输出 JSON：{"label": "...", "reason": "一句话理由"}

证据：
{evidence}

论断：{claim}
```

## 17. 消融实验设计

### 17.1 两档评测

| 档位 | 内容 | 成本 | 题量 |
|---|---|---|---|
| 检索档 | 只跑 `HybridRetriever`，算 14.1 的指标 | 只花 embedding 和重排费用；入库变体需要重新切分和向量化 | 全部题（含合成题） |
| 端到端档 | 检索 + 生成 + 校验 + 评委 | 生成和评委的 LLM 费用 | 人工集 + 抽样合成题，约 150–200 题 |

### 17.2 因子与取值

基线 = 当前默认配置。**单因子变化**为主，在影响最大的两三个因子上再做小网格。

| 因子 | 取值 | 改哪里 | 档位 |
|---|---|---|---|
| L2 块大小 | 200 / 400（基线）/ 800 | `MultiGranularityChunker(chunk_tokens=)` | 检索 |
| 块重叠 / 短块合并 | 无（基线）/ 合并同节短块 + 15% 重叠 | 需在 chunker 新增参数 | 检索 |
| 入库层级 | 全部（基线）/ 仅 L2+L3 / L2+L3+L0 | 入库时过滤层级 | 检索 |
| Contextual 前缀 | 开（基线）/ 关 | `SL_CONTEXTUAL_CHUNK` | 检索 |
| 检索路 | dense+sparse（基线）/ 仅 dense / 仅 sparse / sparse 加中文分词 | `HybridRetriever` 增加开关 | 检索 |
| RRF k | 20 / 60（基线）/ 100 | `rrf_fuse(k=)` | 检索 |
| 每路召回数 / 融合保留数 | 50/25、100/50（基线）、200/100 | `recall_limit`、`fuse_top` | 检索 |
| 重排 | 开（基线）/ 关（直接取 RRF 前 k） | 注入一个直通的 `NoopReranker` | 检索 + 端到端 |
| 最终 top_k | 5 / 10（基线）/ 20 | `Query.top_k` | 检索 + 端到端 |
| 引用校验 | 开（基线）/ 关；阈值 0.3 / 0.5 / 0.7 | `CitationVerifier(threshold=)` | 端到端 |
| 生成模型 | opus / haiku / deepseek | 请求参数 `model` | 端到端 |
| 修复项 | R1 小数切分、R2 中文稀疏、R3 表格槽位、R5 去重 | 各自的修复分支 | 两档都跑，量化每项修复的收益 |

现有 `eval/ablation.py` 的累加式矩阵（B0 → +Layout → +Contextual → +Hybrid → +Rerank → +Verify → +Agent）保留，用于对外展示「每个组件带来多少提升」；上面的单因子扫描用于调参。

### 17.3 实验执行要点

- **按入库配置分集合**：切分类因子需要重新入库。`QdrantVectorStore` 构造函数已经支持 `collection` 参数（`qdrant_store.py:22-27`），每个入库配置用 `eval_<配置哈希>` 作为集合名，入库一次后反复使用。
- **gold 对齐**：检索结果按 `provenance.block_id`（以及 bbox 或文本区间）与 gold 区间匹配，不比较 chunk id，所以不同切分方案可以直接比较。
- **统计显著性**：每个指标对同一批题做**配对 bootstrap**（1000 次重采样），报告差值和 95% 置信区间；只有区间不跨 0 才算提升或下降。题型分开报告，避免被高占比题型掩盖。
- **固定随机性**：temperature=0；LLM 响应按「模型 + 提示词哈希」缓存到本地，重复运行同一配置时不重复花钱；embedding 用现成的 `CachedEmbedder`。

## 18. 接入项目：可重复运行的评测流程

### 18.1 建议的文件结构

```text
eval/
├── corpus/                 # 冻结的 PaperIR JSON（每篇一个文件）
├── datasets/
│   ├── smoke.jsonl         # 30 题冒烟集（CI 用）
│   ├── dev.jsonl           # 调参集
│   └── test.jsonl          # 留出集，只在里程碑时跑
├── configs/
│   ├── baseline.yaml       # 一个配置 = 一组消融因子取值
│   └── ablation_*.yaml
├── results/                # 每次运行一个 JSON：配置、配置哈希、指标、逐题明细
├── corpus.py               # 新增：冻结/加载 PaperIR，按配置入库到独立集合
├── dataset.py              # 扩展：新字段 + gold 区间
├── metrics.py              # 扩展：MRR、nDCG、冗余率、中文分词的 F1、bootstrap
├── judges.py               # 新增：忠实度/引用/相关性/要点召回 评委（structured 输出）
├── retrieval_eval.py       # 新增：只评检索
├── runner.py               # 修复：引用精确率改用评委；支持 collection；输出逐题明细
├── ablation.py             # 修复：配置 → 容器的装配函数
├── report.py               # 新增：生成 Markdown 对比表（与基线的差值 + 置信区间）
└── cli.py                  # 改为子命令
```

配套的业务代码改动很小，只是把几个硬编码参数变成可注入：`HybridRetriever` 的路开关、`rrf_fuse` 的 k；`MultiGranularityChunker` 的重叠与层级选择；一个直通的 `NoopReranker`（放在 `core/adapters/fakes.py` 或新文件）。这些都通过构造函数注入，不影响默认行为。

### 18.2 命令行

```powershell
uv run python -m eval.cli index    --config eval/configs/baseline.yaml       # 用冻结语料入库到独立集合
```

```powershell
uv run python -m eval.cli retrieval --config eval/configs/baseline.yaml --dataset eval/datasets/dev.jsonl
```

```powershell
uv run python -m eval.cli e2e      --config eval/configs/baseline.yaml --dataset eval/datasets/dev.jsonl --judge deepseek
```

```powershell
uv run python -m eval.cli ablation --configs "eval/configs/ablation_*.yaml" --dataset eval/datasets/dev.jsonl
```

```powershell
uv run python -m eval.cli report   --baseline eval/results/<基线>.json --candidate eval/results/<候选>.json
```

`--real` 开关决定用 `build_real_container()` 还是 fake 容器；fake 模式用来测评测代码本身。Makefile 增加 `eval-smoke`、`eval-retrieval`、`eval-e2e`、`eval-ablation` 目标。

### 18.3 核心代码草图

检索指标（纯函数，放进 `eval/metrics.py`）：

```python
def mrr(rels: list[bool]) -> float:
    return next((1.0 / (i + 1) for i, r in enumerate(rels) if r), 0.0)

def ndcg_at_k(grades: list[int], ideal: list[int], k: int) -> float:
    def dcg(gs: list[int]) -> float:
        return sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(gs[:k]))
    best = dcg(sorted(ideal, reverse=True))
    return dcg(grades) / best if best else 0.0
```

检索评测主循环（`eval/retrieval_eval.py`）：

```python
async def eval_retrieval(retriever, examples, *, ks=(5, 10, 20, 50)):
    rows = []
    for ex in examples:
        q = Query(text=ex.question, intent=classify_rule(ex.question),
                  filters={"collection": ex.collection}, top_k=max(ks))
        hits = await retriever.retrieve(q)
        grades = [match_gold(h, ex.gold_evidence) for h in hits]  # 按 block_id / 文本区间匹配，返回 0/1/2
        rows.append({
            "qid": ex.qid, "type": ex.type, "lang": ex.lang,
            **{f"recall@{k}": span_recall(hits[:k], ex.gold_evidence) for k in ks},
            "mrr": mrr([g > 0 for g in grades]),
            "ndcg@10": ndcg_at_k(grades, [e.grade for e in ex.gold_evidence], 10),
        })
    return rows
```

注意：`retrieve()` 内部会把 `top_k` 传给重排，评测 Recall@50 时要把 `top_k` 设为 50，或者额外记录融合后、重排前的列表（可在 `HybridRetriever` 上加一个只供评测用的 hook）。

### 18.4 报告与回归门禁

- 每次运行写 `eval/results/<时间>_<配置哈希>.json`，包含：配置、题集版本、模型与评委 id、汇总指标（按题型、语言拆分）、逐题明细（问题、证据 id、答案、各项判定）。
- `report` 子命令输出 Markdown 表：指标、基线值、候选值、差值、95% 置信区间，并列出退步最大的 10 题，方便看 bad case。
- `/eval/runs`（`apps/api/routers/eval.py:32-35`）改成读取 `eval/results/`（以后可迁到 Postgres `eval_runs` 表），前端做趋势图。
- **CI 门禁**（与 `eval/ablation.py` 注释里「核心指标下降超 2 点阻止合并」一致）：
  - 每次提交：fake 模式跑评测代码的单测；
  - 合并到主分支前：真实模式跑 30 题冒烟集，Recall@10、忠实度、引用精确率任一下降超过 2 个百分点且超出 bootstrap 置信区间则失败；
  - 每周或每个里程碑：跑完整 dev 集和消融；test 集只在发布前跑。

### 18.5 成本粗估

按 200 题端到端：生成约 200 次强模型调用，校验和评委约 200 × 10 句 × 2 次小模型调用，总量大约几百万 token 量级。具体金额取决于所选模型价格，跑一次冒烟集后用 `core/llm/usage.py` 的实际计量来定预算。检索档每个配置只有 embedding 与重排费用，便宜得多，可以放心扫参数。

## 19. 实施步骤

| 阶段 | 内容 | 产出 | 估计工作量 |
|---|---|---|---|
| 1 | 修复评测代码自身的问题：引用精确率、中文分词 F1、接上 `recall_at_k`、CLI 支持真实容器 | 可信的评测骨架 | 1–2 天 |
| 2 | 语料快照 + 冻结 PaperIR + 按配置入库 | `eval/corpus/`、`eval/corpus.py` | 2 天 |
| 3 | 数据集：QASPER 映射、合成 300 题、人工标注 150 题、冒烟集 30 题 | `eval/datasets/` | 1.5–2 周（人工标注是瓶颈，可与其他阶段并行） |
| 4 | 检索评测 + 当前系统基线 | 第一份基线报告 | 2 天 |
| 5 | 评委实现与人工校准，端到端评测基线 | 评委一致率报告、端到端基线 | 3–4 天 |
| 6 | 修复 R1–R5，每项用评测量化收益；跑单因子消融 | 消融报告、推荐配置 | 1–2 周 |
| 7 | 报告、`/eval/runs`、Makefile、CI 门禁 | 可重复运行的评测流程 | 2–3 天 |

阶段 1、2、4 不依赖人工标注，可以先用 QASPER 映射题和合成题跑出第一版基线；人工集到位后再作为最终裁决集。
