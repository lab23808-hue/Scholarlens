# eval：RAG 评测代码

评测怎么做、结论是什么，见 `eval/docs/RAG评测总结报告.html`；业务代码改了什么，见 `eval/docs/RAG评测期间文件改动清单.html`。本页只说明每个目录、每个文件是干什么的。

所有命令都在仓库根目录执行，形如 `uv run python -m eval.<目录>.<文件名>`。

## 目录一览

| 目录 | 用途 | 推荐阅读 |
|---|---|---|
| `common/` | 各脚本共用的数据结构、指标、工具 | `metrics.py`、`frozen.py` |
| `corpus_tools/` | 准备评测语料：下载、解析、切分、入库 | `corpus_cli.py` |
| `parse_report/` | 解析质检报告 | 可跳过 |
| `questions/` | 出题 | `holdout.py` |
| `retrieval/` | 只评检索（不调生成模型） | `retrieval_eval.py`、`ablation_day10.py` |
| `e2e/` | 端到端：检索 + 生成 + 引用校验 + 判官打分 | `e2e_eval.py`、`judge_calib.py`、`mvp_e2e.py` |
| `legacy/` | MVP 时期已有的评测框架 | 可跳过 |
| `configs/` | 最终配置 `final.yaml` | 必看 |
| `standards/` | 解析基准 `parse_v1.md`、判官基准 `judge_v1.md` | 必看 |

**建议阅读顺序**：`configs/final.yaml` → `standards/judge_v1.md` → `common/metrics.py` → `retrieval/retrieval_eval.py` → `e2e/e2e_eval.py` → `e2e/judge_calib.py` → `e2e/mvp_e2e.py`。

## 各文件

### common/ 共用

| 文件 | 作用 |
|---|---|
| `dataset.py` | 题目格式与加载（检索题 `RetrievalExample`；MVP 时期的 `EvalExample`） |
| `metrics.py` | 指标纯函数：召回、MRR、nDCG、冗余率、原文召回（5 词片段覆盖 ≥ 60%）等 |
| `library.py` | 评测论文库：paper_id ↔ 简称、别名 |
| `frozen.py` | 冻结问题理解：所有脚本共用同一份理解结果，消除 deepseek 输出波动（否则单次召回波动 ±0.07） |
| `final_config.py` | 读取 `configs/final.yaml`（core 不读文件） |
| `paths.py` | 目录常量：数据目录统一以 `eval/` 为根 |

### corpus_tools/ 语料

| 文件 | 作用 |
|---|---|
| `fetch.py` | 按 `corpus/papers.yaml` 下载 20 篇论文 PDF，校验标题 |
| `corpus_cli.py` | 语料总入口：`parse`（MinerU 解析）、`rebuild`（从存档重建，不重新调 MinerU）、`chunk`（v1 / v2 切分）、`index`（7 步入库）等 |
| `chunk_preview.py` | v1 / v2 切分并排预览页和验收自查 |

### parse_report/ 解析质检

| 文件 | 作用 |
|---|---|
| `__main__.py`、`render.py`、`entries.py`、`sources.py`、`templates.py` | 对解析结果做规则检查，生成可视化报告（`python -m eval.parse_report`） |
| `judge.py` | 调用 `core.ingest.judge` 的图表判官，按论文缓存 |
| `agreement.py` | 判官与人工判定的一致率 |

单篇解析可用 `scripts/parse_pdf.py`。

### questions/ 出题

| 文件 | 作用 |
|---|---|
| `generate.py` | 基于 20 篇解析结果生成候选题（8 种题型），人工挑选后成为**调参集**（38 题） |
| `holdout.py` | **留出集**（12 题）：换提示词、换论文出题，代码核对后分层随机抽取；只在最终验收时跑，不用来调参 |

### retrieval/ 检索评测

| 文件 | 作用 | 时间 |
|---|---|---|
| `retrieval_eval.py` | 检索评测框架：按解析块判召回、同 token 预算比较；也提供缓存、题目路径等共用函数 | 第 5 天 |
| `route_report.py` | 规则路由的意图 / 信号准确率、混淆矩阵 | 第 6 天 |
| `retrieval_ablation.py` | 新检索流水线 9 个开关的消融；`CachedLLM` 等工具被后续脚本复用 | 第 6 天 |
| `retrieval_ablation2.py` | 问题理解、子查询、引用检索、数值行等开关的消融 | 第 6 天续–第 7 天 |
| `ablation_day10.py` | 最终消融 X0–X8（切分器、子块长度、LLM 前缀、嵌入 / 重排模型、预算），冻结理解 → 确定性 | 第 10 天 |

### e2e/ 端到端评测

| 文件 | 作用 |
|---|---|
| `e2e_eval.py` | 端到端批量评测：检索 → Opus 生成 → 引用校验 → 判官打要点覆盖 / 拒答；`--configs final` 即最终方案 |
| `e2e_trace.py` | 单题追踪：在线流程每一步的输入输出和 token |
| `mvp_e2e.py` | MVP（提交 `3dca452`）的检索结果用同一套生成和判官打分，得到「MVP → 最终」的同尺对比 |
| `refusal_calib.py` | 拒答阈值标定（结论：阈值无收益，默认关） |
| `judge_calib.py` | 判官校准：分层抽样 → 人工标注页 → 一致率与 κ |

### legacy/ MVP 时期框架

| 文件 | 作用 |
|---|---|
| `ablation.py` | 消融矩阵定义，API `/eval` 路由在用 |
| `runner.py` | 对一组题跑问答并算指标 |
| `cli.py` | `make eval` 的入口，用内存 fakes 冒烟 |

## 数据不在仓库里

以下目录被 `.gitignore` 忽略，只在作者本地：`corpus/`（PDF、解析结果、切分结果）、`labels/`（人工标注）、`reports/`（题目、缓存、评测结果）、`docs/`（除上面两份 HTML 外的过程文档）。所以这些脚本拿到仓库后可以读，但不能直接复现；复现需要语料、题目和 LLM 缓存。
