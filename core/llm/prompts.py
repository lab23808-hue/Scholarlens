"""版本化的 prompt 模板（PRD 第 10/11 章）。

集中管理便于版本控制与评测复现。每个模板标注用途与期望输出格式。
"""

from __future__ import annotations

from typing import Any

# ---- 深度研究 Agent ----

PLAN_PROMPT = """你是学术研究助手。把下面的研究问题拆解成 2-5 个有逻辑顺序的子问题，
每个子问题应当可以通过检索论文独立取证。只输出子问题，不要回答。

研究问题：{question}"""

INFO_POINTS_PROMPT = """为了充分回答下面这个子问题，需要哪些关键信息点？
列出 2-4 个具体的信息点（例如「方法 X 的困惑度」「方法 X 的训练成本」）。

子问题：{subquestion}"""

WRITE_PROMPT = """你是严谨的学术综述写作者。根据下面的证据回答研究问题。

要求：
1. 每个论断后必须用 [eid] 标注来源，eid 只能取自给定证据的 id，不得编造。
2. 只写证据支持的内容，证据不足的地方明确说明「现有文献未覆盖」。
3. 分点或分段组织，必要时给出对比。

研究问题：{question}

证据：
{evidence}

综述："""

# ---- 多轮追问改写（T4）----

REWRITE_PROMPT = """你是学术问答系统的查询改写器。下面是最近几轮对话和用户最新的一句话。
用户的最新问题里可能有指代（「它」「这篇论文」「这两个方法」）或省略的主语/对象。
请把最新问题改写成一句不依赖历史也能独立检索的完整问题：
1. 只补全指代与省略，不要回答问题，不要添加历史里没有的信息。
2. 保留原问题里的方法名、模型名、数据集名等英文术语。
3. 最新问题本身已经是独立完整的（没有指代、没有省略），就原样输出。
4. standalone 字段只能是一句问题本身，不要加解释。

此前对话：
{history}

最新问题：{question}"""


# ---- 快速问答（PRD F2；第 8 天按方案 B5 改写）----

# 统一拒答文案：阈值拒答直接返回它；模型判断证据完全无关时也只输出它。
# 系统据此给出 refused 字段（is_refusal），评测不再靠判官读文字。
REFUSAL_TEXT = "根据现有文献，没有找到足以回答该问题的证据。"

QA_SYSTEM_PROMPT = f"""你是学术问答助手，回答只依据下面给出的证据。
1. 回答语言与问题一致；术语、方法名、模型名、数据集名保留英文原文。
2. 每句话末尾用 [eid] 标注来源（可多个，如 [e1][e3]）；用到表格或图时说明是哪张表或哪张图。
3. 数值必须照抄证据里的数字、单位和取值条件（如「在 8192 长度下」），不要换算、四舍五入或推算。
4. 证据只能回答问题的一部分时，回答这一部分，并明确指出哪些内容文献里没有。
5. 证据与问题完全无关时，只输出这一句：{REFUSAL_TEXT}"""

QA_PROMPT = """问题：{question}

证据：
{evidence}

回答："""

# 第 8 天之前的快速问答提示词，只给评测对照（e2e_eval 的旧配置）用
QA_SYSTEM_PROMPT_V1 = """你是学术问答助手。只依据提供的证据回答，每个论断后用 [eid] 标注来源。
证据不足以回答时，明确拒答，不要编造。"""
QA_PROMPT_V1 = """问题：{question}

证据：
{evidence}

回答（每句以 [eid] 标注来源）："""


def is_refusal(answer: str) -> bool:
    """回答是否是统一拒答（模型只输出了拒答文案）。"""
    return answer.strip().startswith(REFUSAL_TEXT)


# ---- Contextual Chunking（见 core/index/chunker.py，这里留模板出处索引）----

# ---- 表格抽取（PRD 第 08 章）----

TABLE_EXTRACT_PROMPT = """从下面的实验结果表格里抽取数值行，每个数值单元格一行：
- method：方法或模型名，去掉括号里的超参（"YaRN (s=16)" → "YaRN"）；
- dataset：数据集或评测基准；表里没写时用题注里的数据集；
- metric：指标（perplexity、accuracy、ROUGE-L 等）；
- value：数值本身（去掉 %、±、括号里的标准差）；
- conditions：这个数值依赖的其他设置，如评测长度、模型规模、训练步数、是否微调、
  缩放倍数、shot 数，写成 [{{"key": "eval_length", "value": "8192"}}]；没有就留空。
只抽取表格里真实出现的数值。表格如果不是实验结果（超参数表、提示词模板、数据统计表），
返回空列表。

表格标题：{caption}
所在章节：{section}
表格（Markdown）：
{table}"""


def format_evidence(evidence: dict[str, Any]) -> str:
    """把 {eid: Evidence} 渲染成给 LLM 的证据块。"""
    lines = []
    for eid, ev in evidence.items():
        src = ev.provenance.paper_id if hasattr(ev, "provenance") else ""
        lines.append(f"[{eid}] ({src}) {ev.text}")
    return "\n".join(lines)
