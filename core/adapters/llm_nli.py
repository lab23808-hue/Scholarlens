"""用 LLM 当"判官"做引用校验（core.ports.NLIModel 的 LLM 实现）。

替代本地 DeBERTa-NLI：对每个 (证据, 论断) 对，让 LLM 判断"证据是否支持该论断"，
返回 0–1 的支持度。好处是无需 GPU、对学术长句和跨语言（中文问/英文证据）更鲁棒；
代价是每对一次 API 调用——用小模型（haiku）即可，必要时并发。

一次 batch 内所有对并发请求。返回值与 NLIModel 契约一致（蕴含概率列表）。
"""

from __future__ import annotations

import asyncio
import re

from core.ports import LLMClient

JUDGE_VERSION = "cite-v3"  # 改提示词要升版本，并在同一批人工样本上重算一致率（judge_v1.md）

_SCORE = re.compile(r"(?:0(?:\.\d+)?|1(?:\.0+)?)")
_LABEL = re.compile(r"\b(supported|partial|unsupported)\b", re.I)
_LABEL_SCORE = {"supported": 1.0, "partial": 0.5, "unsupported": 0.0}

_JUDGE_PROMPT = """判断「证据」能不能支持「论断」。只看证据本身，不要用你自己的知识。
- 「前文」只用来弄清论断里的指代（它、该数据集、两者、this、its）和省略的主语，前文本身不用判断。
- 证据和论断可能是不同语言（例如中文论断、英文证据），按意思判断，不要因为语言不同判不支持。
- 按意思对照，不要求字面一致：同义改写、合理概括、对证据里几处事实的归纳或比较，
  只要能从证据推出就算支持；不要因为证据里没有逐字相同的句子就判不支持。
- 回答结构用的词（「第一阶段」「总结」「Summary」、小标题、列表编号）不需要证据支持。
- 论断里的数字、单位和条件（模型规模、上下文长度、数据集等）必须和证据一致；
  表格按「行名 + 列名」定位单元格来核对。
  证据里的表格可能被截断（「……已省略 N 行」），没出现的行不能当作支持。
- supported：论断的每一部分都能从证据得到；
  partial：主体有证据，但有一部分证据里没有，或者把证据里带条件的结论说成了无条件、说得比证据更绝对；
  unsupported：论断的主要内容证据里没有，或与证据矛盾。

证据：
{premise}

前文：{context}

论断：{hypothesis}

只输出 JSON：{{"label": "supported" | "partial" | "unsupported"}}"""


def parse_judgement(raw: str) -> float:
    """标签 → 1 / 0.5 / 0；兼容旧格式（只输出一个 0–1 的小数）。解析不了按 0。"""
    m = _LABEL.search(raw or "")
    if m:
        return _LABEL_SCORE[m.group(1).lower()]
    n = _SCORE.search(raw or "")
    return max(0.0, min(1.0, float(n.group(0)))) if n else 0.0


class LLMJudgeNLI:
    def __init__(
        self,
        llm: LLMClient,
        *,
        model: str | None = None,
        max_concurrency: int = 8,
    ) -> None:
        self._llm = llm
        self._model = model
        self._sem = asyncio.Semaphore(max_concurrency)

    async def judge(self, premise: str, hypothesis: str, context: str = "") -> float:
        """带前文判一条（前文只用于消解指代）；引用校验优先调它。"""
        async with self._sem:
            raw = await self._llm.complete(
                _JUDGE_PROMPT.format(
                    premise=premise, hypothesis=hypothesis, context=context or "（无）"
                ),
                model=self._model,
                temperature=0,
            )
        return parse_judgement(raw)

    async def entailment(self, pairs: list[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        return list(await asyncio.gather(*(self.judge(p, h) for p, h in pairs)))
