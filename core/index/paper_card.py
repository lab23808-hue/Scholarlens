"""论文卡片（计划 A4.2 补充）：入库时用小模型为每篇论文抽取简称和别名、提出的方法、
用到的数据集、评测指标，存进 papers 表。

用在三个地方：路由识别问题里提到的是哪篇论文；表格检索时规范化方法名和数据集名；
引用图检索时确定种子论文。只依赖 schema 和 LLM 端口。
"""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from core.ingest.schema import PaperIR
from core.ports import LLMClient

MAX_CAPTIONS = 30

_PROMPT = """下面是一篇论文的标题、摘要、章节标题和图表题注。
抽取这篇论文的「卡片」，只根据给出的内容：
- aliases：这篇论文本身常被称呼的简称或别名（如方法缩写 YaRN、PI、ALiBi，模型名 LongLoRA），
  不要列别人的方法；没有就留空；
- methods：本文提出的方法、模型或技术名（可与 aliases 重叠）；
- datasets：实验用到的数据集和评测基准（如 PG19、Proof-pile、LongBench、ImageNet）；
- metrics：评测指标（如 perplexity、accuracy、ROUGE、FID）。
名称保持英文原名，去重，每项最多 15 个。

标题：{title}

摘要：{abstract}

章节：{sections}

图表题注：
{captions}"""


class PaperCard(BaseModel):
    aliases: list[str] = Field(default_factory=list)
    methods: list[str] = Field(default_factory=list)
    datasets: list[str] = Field(default_factory=list)
    metrics: list[str] = Field(default_factory=list)


def _dedupe(items: list[str]) -> list[str]:
    seen: dict[str, str] = {}
    for x in items:
        x = " ".join(x.split())
        if x and x.lower() not in seen:
            seen[x.lower()] = x
    return list(seen.values())[:15]


# 论文用到的基座模型名（LLaMA、Llama 2、GPT-4…）会被模型误当成论文别名，
# 这些名字在很多论文里都出现，路由会把问题误识别成这篇论文
_BASE_MODEL = re.compile(
    r"^(llama|gpt|bert|t5|transformer|mistral|qwen|palm|opt|bloom|falcon|mpt|pythia)"
    r"[\s\-]*[\d.]*[a-z]?$",
    re.I,
)


def clean_aliases(items: list[str]) -> list[str]:
    """别名去重并去掉基座模型名。"""
    return [a for a in _dedupe(items) if not _BASE_MODEL.match(a)]


async def extract_card(paper: PaperIR, llm: LLMClient, *, model: str | None = None) -> PaperCard:
    sections: list[str] = []
    for b in paper.blocks:
        for s in b.section_path:
            if s not in sections:
                sections.append(s)
    captions = [b.caption for b in paper.blocks if b.caption and b.type in ("table", "figure")]
    prompt = _PROMPT.format(
        title=paper.title,
        abstract=paper.abstract[:3000],
        sections="；".join(sections[:60]),
        captions="\n".join(c[:200] for c in captions[:MAX_CAPTIONS]),
    )
    card = await llm.structured(prompt, PaperCard, model=model)
    return PaperCard(
        aliases=clean_aliases(card.aliases),
        methods=_dedupe(card.methods),
        datasets=_dedupe(card.datasets),
        metrics=_dedupe(card.metrics),
    )
