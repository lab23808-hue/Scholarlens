"""模型目录：用户可选的 LLM 清单（商业化多模型选择）。

每个模型是一个 ModelSpec，记录它经哪个网关、用哪个 key、具体模型名、以及给用户看的
标签/说明/档位。目录由 settings 构建——只有配置了对应 key 的网关才会出现在清单里。

设计：以"友好 id"作为对外选择标识（如 "opus"/"deepseek"），与具体底层模型名解耦，
这样将来换底层模型不影响用户已保存的选择。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from core.config import settings

Tier = str  # "flagship" | "balanced" | "cheap"


@dataclass(frozen=True)
class ModelSpec:
    id: str  # 对外选择标识，如 "opus" / "deepseek"
    label: str  # 界面显示名
    description: str  # 给用户的一句话说明
    tier: Tier
    model: str  # 底层模型名（传给网关）
    api_base: str | None
    api_key: str | None
    protocol: str = "openai"  # 网关协议：openai | anthropic

    @property
    def available(self) -> bool:
        return bool(self.api_key) and bool(self.model)


def _claude_label(model: str) -> str:
    """claude-opus-4-8 → Claude Opus 4.8。"""
    parts = model.split("-")
    if len(parts) >= 2 and parts[0] == "claude":
        ver = ".".join(p for p in parts[2:] if p.isdigit())
        return f"Claude {parts[1].title()} {ver}".strip()
    return model


def build_catalog() -> dict[str, ModelSpec]:
    """按配置构建可用模型目录。未配置 key 的模型不纳入。"""
    claude: dict[str, Any] = {
        "api_base": settings.llm_api_base,
        "api_key": settings.llm_api_key,
        "protocol": settings.llm_api_protocol,
    }
    # 小模型可以走单独的网关和 key，没填的项沿用强模型的
    claude_small: dict[str, Any] = {
        "api_base": settings.claude_small_api_base or settings.llm_api_base,
        "api_key": settings.claude_small_api_key or settings.llm_api_key,
        "protocol": settings.claude_small_api_protocol or settings.llm_api_protocol,
    }
    specs = [
        ModelSpec(
            id="opus",
            label=_claude_label(settings.claude_model),
            description="最强，适合复杂综述与多跳推理；较贵。",
            tier="flagship",
            model=settings.claude_model,
            **claude,
        ),
        ModelSpec(
            id="haiku",
            label=_claude_label(settings.claude_small_model),
            description="快而省，适合问答与反思改写。",
            tier="cheap",
            model=settings.claude_small_model,
            **claude_small,
        ),
        ModelSpec(
            id="deepseek",
            label="DeepSeek Chat",
            description="最便宜，能力稍弱，适合预算敏感或大批量场景。",
            tier="cheap",
            model="deepseek-chat",
            api_base=settings.deepseek_api_base,
            api_key=settings.deepseek_api_key,
        ),
        # DeepSeek V4 Pro 暂不接入（用户 12-02 定）；需要时在这里加 ModelSpec 并显式指定
    ]
    return {s.id: s for s in specs if s.available}


def default_strong_id(catalog: dict[str, ModelSpec]) -> str:
    """默认强模型：优先 opus，否则 deepseek，再否则任意。"""
    for pref in ("opus", "deepseek", "haiku"):
        if pref in catalog:
            return pref
    return next(iter(catalog))


def default_cheap_id(catalog: dict[str, ModelSpec]) -> str:
    """默认小模型：优先 haiku（网关有小模型时），否则 deepseek，再否则任意。"""
    for pref in ("haiku", "deepseek", "opus"):
        if pref in catalog:
            return pref
    return next(iter(catalog))


def strong_id() -> str:
    """当前配置下的默认强模型 id：问答生成、研究计划与写作。"""
    return default_strong_id(build_catalog())


def cheap_id() -> str:
    """当前配置下的默认小模型 id：批量抽取、判断、改写、翻译、问题理解、评测判分。"""
    return default_cheap_id(build_catalog())


def _vendor(spec: ModelSpec) -> str:
    """模型厂商：Claude 网关是 anthropic 协议，其余按 OpenAI 兼容端点算（deepseek 等）。"""
    return "anthropic" if spec.protocol == "anthropic" else spec.model.split("-")[0]


def judge_id(qa: str | None = None) -> str:
    """引用校验 / 评测判官的模型 id（第 8 天，方案 B5）。

    配置了 SL_JUDGE_MODEL 就用它；否则默认小模型，但必须和问答生成模型不同厂商，
    避免同一个模型给自己打分，冲突时换成目录里另一个厂商的模型（优先便宜的）。
    """
    catalog = build_catalog()
    if settings.judge_model and settings.judge_model in catalog:
        return settings.judge_model
    gen = qa or prompt_model()
    if gen not in catalog:
        return default_cheap_id(catalog)
    mine = _vendor(catalog[gen])
    others = [s.id for s in catalog.values() if _vendor(s) != mine]
    return (default_cheap_id({k: v for k, v in catalog.items() if k in others}) if others
            else default_cheap_id(catalog))


def prompt_model() -> str:
    """快速问答生成模型：SL_QA_MODEL，未配置时用强模型（用户 12-03 定用 Opus）。"""
    catalog = build_catalog()
    if settings.qa_model and settings.qa_model in catalog:
        return settings.qa_model
    return default_strong_id(catalog)


def research_model() -> str:
    """深度研究写作模型：SL_RESEARCH_MODEL，未配置时用强模型。"""
    catalog = build_catalog()
    if settings.research_model and settings.research_model in catalog:
        return settings.research_model
    return default_strong_id(catalog)
