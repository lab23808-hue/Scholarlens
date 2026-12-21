"""多网关 LLM：按模型 id 路由到各自的端点与 key（core.ports.LLMClient 实现）。

商业化多模型选择的落地：Claude 走 airouter、DeepSeek 走官方端点，各用各的 base/key。
调用时 `model` 传模型目录里的友好 id（如 "opus" / "deepseek"），内部解析到对应的
LiteLLMClient。未指定时用便宜档模型（deepseek-chat 等）。

对业务层透明：QAService / ResearchCoordinator 仍只依赖 LLMClient 接口，按请求把用户
选择的模型 id 透传下来即可。
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable

from pydantic import BaseModel

from core.adapters.litellm_client import LiteLLMClient
from core.llm.catalog import ModelSpec, build_catalog, default_cheap_id

# 降级映射：旗舰/外部模型挂了退到网关上的小模型；小模型挂了无可再降（直接报错）
FALLBACK_TARGETS: dict[str, str] = {
    "opus": "haiku",
    "deepseek": "haiku",
}


class MultiGatewayLLM:
    def __init__(
        self,
        catalog: dict[str, ModelSpec] | None = None,
        *,
        default_id: str | None = None,
    ) -> None:
        self._catalog = catalog if catalog is not None else build_catalog()
        if not self._catalog:
            raise RuntimeError("模型目录为空：至少配置一个网关的 key（见 .env）")
        # 调用方没指定 model 时用便宜档（deepseek-chat 等）：这类调用多是批量的抽取/判断/改写，
        # 用强模型又贵又慢。需要强模型的地方（问答、研究写作）都显式传了 model。
        self._default_id = default_id or default_cheap_id(self._catalog)
        self._clients: dict[str, LiteLLMClient] = {
            mid: LiteLLMClient(
                default_model=spec.model,
                api_base=spec.api_base,
                api_key=spec.api_key,
                protocol=spec.protocol,
                model_id=mid,
            )
            for mid, spec in self._catalog.items()
        }
        # T2 降级：按档位把主模型指向备胎（同一客户端对象只降级一轮，不会链式继续降）
        for mid, target in FALLBACK_TARGETS.items():
            if mid in self._clients and target in self._clients:
                self._clients[mid]._fallback = self._clients[target]

    def _resolve(self, model: str | None) -> LiteLLMClient:
        mid = model or self._default_id
        client = self._clients.get(mid)
        if client is None:
            raise ValueError(f"未知或不可用的模型 id：{mid}（可用：{sorted(self._clients)}）")
        return client

    async def complete(
        self,
        prompt: str,
        *,
        model: str | None = None,
        system: str | None = None,
        temperature: float | None = None,
    ) -> str:
        return await self._resolve(model).complete(prompt, system=system, temperature=temperature)

    def stream(
        self, prompt: str, *, model: str | None = None, system: str | None = None
    ) -> AsyncIterator[str]:
        return self._resolve(model).stream(prompt, system=system)

    async def structured[T: BaseModel](
        self, prompt: str, schema: type[T], *, model: str | None = None
    ) -> T:
        return await self._resolve(model).structured(prompt, schema)

    def token_counter(self, model: str | None = None) -> Callable[[str], int]:
        """按模型实际分词计数（第 8 天上下文预算用）；litellm 不认识的模型退回估算。"""
        import litellm

        from core.text.tokens import estimate_tokens

        name = self._catalog[model or self._default_id].model

        def count(text: str) -> int:
            try:
                return int(litellm.token_counter(model=name, text=text))
            except Exception:  # noqa: BLE001 - 计数失败不影响问答
                return estimate_tokens(text)

        return count
