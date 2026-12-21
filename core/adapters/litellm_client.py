"""真实 LLM adapter：经 LiteLLM 统一路由。

支持三种接法：
- OpenAI 兼容网关（airouter / vLLM 等）：设 llm_api_base + llm_api_key，模型名自动加
  `openai/` 前缀走通用通道；
- Anthropic 协议网关（Claude Code 的 ANTHROPIC_BASE_URL 那种）：llm_api_protocol=anthropic，
  模型名加 `anthropic/` 前缀，LiteLLM 会请求 <base>/v1/messages；
- 各家官方 SDK：留空 base，模型名用 LiteLLM 原生写法（claude-* / qwen-* / deepseek-*），
  key 走对应环境变量。

实现 core.ports.LLMClient。litellm 延迟导入，未安装不影响其余代码。

T2 弹性：每次调用带超时（单次调用 / 流式首 chunk）；429、5xx、超时与连接错误做有限次
指数退避重试；重试耗尽后若有 `fallback`（由 MultiGatewayLLM 按档位注入）则降级一轮。
流式只在输出第一个 chunk 之前重试/降级，已开始输出后的异常直接上抛，由调用方发 error 事件。
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any, TypeVar

from pydantic import BaseModel

from core.config import settings
from core.llm import pricing, usage
from core.obs import langfuse as obs

log = logging.getLogger(__name__)
T = TypeVar("T")

_MAX_BACKOFF = 8.0


def classify_error(exc: BaseException) -> str | None:
    """把 LLM 调用异常分成可重试类别；None 表示不重试（参数错误等 4xx）。"""
    name = type(exc).__name__
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)) or "Timeout" in name:
        return "timeout"
    if isinstance(exc, ConnectionError) or "Connection" in name:
        return "connection"
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        if status == 429:
            return "rate_limit"
        if status == 408:
            return "timeout"
        if 500 <= status < 600:
            return "server_error"
        return None
    if name in ("ServiceUnavailableError", "InternalServerError"):
        return "server_error"
    if name == "APIConnectionError":
        return "connection"
    return None


class LiteLLMClient:
    def __init__(
        self,
        *,
        default_model: str | None = None,
        api_base: str | None = None,
        api_key: str | None = None,
        fallbacks: list[str] | None = None,
        protocol: str | None = None,
        fallback: LiteLLMClient | None = None,
        model_id: str | None = None,
    ) -> None:
        self._default = default_model or settings.strong_model
        self._api_base = api_base if api_base is not None else settings.llm_api_base
        self._api_key = api_key if api_key is not None else settings.llm_api_key
        self._fallbacks = fallbacks or []
        self._protocol = protocol or settings.llm_api_protocol
        self._fallback = fallback
        # 指标用的稳定标签（优先友好 id，如 "opus"）
        self._label = model_id or self._default

    def _model(self, model: str | None) -> str:
        name = model or self._default
        # 自定义网关：按协议加 provider 前缀（除非调用方已指定 provider）
        if self._api_base and "/" not in name:
            return f"{'anthropic' if self._protocol == 'anthropic' else 'openai'}/{name}"
        return name

    def _extra(self) -> dict[str, Any]:
        extra: dict[str, Any] = {}
        if self._api_base:
            extra["api_base"] = self._api_base
        if self._api_key:
            extra["api_key"] = self._api_key
        return extra

    @staticmethod
    def _tokens(resp: Any) -> tuple[int, int]:
        u = getattr(resp, "usage", None)
        if not u:
            return 0, 0
        return (
            int(getattr(u, "prompt_tokens", 0) or 0),
            int(getattr(u, "completion_tokens", 0) or 0),
        )

    def _meter(self, model: str | None, resp: Any) -> None:
        """把本次调用的 token 用量记入当前请求的累加器（按底层模型名计价）。"""
        u = getattr(resp, "usage", None)
        if not u:
            return
        concrete = model or self._default
        it = int(getattr(u, "prompt_tokens", 0) or 0)
        ot = int(getattr(u, "completion_tokens", 0) or 0)
        usage.record(concrete, it, ot)
        try:
            from core.obs.metrics import record_llm

            record_llm(concrete, it, ot, pricing.cost_cny(concrete, it, ot))
        except Exception:
            pass

    def _messages(self, prompt: str, system: str | None) -> list[dict[str, str]]:
        msgs: list[dict[str, str]] = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": prompt})
        return msgs

    # ---- T2 弹性：超时 / 重试 / 降级 ----

    async def _retry(self, model: str | None, call: Callable[[], Awaitable[T]]) -> T:
        """可重试错误做指数退避重试；不可重试或重试耗尽时抛出原异常。"""
        retries = max(0, int(settings.llm_max_retries))
        attempt = 0
        while True:
            try:
                return await call()
            except Exception as exc:
                reason = classify_error(exc)
                if reason is None or attempt >= retries:
                    raise
                attempt += 1
                with contextlib.suppress(Exception):
                    from core.obs.metrics import record_llm_retry

                    record_llm_retry(model or self._default, reason)
                wait = min(float(settings.llm_retry_backoff) * 2 ** (attempt - 1), _MAX_BACKOFF)
                if wait > 0:
                    await asyncio.sleep(wait)

    async def _call(
        self,
        model: str | None,
        call: Callable[[LiteLLMClient, str | None], Awaitable[T]],
    ) -> tuple[T, LiteLLMClient, str | None]:
        """先在本客户端重试；可重试错误耗尽且配了 fallback 时降级一轮。

        返回 (结果, 实际提供服务的客户端, 传给它的 model 参数)。
        """
        try:
            return await self._retry(model, lambda: call(self, model)), self, model
        except Exception as exc:
            fb = self._fallback
            if fb is None or classify_error(exc) is None:
                raise
            log.debug("LLM fallback %s -> %s after: %s", self._label, fb._label, exc)
            try:
                result = await fb._retry(None, lambda: call(fb, None))
            except Exception as fb_exc:
                raise RuntimeError(
                    f"主模型 {self._label} 失败（{exc}），降级模型 {fb._label} 也失败（{fb_exc}）"
                ) from fb_exc
            with contextlib.suppress(Exception):
                from core.obs.metrics import record_llm_fallback

                record_llm_fallback(self._label, fb._label)
            return result, fb, None

    def _timeout_kwargs(self) -> dict[str, Any]:
        extra: dict[str, Any] = self._extra()
        timeout = float(settings.llm_timeout)
        if timeout > 0:
            extra["timeout"] = timeout
        return extra

    async def _acomplete(
        self,
        prompt: str,
        model: str | None,
        system: str | None,
        temperature: float | None,
    ) -> Any:
        import litellm

        extra = self._timeout_kwargs()
        if temperature is not None:
            extra["temperature"] = temperature
        timeout = float(settings.llm_timeout)

        async def once() -> Any:
            coro = litellm.acompletion(
                model=self._model(model),
                messages=self._messages(prompt, system),
                fallbacks=self._fallbacks or None,
                **extra,
            )
            return await asyncio.wait_for(coro, timeout=timeout) if timeout > 0 else await coro

        try:
            return await once()
        except litellm.exceptions.UnsupportedParamsError:
            # 有的模型（如 Opus 5.5）只接受 temperature=1：去掉参数再调一次，其余不变
            if "temperature" not in extra:
                raise
            extra.pop("temperature", None)
            return await once()

    async def complete(
        self,
        prompt: str,
        *,
        model: str | None = None,
        system: str | None = None,
        temperature: float | None = None,
    ) -> str:
        concrete = model or self._default
        with obs.generation(obs._context().feature or "complete", concrete, prompt) as sink:
            resp, used, used_model = await self._call(
                model, lambda c, m: c._acomplete(prompt, m, system, temperature)
            )
            used._meter(used_model, resp)
            content = resp.choices[0].message.content or ""
            pt, ct = self._tokens(resp)
            sink(content, pt, ct, metadata=_degraded_meta(self, used))
        return content

    async def _open_stream(
        self, prompt: str, model: str | None, system: str | None
    ) -> tuple[AsyncIterator[Any], Any]:
        """建立流并取第一个 chunk（均为带超时的 await）。空流返回 (迭代器, None)。"""
        import litellm

        extra = self._timeout_kwargs()
        timeout = float(settings.llm_timeout)
        first_timeout = float(settings.llm_stream_first_token_timeout)
        coro = litellm.acompletion(
            model=self._model(model),
            messages=self._messages(prompt, system),
            stream=True,
            stream_options={"include_usage": True},
            **extra,
        )
        stream = await (asyncio.wait_for(coro, timeout=timeout) if timeout > 0 else coro)
        it = stream.__aiter__()
        try:
            nxt = it.__anext__()
            first = await (
                asyncio.wait_for(nxt, timeout=first_timeout) if first_timeout > 0 else nxt
            )
        except StopAsyncIteration:
            return it, None
        return it, first

    async def stream(
        self, prompt: str, *, model: str | None = None, system: str | None = None
    ) -> AsyncIterator[str]:
        # 首 chunk 之前可重试/降级；之后（下面 async for）的异常直接上抛，由调用方处理
        (it, first), used, used_model = await self._call(
            model, lambda c, m: c._open_stream(prompt, m, system)
        )
        if first is not None:
            for tok in _chunk_text(used, used_model, first):
                yield tok
        async for chunk in it:
            for tok in _chunk_text(used, used_model, chunk):
                yield tok

    async def _structured_once(self, instruction: str, model: str | None) -> Any:
        import litellm

        extra = self._timeout_kwargs()
        timeout = float(settings.llm_timeout)

        async def once() -> Any:
            coro = litellm.acompletion(
                model=self._model(model),
                messages=[{"role": "user", "content": instruction}],
                response_format={"type": "json_object"},
                **extra,
            )
            return await asyncio.wait_for(coro, timeout=timeout) if timeout > 0 else await coro

        return await once()

    async def structured[T: BaseModel](
        self, prompt: str, schema: type[T], *, model: str | None = None
    ) -> T:
        """用 JSON schema 约束输出，解析为 Pydantic 模型。"""
        instruction = (
            f"{prompt}\n\n只输出严格符合以下 JSON Schema 的 JSON，不要额外文字、不要代码块：\n"
            f"{json.dumps(schema.model_json_schema(), ensure_ascii=False)}"
        )
        concrete = model or self._default
        with obs.generation(
            f"{obs._context().feature or 'structured'}:json", concrete, instruction
        ) as sink:
            resp, used, used_model = await self._call(
                model, lambda c, m: c._structured_once(instruction, m)
            )
            used._meter(used_model, resp)
            content = resp.choices[0].message.content or "{}"
            pt, ct = self._tokens(resp)
            sink(content, pt, ct, metadata=_degraded_meta(self, used))
        return schema.model_validate_json(_strip_fence(content))


def _chunk_text(client: LiteLLMClient, model: str | None, chunk: Any) -> list[str]:
    if getattr(chunk, "usage", None):
        client._meter(model, chunk)
    choices = getattr(chunk, "choices", None)
    if choices and choices[0].delta.content:
        return [choices[0].delta.content]
    return []


def _degraded_meta(owner: LiteLLMClient, used: LiteLLMClient) -> dict[str, Any] | None:
    """降级时给 langfuse 打标记，便于排查。"""
    if used is owner:
        return None
    return {"degraded": True, "fallback_model": used._label}


def _strip_fence(text: str) -> str:
    """去掉可能的 ```json ... ``` 包裹，提高 JSON 解析鲁棒性。"""
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[-1].rsplit("```", 1)[0]
    return t.strip()
