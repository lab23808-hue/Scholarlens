"""追问改写（T4）：多轮对话里把带指代/省略的追问补全为可独立检索的问题。

只依赖 LLMClient 端口（走 structured，享受 T2 的超时/重试/降级）；失败降级为原问题，不阻断问答。
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import BaseModel

from core.config import settings
from core.llm import prompts
from core.llm.catalog import cheap_id
from core.obs import langfuse as obs
from core.obs.metrics import record_rewrite
from core.ports import LLMClient

log = logging.getLogger(__name__)

ASSISTANT_CLIP = 600  # 改写时每条助手回复截断到多少字符
MAX_REWRITE_CHARS = 400  # 改写结果超过这个长度视为异常，退回原问题


class RewrittenQuestion(BaseModel):
    standalone: str = ""
    changed: bool = False


@dataclass(frozen=True)
class RewriteResult:
    question: str  # 用于检索的问题（改写失败/跳过时为原问题）
    changed: bool
    error: str | None = None


@dataclass(frozen=True)
class _Turn:
    role: str
    content: str


def _as_turn(obj: object) -> _Turn:
    return _Turn(role=str(getattr(obj, "role", "")), content=str(getattr(obj, "content", "")))


class QueryRewriter:
    def __init__(
        self, llm: LLMClient, model: str | None = None, max_turns: int | None = None
    ) -> None:
        self._llm = llm
        self._model = model
        self._max_turns = max_turns if max_turns is not None else settings.rewrite_max_turns

    def recent_turns(self, history: Sequence[object]) -> str:
        """最近 max_turns 轮（user + 其后的 assistant），只放文本；assistant 截断。"""
        turns = [t for t in (_as_turn(h) for h in history) if t.content.strip()]
        pairs: list[list[_Turn]] = []
        for t in turns:
            if t.role == "user" or not pairs:
                pairs.append([t])
            else:
                pairs[-1].append(t)
        lines: list[str] = []
        for pair in pairs[-self._max_turns :]:
            for t in pair:
                who = "用户" if t.role == "user" else "助手"
                text = t.content.strip()
                if t.role != "user" and len(text) > ASSISTANT_CLIP:
                    text = text[:ASSISTANT_CLIP] + "…"
                lines.append(f"{who}：{text}")
        return "\n".join(lines)

    async def rewrite(self, question: str, history: Sequence[object] | None) -> RewriteResult:
        q = question.strip()
        if not history or not settings.multi_turn_enabled:
            return RewriteResult(question=question, changed=False)
        has_assistant = any(
            _as_turn(h).role == "assistant" and _as_turn(h).content.strip() for h in history
        )
        if not has_assistant:
            return RewriteResult(question=question, changed=False)

        prompt = prompts.REWRITE_PROMPT.format(
            history=self.recent_turns(history), question=question
        )
        error: str | None = None
        out = question
        changed = False
        with obs.span("qa-rewrite", question) as done:
            try:
                res = await self._llm.structured(
                    prompt, RewrittenQuestion, model=self._model or cheap_id()
                )
                standalone = res.standalone.strip()
                if not standalone:
                    error = "empty"
                elif len(standalone) > MAX_REWRITE_CHARS:
                    error = "too_long"
                else:
                    out = standalone
                    changed = out != q
            except Exception as exc:  # noqa: BLE001 - 改写失败一律降级原问题
                error = type(exc).__name__
                log.warning("query rewrite failed: %s", exc)
            if error:
                out, changed = question, False
            record_rewrite(changed)
            done(output=out, changed=changed, error=error, original=question)
        return RewriteResult(question=out, changed=changed, error=error)
