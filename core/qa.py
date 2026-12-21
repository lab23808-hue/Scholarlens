"""快速问答服务（PRD F2）：检索（第 7 天流水线）→ 上下文组装 + 阈值拒答（第 8 天）→
受约束生成(流式) → 引用校验。

第 8 天（`eval/docs/第8天方案.md`）：
- 检索用 `RetrievalPipeline`（`PipelineConfig.final()`）；没有传入时退回旧的 `HybridRetriever`；
- 证据按 `context.assemble` 组装：预算、去重、格式 `[e3] 《YaRN》 · p.6`；
- 重排第一名低于 τ_refuse 且有结构化命中时不调生成模型，直接返回 `REFUSAL_TEXT`；
- 生成的回答只输出 `REFUSAL_TEXT` 时也算拒答，`done` 事件给 `refused` 字段；
- `SL_CONTEXT_SNAPSHOT=1` 时把每题的快照 HTML 写到 `data/context/<...>.html`。
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.agent.coordinator import enumerate_evidence
from core.config import settings
from core.domain import Evidence, Query, VerifiedAnswer
from core.llm import prompts
from core.llm.catalog import prompt_model
from core.ports import LLMClient
from core.retrieval.context import assemble
from core.retrieval.hybrid import HybridRetriever
from core.retrieval.pipeline import RetrievalPipeline
from core.retrieval.router import classify_rule
from core.retrieval.snapshot import render_snapshot
from core.text.tokens import generation_tokens
from core.verify.citation import CitationVerifier

log = logging.getLogger(__name__)

LLM_UNAVAILABLE_TEXT = "模型服务暂时不可用，请稍后重试"


def _error_code(exc: BaseException) -> str:
    """给前端/日志的稳定错误码（不依赖 adapters 层，按异常名与状态码粗分）。"""
    status = getattr(exc, "status_code", None)
    name = type(exc).__name__
    if status == 429:
        return "rate_limit"
    if isinstance(status, int) and status >= 500:
        return "server_error"
    if isinstance(exc, TimeoutError) or "Timeout" in name:
        return "timeout"
    if "Connection" in name:
        return "connection"
    return "llm_error"


@dataclass
class QAResult:
    answer: VerifiedAnswer
    evidence: dict[str, Evidence]
    refused: bool = False
    budget: int = 0
    top_score: float = 0.0


def _snapshot_name(question: str) -> str:
    slug = re.sub(r"[^\w]+", "-", question.lower()).strip("-")[:60] or "query"
    return f"data/context/{slug}.html"


async def generate(llm: LLMClient, prompt: str, system: str, model: str | None) -> tuple[str, bool]:
    """生成回答；返回空（网关 content_filter，12-03 实测与系统提示词措辞有关）时
    换旧系统提示词重试一次。返回（回答, 是否用了兜底）。"""
    out = await llm.complete(prompt, model=model, system=system, temperature=0)
    if out.strip():
        return out, False
    out = await llm.complete(prompt, model=model, system=prompts.QA_SYSTEM_PROMPT_V1, temperature=0)
    return out, True


class QAService:
    def __init__(
        self,
        *,
        llm: LLMClient,
        retriever: HybridRetriever | None = None,
        verifier: CitationVerifier,
        model: str | None = None,
        min_evidence: int = 1,
        min_score: float = 0.0,
        pipeline: RetrievalPipeline | None = None,
        count_tokens: Any = None,
    ) -> None:
        self._llm = llm
        self._retriever = retriever
        self._pipeline = pipeline
        self._verifier = verifier
        self._model = model or prompt_model()
        self._min_evidence = min_evidence
        self._min_score = min_score
        self._count = count_tokens or generation_tokens

    async def _prepare(
        self, question: str, filters: dict[str, Any]
    ) -> tuple[dict[str, Evidence], Any]:
        """检索 + 组装。返回（证据, 上下文包）；旧检索路径返回 (证据, None)。"""
        if self._pipeline is not None:
            res = await self._pipeline.retrieve(question, filters)
            pack = assemble(
                res, question, self._pipeline.cfg,
                titles=self._pipeline.short_names, count=self._count,
            )  # fmt: skip
            if settings.context_snapshot:
                path = Path(_snapshot_name(question))
                path.parent.mkdir(parents=True, exist_ok=True)
                await asyncio.to_thread(
                    path.write_text, render_snapshot(pack, question), "utf-8", newline="\n"
                )
            return pack.evidence, pack
        assert self._retriever is not None
        intent = classify_rule(question)
        hits = await self._retriever.retrieve(Query(text=question, intent=intent, filters=filters))
        # 低于分数阈值的证据视为不相关（证据不足 → 拒答，不编造）
        hits = [h for h in hits if h.score > self._min_score]
        return {eid: ev for eid, ev in enumerate_evidence(hits)}, None

    def _prompt(self, question: str, evidence: dict[str, Evidence], pack: Any) -> tuple[str, str]:
        if pack is not None:
            return pack.prompt, pack.system
        return (
            prompts.QA_PROMPT.format(question=question, evidence=prompts.format_evidence(evidence)),
            prompts.QA_SYSTEM_PROMPT,
        )

    async def answer(
        self, question: str, *, filters: dict[str, Any] | None = None, model: str | None = None
    ) -> QAResult:
        """非流式：一次性返回校验后的答案。"""
        evidence, pack = await self._prepare(question, filters or {})
        if pack is not None and pack.refused:
            return QAResult(
                answer=VerifiedAnswer(answer=prompts.REFUSAL_TEXT, trust=1.0),
                evidence={},
                refused=True,
                budget=pack.budget,
                top_score=pack.top_score,
            )
        if len(evidence) < self._min_evidence:
            # 证据不足时拒答，不编造（PRD F2）
            return QAResult(
                answer=VerifiedAnswer(answer=prompts.REFUSAL_TEXT, trust=1.0), evidence={},
                refused=True,
            )  # fmt: skip
        prompt, system = self._prompt(question, evidence, pack)
        draft, _ = await generate(self._llm, prompt, system, model or self._model)
        verified = await self._verifier.verify(draft, evidence)
        return QAResult(
            answer=verified,
            evidence=evidence,
            refused=prompts.is_refusal(draft),
            budget=pack.budget if pack is not None else 0,
            top_score=pack.top_score if pack is not None else 0.0,
        )

    async def stream(
        self, question: str, *, filters: dict[str, Any] | None = None, model: str | None = None
    ) -> AsyncIterator[dict[str, Any]]:
        """流式：先吐 token，最后吐一次校验结果。供 /query 的 SSE 使用。"""
        evidence, pack = await self._prepare(question, filters or {})
        budget = pack.budget if pack is not None else 0
        top = pack.top_score if pack is not None else 0.0
        if (pack is not None and pack.refused) or len(evidence) < self._min_evidence:
            yield {"event": "token", "data": prompts.REFUSAL_TEXT}
            yield {
                "event": "done",
                "data": {
                    "trust": 1.0, "claims": [], "refused": True, "budget": budget,
                    "top_score": top, "refuse_reason": pack.refuse_reason if pack else "",
                },
            }  # fmt: skip
            return

        prompt, system = self._prompt(question, evidence, pack)
        parts: list[str] = []
        try:
            async for tok in self._llm.stream(prompt, model=model or self._model, system=system):
                parts.append(tok)
                yield {"event": "token", "data": tok}

            text = "".join(parts)
            if not text.strip():  # 网关 content_filter：换旧系统提示词非流式补一次
                text, _ = await generate(self._llm, prompt, system, model or self._model)
                yield {"event": "token", "data": text}
            verified = await self._verifier.verify(text, evidence)
        except Exception as exc:  # noqa: BLE001 - T2：流内失败转成 error 事件，不断开 SSE
            log.warning("QA stream failed: %s", exc)
            yield {
                "event": "error",
                "data": {"message": LLM_UNAVAILABLE_TEXT, "code": _error_code(exc)},
            }
            return
        yield {
            "event": "done",
            "data": {
                "trust": verified.trust,
                "claims": [c.model_dump() for c in verified.claims],
                # 第 9 天：改写过的句子已回写（answer_raw 非空时前端可用 answer 替换流式文本）
                "answer": verified.answer,
                "answer_raw": verified.answer_raw,
                "missing_citation": verified.missing_citation,
                "invalid_citations": verified.invalid_citations,
                "evidence": {eid: ev.model_dump() for eid, ev in evidence.items()},
                "refused": prompts.is_refusal(text),
                "budget": budget,
                "top_score": top,
            },
        }
