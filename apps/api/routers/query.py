"""POST /query — 快速问答，SSE 流式输出。参见 PRD F2。"""

from __future__ import annotations

import json

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from apps.api.deps import (
    enforce_rate_limit,
    get_billing,
    get_container,
    get_conversations,
    get_user,
)
from core.billing.plans import ACTION_QUERY
from core.billing.service import BillingService, ModelNotAllowed, QuotaExceeded
from core.config import settings
from core.container import Container
from core.llm import usage
from core.memory.conversation import (
    DEFAULT_TITLE,
    ConversationStore,
    auto_title,
)
from core.memory.conversation import (
    ChatTurn as _ChatTurn,
)
from core.obs import langfuse as obs

router = APIRouter()


class QueryRequest(BaseModel):
    question: str
    collection: str | None = None
    model: str | None = None
    conversation_id: str | None = None


# done 事件里持久化为 citations 的字段（其余是展示用文本）
_CITATION_KEYS = ("claims", "evidence", "refused", "missing_citation", "invalid_citations")


@router.post("")
async def query(
    req: QueryRequest,
    c: Container = Depends(get_container),
    user: str = Depends(get_user),
    billing: BillingService = Depends(get_billing),
    store: ConversationStore = Depends(get_conversations),
) -> EventSourceResponse:
    await enforce_rate_limit(user, "/query")
    try:
        await billing.check_model(user, req.model)
        await billing.check_quota(user, ACTION_QUERY)
    except ModelNotAllowed as e:
        raise HTTPException(403, str(e)) from e
    except QuotaExceeded as e:
        raise HTTPException(429, str(e)) from e

    # T4：带 conversation_id 时在建立 SSE 之前校验归属并读取历史
    conv_id = req.conversation_id
    conv = None
    history: list[_ChatTurn] = []
    if conv_id:
        conv = await store.get(conv_id, user)
        if conv is None:
            raise HTTPException(404, "会话不存在")
        recent = await store.messages(conv_id, limit=2 * max(1, settings.rewrite_max_turns))
        history = [
            _ChatTurn(role=m.role, content=m.content)
            for m in recent
            if m.content.strip() and m.role in ("user", "assistant")
        ]

    filters = dict({} if req.collection is None else {"collection": req.collection})

    async def gen():
        acc = usage.start()
        obs.set_context(user_id=user, feature="qa")
        parts: list[str] = []
        saved: set[str] = set()  # 已写入的助手消息 id（避免重复保存）

        async def save_assistant(
            text: str, *, trust: float | None, citations: dict[str, object], key: str
        ) -> str | None:
            if not conv_id or key in saved:
                return None
            saved.add(key)
            msg = await store.add_message(
                conv_id, "assistant", text, trust=trust, citations=citations
            )
            return msg.id

        with obs.span("qa-request", req.question):
            try:
                if conv_id:
                    await store.add_message(conv_id, "user", req.question)
                    if conv is not None and conv.title == DEFAULT_TITLE:
                        await store.rename(conv_id, user, auto_title(req.question))
                async for ev in c.qa.stream(
                    req.question, filters=filters, model=req.model, history=history or None
                ):
                    event, data = ev["event"], ev["data"]
                    if event == "token" and isinstance(data, str):
                        parts.append(data)
                    elif event == "done" and isinstance(data, dict):
                        if conv_id:
                            answer = str(data.get("answer") or "").strip() or "".join(parts)
                            trust = data.get("trust")
                            citations = {k: data[k] for k in _CITATION_KEYS if k in data}
                            mid = await save_assistant(
                                answer,
                                trust=float(trust) if isinstance(trust, (int, float)) else None,
                                citations=citations,
                                key="done",
                            )
                            data = {**data, "conversation_id": conv_id, "message_id": mid}
                    elif event == "error" and conv_id:
                        text = "".join(parts)
                        if text.strip():
                            await save_assistant(
                                text,
                                trust=None,
                                citations={"refused": False, "interrupted": True},
                                key="error",
                            )
                    payload = (
                        data if isinstance(data, str)
                        else json.dumps(data, ensure_ascii=False)
                    )
                    yield {"event": event, "data": payload}
            finally:
                # 客户端断开（GeneratorExit / 取消）：把已生成的部分尽量保存
                if conv_id and "done" not in saved and "error" not in saved:
                    text = "".join(parts)
                    if text.strip():
                        try:
                            await save_assistant(
                                text,
                                trust=None,
                                citations={"refused": False, "interrupted": True},
                                key="aborted",
                            )
                        except Exception:  # noqa: BLE001 - 断开时尽力而为
                            pass
        await billing.record(user, ACTION_QUERY, model_id=req.model, cost_cny=acc.total_cost_cny)

    return EventSourceResponse(gen())
