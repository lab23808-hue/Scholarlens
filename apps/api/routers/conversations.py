"""会话与消息接口（T4）：服务端保存问答历史，按用户隔离。"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel

from apps.api.deps import get_conversations, get_user
from core.memory.conversation import Conversation, ConversationStore, StoredMessage

router = APIRouter()


class CreateConversation(BaseModel):
    title: str | None = None


class RenameConversation(BaseModel):
    title: str


def _conv(c: Conversation) -> dict[str, Any]:
    return {
        "id": c.id,
        "title": c.title,
        "created_at": c.created_at.isoformat(),
        "updated_at": c.updated_at.isoformat(),
    }


def _msg(m: StoredMessage) -> dict[str, Any]:
    return {
        "id": m.id,
        "role": m.role,
        "content": m.content,
        "trust": m.trust,
        "citations": m.citations,
        "created_at": m.created_at.isoformat(),
    }


@router.get("")
async def list_conversations(
    user: str = Depends(get_user), store: ConversationStore = Depends(get_conversations)
) -> list[dict[str, Any]]:
    return [_conv(c) for c in await store.list_conversations(user)]


@router.post("", status_code=201)
async def create_conversation(
    body: CreateConversation | None = None,
    user: str = Depends(get_user),
    store: ConversationStore = Depends(get_conversations),
) -> dict[str, Any]:
    return _conv(await store.create(user, title=body.title if body else None))


@router.get("/{conversation_id}/messages")
async def get_messages(
    conversation_id: str,
    user: str = Depends(get_user),
    store: ConversationStore = Depends(get_conversations),
) -> list[dict[str, Any]]:
    if await store.get(conversation_id, user) is None:
        raise HTTPException(404, "会话不存在")
    return [_msg(m) for m in await store.messages(conversation_id)]


@router.patch("/{conversation_id}")
async def rename_conversation(
    conversation_id: str,
    body: RenameConversation,
    user: str = Depends(get_user),
    store: ConversationStore = Depends(get_conversations),
) -> dict[str, Any]:
    title = body.title.strip()
    if not title:
        raise HTTPException(422, "标题不能为空")
    if not await store.rename(conversation_id, user, title[:200]):
        raise HTTPException(404, "会话不存在")
    conv = await store.get(conversation_id, user)
    assert conv is not None
    return _conv(conv)


@router.delete("/{conversation_id}", status_code=204)
async def delete_conversation(
    conversation_id: str,
    user: str = Depends(get_user),
    store: ConversationStore = Depends(get_conversations),
) -> Response:
    if not await store.delete(conversation_id, user):
        raise HTTPException(404, "会话不存在")
    return Response(status_code=204)
