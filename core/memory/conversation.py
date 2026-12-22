"""会话与消息：端口定义与内存实现。

对话历史是服务端真源（Postgres 实现见 core/db/stores.py::SqlConversationStore）。
本模块属于 core 层，不依赖任何 adapter。
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol, runtime_checkable

DEFAULT_TITLE = "新对话"
TITLE_MAX = 30  # 首问自动切标题时取前多少个字符


@dataclass(frozen=True)
class ChatTurn:
    """给改写与生成 prompt 用的轻量历史（只有角色与文本，不含证据）。"""

    role: str  # user | assistant
    content: str


@dataclass(frozen=True)
class Conversation:
    id: str
    user_id: str
    title: str
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True)
class StoredMessage:
    id: str
    conversation_id: str
    role: str
    content: str
    trust: float | None
    citations: dict[str, Any] | None
    created_at: datetime


def auto_title(question: str) -> str:
    """用问题的前 TITLE_MAX 个字符作为会话标题（压缩空白）。"""
    text = " ".join(question.split())
    return text[:TITLE_MAX] if text else DEFAULT_TITLE


@runtime_checkable
class ConversationStore(Protocol):
    async def create(self, user_id: str, title: str | None = None) -> Conversation: ...

    async def list_conversations(self, user_id: str) -> list[Conversation]:
        """按 updated_at 倒序。"""
        ...

    async def get(self, conversation_id: str, user_id: str) -> Conversation | None:
        """带归属校验：不存在或不属于该用户都返回 None。"""
        ...

    async def rename(self, conversation_id: str, user_id: str, title: str) -> bool: ...

    async def delete(self, conversation_id: str, user_id: str) -> bool: ...

    async def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        *,
        trust: float | None = None,
        citations: dict[str, Any] | None = None,
    ) -> StoredMessage: ...

    async def messages(
        self, conversation_id: str, *, limit: int | None = None
    ) -> list[StoredMessage]:
        """时间正序；limit 取最近的 limit 条（仍按正序返回）。"""
        ...


def _now() -> datetime:
    return datetime.now(UTC)


@dataclass
class _Conv:
    conv: Conversation
    msgs: list[StoredMessage] = field(default_factory=list)


class InMemoryConversationStore:
    """单进程内存实现：测试与 SL_USE_DB=false 时使用。"""

    def __init__(self) -> None:
        self._convs: dict[str, _Conv] = {}

    async def create(self, user_id: str, title: str | None = None) -> Conversation:
        now = _now()
        cid = uuid.uuid4().hex[:32]
        c = Conversation(
            id=cid, user_id=user_id, title=(title or DEFAULT_TITLE).strip() or DEFAULT_TITLE,
            created_at=now, updated_at=now,
        )
        self._convs[cid] = _Conv(c)
        return c

    async def list_conversations(self, user_id: str) -> list[Conversation]:
        items = [c.conv for c in self._convs.values() if c.conv.user_id == user_id]
        return sorted(items, key=lambda c: c.updated_at, reverse=True)

    async def get(self, conversation_id: str, user_id: str) -> Conversation | None:
        item = self._convs.get(conversation_id)
        if item is None or item.conv.user_id != user_id:
            return None
        return item.conv

    async def rename(self, conversation_id: str, user_id: str, title: str) -> bool:
        item = self._convs.get(conversation_id)
        if item is None or item.conv.user_id != user_id:
            return False
        c = item.conv
        item.conv = Conversation(c.id, c.user_id, title, c.created_at, _now())
        return True

    async def delete(self, conversation_id: str, user_id: str) -> bool:
        item = self._convs.get(conversation_id)
        if item is None or item.conv.user_id != user_id:
            return False
        del self._convs[conversation_id]
        return True

    async def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        *,
        trust: float | None = None,
        citations: dict[str, Any] | None = None,
    ) -> StoredMessage:
        item = self._convs[conversation_id]
        now = _now()
        msg = StoredMessage(
            id=uuid.uuid4().hex[:32], conversation_id=conversation_id, role=role,
            content=content, trust=trust, citations=citations, created_at=now,
        )
        item.msgs.append(msg)
        c = item.conv
        item.conv = Conversation(c.id, c.user_id, c.title, c.created_at, now)
        return msg

    async def messages(
        self, conversation_id: str, *, limit: int | None = None
    ) -> list[StoredMessage]:
        item = self._convs.get(conversation_id)
        if item is None:
            return []
        msgs = sorted(item.msgs, key=lambda m: m.created_at)
        return msgs[-limit:] if limit else msgs
