"""Postgres（SQLAlchemy async）版的用户/订阅/用量/订单存储。

实现与内存版相同的接口；SQL 可移植（Postgres 生产 / SQLite 测试通跑）。
"""

from __future__ import annotations

import json
import os
import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import delete as sa_delete
from sqlalchemy import func, insert, select, update
from sqlalchemy.ext.asyncio import AsyncEngine

from core.auth.users import BadCredentials, DuplicateUser, _hash
from core.billing.orders import Order
from core.db import schema
from core.memory.conversation import (
    DEFAULT_TITLE,
    Conversation,
    StoredMessage,
)


class SqlUserStore:
    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine

    async def register(self, username: str, password: str) -> str:
        salt = os.urandom(16)
        uid = uuid.uuid4().hex[:12]
        async with self._engine.begin() as conn:
            exists = await conn.scalar(
                select(schema.users.c.id).where(schema.users.c.username == username)
            )
            if exists:
                raise DuplicateUser(f"用户名已存在：{username}")
            await conn.execute(
                insert(schema.users).values(
                    id=uid, username=username, salt=salt, pw_hash=_hash(password, salt)
                )
            )
        return uid

    async def authenticate(self, username: str, password: str) -> str:
        async with self._engine.connect() as conn:
            row = (
                await conn.execute(
                    select(schema.users.c.id, schema.users.c.salt, schema.users.c.pw_hash).where(
                        schema.users.c.username == username
                    )
                )
            ).first()
        if row is None:
            raise BadCredentials("用户名或密码错误")
        import hmac

        if not hmac.compare_digest(bytes(row.pw_hash), _hash(password, bytes(row.salt))):
            raise BadCredentials("用户名或密码错误")
        return str(row.id)


class SqlSubscriptionStore:
    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine

    async def get_plan_id(self, user_id: str) -> str | None:
        async with self._engine.connect() as conn:
            return await conn.scalar(
                select(schema.subscriptions.c.plan_id).where(
                    schema.subscriptions.c.user_id == user_id
                )
            )

    async def set_plan_id(self, user_id: str, plan_id: str) -> None:
        async with self._engine.begin() as conn:
            exists = await conn.scalar(
                select(schema.subscriptions.c.user_id).where(
                    schema.subscriptions.c.user_id == user_id
                )
            )
            if exists:
                await conn.execute(
                    update(schema.subscriptions)
                    .where(schema.subscriptions.c.user_id == user_id)
                    .values(plan_id=plan_id)
                )
            else:
                await conn.execute(
                    insert(schema.subscriptions).values(user_id=user_id, plan_id=plan_id)
                )


class SqlUsageStore:
    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine

    async def record(
        self,
        user_id: str,
        action: str,
        *,
        units: int = 1,
        model_id: str | None = None,
        cost_cny: float = 0.0,
        at: datetime | None = None,
    ) -> None:
        async with self._engine.begin() as conn:
            await conn.execute(
                insert(schema.usage_events).values(
                    user_id=user_id,
                    action=action,
                    units=units,
                    model_id=model_id,
                    cost_cny=cost_cny,
                    at=at or datetime.now(UTC),
                )
            )

    async def count_since(self, user_id: str, action: str, since: datetime) -> int:
        async with self._engine.connect() as conn:
            total = await conn.scalar(
                select(func.coalesce(func.sum(schema.usage_events.c.units), 0)).where(
                    (schema.usage_events.c.user_id == user_id)
                    & (schema.usage_events.c.action == action)
                    & (schema.usage_events.c.at >= since)
                )
            )
        return int(total or 0)

    async def summary(self, user_id: str) -> dict[str, Any]:
        from collections import defaultdict

        by_action: dict[str, int] = defaultdict(int)
        by_model: dict[str, int] = defaultdict(int)
        cost = 0.0
        async with self._engine.connect() as conn:
            rows = (
                await conn.execute(
                    select(
                        schema.usage_events.c.action,
                        schema.usage_events.c.units,
                        schema.usage_events.c.model_id,
                        schema.usage_events.c.cost_cny,
                    ).where(schema.usage_events.c.user_id == user_id)
                )
            ).all()
        for r in rows:
            by_action[r.action] += r.units
            if r.model_id:
                by_model[r.model_id] += r.units
            cost += r.cost_cny or 0.0
        return {
            "by_action": dict(by_action),
            "by_model": dict(by_model),
            "cost_cny": round(cost, 4),
        }


class SqlOrderStore:
    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine

    async def create(self, user_id: str, plan_id: str, amount_cny: float) -> Order:
        oid = uuid.uuid4().hex[:16]
        async with self._engine.begin() as conn:
            await conn.execute(
                insert(schema.orders).values(
                    id=oid,
                    user_id=user_id,
                    plan_id=plan_id,
                    amount_cny=amount_cny,
                    status="pending",
                )
            )
        return Order(
            id=oid, user_id=user_id, plan_id=plan_id, amount_cny=amount_cny, status="pending"
        )

    async def get(self, order_id: str) -> Order | None:
        async with self._engine.connect() as conn:
            row = (
                await conn.execute(select(schema.orders).where(schema.orders.c.id == order_id))
            ).first()
        return (
            Order(
                id=row.id,
                user_id=row.user_id,
                plan_id=row.plan_id,
                amount_cny=row.amount_cny,
                status=row.status,
            )
            if row
            else None
        )

    async def mark_paid(self, order_id: str) -> Order | None:
        async with self._engine.begin() as conn:
            await conn.execute(
                update(schema.orders)
                .where((schema.orders.c.id == order_id) & (schema.orders.c.status == "pending"))
                .values(status="paid")
            )
        return await self.get(order_id)


class SqlConversationStore:
    """会话与消息的 SQL 实现（与 InMemoryConversationStore 行为一致）。"""

    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine

    async def create(self, user_id: str, title: str | None = None) -> Conversation:
        now = datetime.now(UTC)
        cid = uuid.uuid4().hex[:32]
        name = (title or DEFAULT_TITLE).strip() or DEFAULT_TITLE
        async with self._engine.begin() as conn:
            await conn.execute(
                insert(schema.conversations).values(
                    id=cid, user_id=user_id, title=name, created_at=now, updated_at=now
                )
            )
        return Conversation(id=cid, user_id=user_id, title=name, created_at=now, updated_at=now)

    async def list_conversations(self, user_id: str) -> list[Conversation]:
        t = schema.conversations
        async with self._engine.connect() as conn:
            rows = (
                await conn.execute(
                    select(t.c.id, t.c.user_id, t.c.title, t.c.created_at, t.c.updated_at)
                    .where(t.c.user_id == user_id)
                    .order_by(t.c.updated_at.desc(), t.c.created_at.desc())
                )
            ).all()
        return [
            Conversation(
                id=str(r.id), user_id=str(r.user_id), title=str(r.title),
                created_at=_aware(r.created_at), updated_at=_aware(r.updated_at),
            )
            for r in rows
        ]

    async def get(self, conversation_id: str, user_id: str) -> Conversation | None:
        t = schema.conversations
        async with self._engine.connect() as conn:
            r = (
                await conn.execute(
                    select(t.c.id, t.c.user_id, t.c.title, t.c.created_at, t.c.updated_at).where(
                        t.c.id == conversation_id, t.c.user_id == user_id
                    )
                )
            ).first()
        if r is None:
            return None
        return Conversation(
            id=str(r.id), user_id=str(r.user_id), title=str(r.title),
            created_at=_aware(r.created_at), updated_at=_aware(r.updated_at),
        )

    async def rename(self, conversation_id: str, user_id: str, title: str) -> bool:
        t = schema.conversations
        async with self._engine.begin() as conn:
            res = await conn.execute(
                update(t)
                .where(t.c.id == conversation_id, t.c.user_id == user_id)
                .values(title=title, updated_at=datetime.now(UTC))
            )
        return bool(res.rowcount)

    async def delete(self, conversation_id: str, user_id: str) -> bool:
        t = schema.conversations
        async with self._engine.begin() as conn:
            res = await conn.execute(
                sa_delete(t).where(t.c.id == conversation_id, t.c.user_id == user_id)
            )
            msg_t = schema.messages
            await conn.execute(
                sa_delete(msg_t).where(msg_t.c.conversation_id == conversation_id)
            )
        return bool(res.rowcount)

    async def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        *,
        trust: float | None = None,
        citations: dict[str, Any] | None = None,
    ) -> StoredMessage:
        now = datetime.now(UTC)
        mid = uuid.uuid4().hex[:32]
        cit = None if citations is None else json.dumps(citations, ensure_ascii=False)
        async with self._engine.begin() as conn:
            await conn.execute(
                insert(schema.messages).values(
                    id=mid, conversation_id=conversation_id, role=role, content=content,
                    trust=trust, citations=cit, created_at=now,
                )
            )
            await conn.execute(
                update(schema.conversations)
                .where(schema.conversations.c.id == conversation_id)
                .values(updated_at=now)
            )
        return StoredMessage(
            id=mid, conversation_id=conversation_id, role=role, content=content,
            trust=trust, citations=citations, created_at=now,
        )

    async def messages(
        self, conversation_id: str, *, limit: int | None = None
    ) -> list[StoredMessage]:
        m = schema.messages
        cols = (
            m.c.id, m.c.conversation_id, m.c.role, m.c.content, m.c.trust, m.c.citations,
            m.c.created_at,
        )
        stmt = select(*cols).where(m.c.conversation_id == conversation_id)
        if limit:
            # 先按时间倒序取最近 limit 条，再反转成正序返回
            stmt = stmt.order_by(m.c.created_at.desc(), m.c.id.desc()).limit(limit)
        else:
            stmt = stmt.order_by(m.c.created_at.asc(), m.c.id.asc())
        async with self._engine.connect() as conn:
            rows = list((await conn.execute(stmt)).all())
        if limit:
            rows.reverse()
        out = [
            StoredMessage(
                id=str(r.id), conversation_id=str(r.conversation_id), role=str(r.role),
                content=str(r.content), trust=None if r.trust is None else float(r.trust),
                citations=None if r.citations is None else json.loads(r.citations),
                created_at=_aware(r.created_at),
            )
            for r in rows
        ]
        return out


def _aware(dt: datetime) -> datetime:
    """SQLite 读回的时间可能不带时区；统一按 UTC 解释。"""
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
