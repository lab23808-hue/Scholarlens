"""会话存储：内存实现与 SQL 实现跑同一组行为断言。"""

import pytest
import pytest_asyncio

from core.db.engine import create_all, make_engine
from core.db.stores import SqlConversationStore
from core.memory.conversation import (
    DEFAULT_TITLE,
    ConversationStore,
    InMemoryConversationStore,
)


@pytest_asyncio.fixture
async def sql_engine(tmp_path):
    eng = make_engine(f"sqlite+aiosqlite:///{tmp_path}/c.db")
    await create_all(eng)
    yield eng
    await eng.dispose()


@pytest.fixture(params=["memory", "sql"])
def store(request, sql_engine):
    if request.param == "memory":
        return InMemoryConversationStore()
    return SqlConversationStore(sql_engine)


def test_both_implement_protocol(store):
    assert isinstance(store, ConversationStore)


async def test_create_default_title_and_list(store):
    a = await store.create("u1")
    assert a.title == DEFAULT_TITLE and a.user_id == "u1"
    b = await store.create("u1", title="方法对比")
    assert b.title == "方法对比"
    c = await store.create("u2", title="别人的")
    ids = [x.id for x in await store.list_conversations("u1")]
    assert ids == [b.id, a.id]  # 倒序：后创建在前
    assert c.id not in ids


async def test_get_checks_owner(store):
    a = await store.create("u1")
    assert (await store.get(a.id, "u1")) is not None
    assert await store.get(a.id, "u2") is None
    assert await store.get("nope", "u1") is None


async def test_add_message_updates_updated_at_and_order(store):
    a = await store.create("u1")
    old = (await store.get(a.id, "u1")).updated_at
    m1 = await store.add_message(a.id, "user", "第一个问题")
    m2 = await store.add_message(a.id, "assistant", "回答", trust=0.9, citations={"refused": False})
    again = await store.get(a.id, "u1")
    assert again.updated_at >= old
    msgs = await store.messages(a.id)
    assert [m.id for m in msgs] == [m1.id, m2.id]
    assert msgs[0].citations is None and msgs[0].trust is None
    assert msgs[1].trust == 0.9 and msgs[1].citations == {"refused": False}
    assert m2.content == "回答"


async def test_messages_limit_returns_latest_in_order(store):
    a = await store.create("u1")
    ids = []
    for i in range(5):
        m = await store.add_message(a.id, "user" if i % 2 == 0 else "assistant", f"m{i}")
        ids.append(m.id)
    assert [m.id for m in await store.messages(a.id, limit=3)] == ids[-3:]
    assert [m.id for m in await store.messages(a.id)] == ids
    assert await store.messages("missing") == []


async def test_rename_and_delete(store):
    a = await store.create("u1")
    await store.add_message(a.id, "user", "hi")
    assert await store.rename(a.id, "u2", "x") is False
    assert await store.rename(a.id, "u1", "新标题") is True
    assert (await store.get(a.id, "u1")).title == "新标题"
    assert await store.delete(a.id, "u2") is False
    assert await store.delete(a.id, "u1") is True
    assert await store.get(a.id, "u1") is None
    assert await store.messages(a.id) == []
