"""会话 API 与 /query 挂接（T4）：TestClient 端到端。"""

import asyncio

import pytest
from fastapi.testclient import TestClient

from apps.api.deps import get_container, get_conversations, get_rate_limiter
from apps.api.main import app
from core.adapters.fakes import FakeLLM
from core.config import settings
from core.memory.rewrite import QueryRewriter, RewrittenQuestion


@pytest.fixture
def client(paper):
    get_container.cache_clear()
    get_conversations.cache_clear()
    get_rate_limiter.cache_clear()
    c = get_container()
    asyncio.run(c.indexer.index_paper(paper))
    c.qa._pipeline.cfg.refuse_threshold = 0.0
    c.qa._pipeline.cfg.refuse_threshold_structured = 0.0
    yield TestClient(app)
    get_container.cache_clear()
    get_conversations.cache_clear()
    get_rate_limiter.cache_clear()


@pytest.fixture(autouse=True)
def _no_rate_limit(monkeypatch):
    monkeypatch.setattr(settings, "rate_limit_enabled", False)


def _llm(client, *responses, rewritten: str | None = None):
    c = get_container()
    structured = []
    if rewritten is not None:
        structured.append(RewrittenQuestion(standalone=rewritten, changed=True))
    llm = FakeLLM(responses=list(responses), structured_responses=structured)
    c.qa._llm = llm
    c.verifier._llm = llm
    c.qa._rewriter = QueryRewriter(llm)
    return llm


def test_requires_auth(client):
    assert client.get("/conversations").status_code == 401
    assert client.post("/conversations").status_code == 401


def test_create_list_rename_delete(client, auth):
    h = auth(client, "cv1")
    r = client.post("/conversations", json={}, headers=h)
    assert r.status_code == 201
    cid = r.json()["id"]
    assert r.json()["title"] == "新对话"
    r2 = client.post("/conversations", json={"title": "方法对比"}, headers=h)
    assert r2.status_code == 201 and r2.json()["title"] == "方法对比"
    ids = [x["id"] for x in client.get("/conversations", headers=h).json()]
    assert ids == [r2.json()["id"], cid]

    other = auth(client, "cv2")
    mine = {cid, r2.json()["id"]}
    others = client.get("/conversations", headers=other).json()
    assert all(x["id"] not in mine for x in others)
    get_m = client.get(f"/conversations/{cid}/messages", headers=other)
    assert get_m.status_code == 404
    assert client.patch(
        f"/conversations/{cid}", json={"title": "x"}, headers=other
    ).status_code == 404
    assert client.delete(f"/conversations/{cid}", headers=other).status_code == 404

    p = client.patch(f"/conversations/{cid}", json={"title": "  新标题 "}, headers=h)
    assert p.status_code == 200 and p.json()["title"] == "新标题"
    blank = client.patch(f"/conversations/{cid}", json={"title": "   "}, headers=h)
    assert blank.status_code == 422

    assert client.delete(f"/conversations/{cid}", headers=h).status_code == 204
    assert client.get(f"/conversations/{cid}/messages", headers=h).status_code == 404
    assert [x["id"] for x in client.get("/conversations", headers=h).json()] == [r2.json()["id"]]


def test_two_turn_query_persists_and_rewrites(client, auth):
    h = auth(client, "cvq")
    cid = client.post("/conversations", json={}, headers=h).json()["id"]
    _llm(client, "YaRN uses frequency-aware interpolation [e0].")
    r1 = client.post(
        "/query", json={"question": "yarn perplexity at 128k", "conversation_id": cid}, headers=h
    )
    assert r1.status_code == 200 and "event: done" in r1.text
    # 首问切标题
    convs = client.get("/conversations", headers=h).json()
    assert convs[0]["title"] == "yarn perplexity at 128k"

    _llm(
        client,
        "它的第二个贡献是更低困惑度 [e0].",
        rewritten="YaRN 的第二个贡献是什么",
    )
    r2 = client.post(
        "/query", json={"question": "它的第二个贡献呢", "conversation_id": cid}, headers=h
    )
    assert r2.status_code == 200
    done_lines = [
        ln for ln in r2.text.splitlines() if ln.startswith("data:") and "message_id" in ln
    ]
    assert done_lines, r2.text
    import json

    done = json.loads(done_lines[-1][5:])
    assert done["conversation_id"] == cid and done["message_id"]
    assert done["rewritten_question"] == "YaRN 的第二个贡献是什么"
    assert done["history_tokens"] > 0

    msgs = client.get(f"/conversations/{cid}/messages", headers=h).json()
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant"]
    assert msgs[0]["content"] == "yarn perplexity at 128k" and msgs[0]["citations"] is None
    assert msgs[1]["citations"]["evidence"] and msgs[1]["trust"] is not None
    assert msgs[3]["id"] == done["message_id"]


def test_query_with_unknown_conversation_is_404_and_no_llm_call(client, auth):
    h = auth(client, "cv404")
    llm = _llm(client, "不会用到 [e0].")
    r = client.post("/query", json={"question": "yarn", "conversation_id": "missing"}, headers=h)
    assert r.status_code == 404
    assert llm.calls == []


def test_query_without_conversation_is_unchanged(client, auth):
    h = auth(client, "cvold")
    llm = _llm(client, "YaRN reaches lower perplexity at 128K [e0].")
    r = client.post("/query", json={"question": "yarn perplexity at 128k"}, headers=h)
    assert r.status_code == 200 and "event: token" in r.text and "event: done" in r.text
    import json

    data = [ln[5:] for ln in r.text.splitlines() if ln.startswith("data:")]
    done = json.loads(data[-1])
    assert "message_id" not in done and "conversation_id" not in done
    # 改写器没被调用（无 structured 预置会抛断言，这里调用成功即说明未触发）
    assert all("查询改写器" not in call for call in llm.calls)


def test_query_error_event_still_saves_partial(client, auth, monkeypatch):
    h = auth(client, "cverr")
    cid = client.post("/conversations", json={}, headers=h).json()["id"]

    async def broken_stream(self, prompt, *, model=None, system=None):
        yield "已经生成的一半"
        raise RuntimeError("boom")

    monkeypatch.setattr(FakeLLM, "stream", broken_stream)
    _llm(client)
    r = client.post("/query", json={"question": "yarn", "conversation_id": cid}, headers=h)
    assert r.status_code == 200 and "event: error" in r.text
    msgs = client.get(f"/conversations/{cid}/messages", headers=h).json()
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert msgs[1]["content"] == "已经生成的一半"
    assert msgs[1]["trust"] is None and msgs[1]["citations"]["interrupted"] is True
