# Ch07 T7: 会话侧栏只读接口
# GET /api/conversations           — 全部会话列表(新在前,首问预览,是否已摘要)
# GET /api/conversations/{id}/messages — 某会话全部消息

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(autouse=True)
def create_tables():
    """conftest 只设 DB_URL 不建表;接口用例需真实建表(logging 落库/查询前先建)。"""
    from app.db.models import Base
    from app.db.session import get_engine
    Base.metadata.create_all(bind=get_engine())
    yield
    Base.metadata.drop_all(bind=get_engine())


@pytest.fixture()
def client():
    from app.main import app
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def seed_conversation():
    """造一个会话+两条消息,返回 (session_id, conversation_id)。"""
    from app.db.session import SessionLocal
    from app.db.models import Conversation, Message
    db = SessionLocal()
    conv = Conversation(session_id="seed-ch07-t7", user="测试用户")
    db.add(conv)
    db.commit()
    db.add(Message(conversation_id=conv.id, role="user", content="首问:查下我的订单"))
    db.add(Message(conversation_id=conv.id, role="assistant", content="好的,请问订单号是多少"))
    db.commit()
    cid = conv.id
    db.close()
    return "seed-ch07-t7", cid


def test_get_conversations_empty(client):
    r = client.get("/api/conversations")
    assert r.status_code == 200
    assert isinstance(r.json(), list)


def test_get_conversations_lists_seed(client, seed_conversation):
    session_id, cid = seed_conversation
    r = client.get("/api/conversations")
    assert r.status_code == 200
    items = r.json()
    target = next(i for i in items if i["session_id"] == session_id)
    assert target["id"] == cid
    assert target["first_question"].startswith("首问:查下我的订单")
    assert target["has_summary"] is False


def test_get_conversation_messages(client, seed_conversation):
    session_id, cid = seed_conversation
    r = client.get(f"/api/conversations/{cid}/messages")
    assert r.status_code == 200
    msgs = r.json()
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert msgs[0]["content"].startswith("首问:查下我的订单")


def test_get_conversation_messages_404(client):
    r = client.get("/api/conversations/999999/messages")
    assert r.status_code == 404
