"""Task 6:/chat 单轮工具编排 SSE 测试(spec §7 七步流程)。

FakeLLM 桩全部 async(Ch01 教训:同步生成器会破);DB 用 sqlite,
模块顶部先设 DB_URL 再导入 app.db。场景 5 用不可达 sqlite 路径降级。
"""
import os

os.environ["DB_URL"] = "sqlite://"

import json  # noqa: E402
from types import SimpleNamespace  # noqa: E402

from fastapi.testclient import TestClient  # noqa: E402
from langchain_core.messages import ToolMessage  # noqa: E402


def _chunk(content="", tool_calls=None):
    return SimpleNamespace(content=content, tool_calls=tool_calls or [])


class FakeLLM:
    """逐轮返回预设 chunk;记录每次 astream 收到的消息序列。"""

    def __init__(self, turns):
        self._turns = turns
        self.turn_idx = 0
        self.calls: list[list] = []
        self.bound = None

    def bind_tools(self, tools, **kw):
        self.bound = tools
        return self

    async def astream(self, messages, **kw):
        self.calls.append(list(messages))
        turn = self._turns[self.turn_idx]
        self.turn_idx += 1
        for c in turn:
            yield c


def _client(monkeypatch, fake):
    monkeypatch.setattr("app.api.chat.get_llm", lambda: fake)
    from app.main import app

    return TestClient(app)


def _frames(resp):
    out = []
    for line in resp.text.splitlines():
        if line.startswith("data: ") and line != "data: [DONE]":
            out.append(json.loads(line[6:]))
    return out


def _contents(frames):
    return "".join(f["content"] for f in frames if "content" in f)


# 场景 1:无工具意图 → 行为与 Ch01 相同
def test_no_tool_intent_streams_like_ch01(monkeypatch):
    fake = FakeLLM([[_chunk("你"), _chunk("好"), _chunk("!")]])
    cl = _client(monkeypatch, fake)
    r = cl.post("/chat", json={"session_id": "t1", "message": "你好"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    assert "data: [DONE]" in r.text
    assert _contents(_frames(r)) == "你好!"
    assert fake.turn_idx == 1  # 只有一枪,未触发工具路径


# 场景 2:第一枪 tool_calls → tool 状态帧 → 第二枪收到 ToolMessage → 落库两条
def test_tool_call_full_flow(monkeypatch):
    tc = [{"name": "query_faq", "args": {"keyword": "退货"}, "id": "c1",
           "type": "tool_call"}]
    fake = FakeLLM([
        [_chunk(tool_calls=tc)],
        [_chunk("退货政策如下")],
    ])
    cl = _client(monkeypatch, fake)
    r = cl.post("/chat", json={"session_id": "t2", "message": "退货政策是什么"})
    frames = _frames(r)
    assert any(f.get("type") == "tool" and f["name"] == "query_faq"
               for f in frames)
    assert _contents(frames) == "退货政策如下"
    assert "data: [DONE]" in r.text

    # 桩断言:第二枪入参含 assistant(tool_calls) + ToolMessage
    second = fake.calls[1]
    assert any(getattr(m, "tool_calls", None) for m in second)
    assert any(isinstance(m, ToolMessage) and m.tool_call_id == "c1"
               for m in second)

    # 落库:user + assistant(tool_calls) + tool + assistant 最终
    from app.db.log import ensure_conversation
    from app.db.models import Message
    from app.db.session import SessionLocal
    cid = ensure_conversation("t2", "demo")
    with SessionLocal() as s:
        msgs = s.query(Message).filter_by(conversation_id=cid)\
            .order_by(Message.id).all()
    roles = [m.role for m in msgs]
    assert "tool" in roles
    asst = [m for m in msgs if m.role == "assistant"]
    assert any(m.tool_calls for m in asst)


# 场景 3:第一枪混合输出(文本+tool_calls)→ 文本先于状态帧
def test_mixed_text_then_tool_frame(monkeypatch):
    tc = [{"name": "query_order", "args": {"order_id": "1001"}, "id": "c2",
           "type": "tool_call"}]
    fake = FakeLLM([
        [_chunk("我帮您查一下"), _chunk(tool_calls=tc)],
        [_chunk("订单已发货")],
    ])
    cl = _client(monkeypatch, fake)
    r = cl.post("/chat", json={"session_id": "t3", "message": "查订单1001"})
    text = r.text
    assert text.index("我帮您查一下") < text.index('"type": "tool"')


# 场景 4:第二枪再带 tool_calls 且 content 空 → 兜底文本帧
def test_second_shot_tool_calls_empty_content_fallback(monkeypatch):
    tc1 = [{"name": "query_order", "args": {"order_id": "1001"}, "id": "c1",
            "type": "tool_call"}]
    tc2 = [{"name": "query_order", "args": {"order_id": "1002"}, "id": "c3",
            "type": "tool_call"}]
    fake = FakeLLM([
        [_chunk(tool_calls=tc1)],
        [_chunk(tool_calls=tc2)],  # 第二枪仍只给 tool_calls,无 content
    ])
    cl = _client(monkeypatch, fake)
    r = cl.post("/chat", json={"session_id": "t4", "message": "查订单"})
    assert _contents(_frames(r)) == (
        "抱歉,这个问题我暂时处理不了,已为您记录,建议转人工客服"
    )
    assert "data: [DONE]" in r.text


# 场景 5:DB 不可用 → 不 500,error 帧 + 回答照常流式(降级纯对话)
def test_db_unavailable_degrades(monkeypatch):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    bad = sessionmaker(bind=create_engine("sqlite:////nonexistent/dir/x.db"))
    monkeypatch.setattr("app.db.log.engine",
                        create_engine("sqlite:////nonexistent/dir/x.db"))
    monkeypatch.setattr("app.db.log.SessionLocal", bad)

    fake = FakeLLM([[_chunk("不查库也能答")]])
    cl = _client(monkeypatch, fake)
    r = cl.post("/chat", json={"session_id": "t5", "message": "你好"})
    assert r.status_code == 200
    frames = _frames(r)
    assert any(f.get("type") == "error" for f in frames)
    assert "data: [DONE]" in r.text
    assert _contents(frames) == "不查库也能答"


# 场景 6:create_ticket 场景 → conversations.status='handled'(sqlite)
def test_create_ticket_marks_handled(monkeypatch):
    tc = [{"name": "create_ticket",
           "args": {"description": "衣服破了", "ticket_type": "after_sales"},
           "id": "c9", "type": "tool_call"}]
    fake = FakeLLM([
        [_chunk(tool_calls=tc)],
        [_chunk("已为您创建工单")],
    ])
    cl = _client(monkeypatch, fake)
    r = cl.post("/chat", json={"session_id": "t6", "client_id": "u6",
                               "message": "衣服破了,建个工单"})
    assert _contents(_frames(r)) == "已为您创建工单"

    from app.db.models import Conversation
    from app.db.session import SessionLocal
    with SessionLocal() as s:
        conv = s.query(Conversation).filter_by(session_id="t6").one()
        assert conv.user == "u6"
        assert conv.status == "handled"
