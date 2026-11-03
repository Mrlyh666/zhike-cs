"""Ch05 T6:/chat 图管线 SSE + /health + /tickets(验收 1-5,Review Focus 5)。

FakeLLM 桩全部 async;checkpointer 用 InMemorySaver;DB 用 sqlite。
"""
import json
from types import SimpleNamespace

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessageChunk
from langgraph.checkpoint.memory import InMemorySaver


class FakeLLM:
    """意图返回闲聊 → 走 chitchat 出口(纯代码话术,模型只被意图节点调用)。
    双兼容桩(Ruling T6):ainvoke 供 intent,astream/bind_tools 供 agent。"""

    def __init__(self, intent_json='{"intent": "闲聊", "confidence": 0.9}'):
        self._intent = intent_json

    async def ainvoke(self, messages, **kw):
        return SimpleNamespace(content=self._intent)

    def bind_tools(self, tools, **kw):
        return self

    async def astream(self, messages, **kw):
        yield AIMessageChunk(content="好的")


def _client(monkeypatch, llm=None):
    if llm is None:
        llm = FakeLLM()
    monkeypatch.setattr("app.agent.nodes.get_llm", lambda: llm)
    from app.main import app

    return TestClient(app)


def test_health():
    from app.main import app

    assert TestClient(app).get("/health").json()["status"] == "ok"


def test_chat_streams_fixed_chitchat(monkeypatch):  # 验收 4
    cl = _client(monkeypatch)
    r = cl.post("/chat", json={"session_id": "s1", "message": "随便聊聊"})
    lines = [l for l in r.text.splitlines() if l.startswith("data:")]
    assert lines[-1] == "data: [DONE]"
    bodies = [json.loads(l[5:]) for l in lines[:-1]]
    assert any(b.get("type") == "content" for b in bodies)
    from app.agent.nodes import CHITCHAT_TEXT
    assert CHITCHAT_TEXT in "".join(b.get("text", "") for b in bodies)


def test_chat_generates_session_id(monkeypatch):
    cl = _client(monkeypatch)
    r = cl.post("/chat", json={"message": "hi"})
    assert r.status_code == 200
    assert "data: [DONE]" in r.text


def test_chat_upstream_error(monkeypatch):  # Review Focus 5
    class BoomLLM:
        async def ainvoke(self, messages, **kw):
            raise RuntimeError("upstream 500")

        def bind_tools(self, tools, **kw):
            return self

        async def astream(self, messages, **kw):
            raise RuntimeError("upstream 500")
            yield  # pragma: no cover

    cl = _client(monkeypatch, BoomLLM())
    r = cl.post("/chat", json={"session_id": "s2", "message": "hi"})
    assert "error" in r.text and "data: [DONE]" in r.text


def test_chat_client_disconnect(monkeypatch):
    cl = _client(monkeypatch)
    with cl.stream("POST", "/chat", json={"session_id": "s3", "message": "hi"}) as r:
        first = next(r.iter_lines())
    assert first.startswith("data:")


def test_multi_turn_history_via_checkpointer(monkeypatch):
    """I2 修复:with TestClient 触发 lifespan → AsyncSqliteSaver 跨轮持久化;
    第二轮 agent 入参含第一轮 user+assistant 历史(钉住拍板①的 checkpointer 语义)。"""
    from langchain_core.messages import AIMessage, AIMessageChunk
    from app.main import app

    seen = {}

    class _BizLLM:
        async def ainvoke(self, messages, **kw):
            return AIMessage(content='{"intent": "订单", "confidence": 0.9}')

        def bind_tools(self, tools, **kw):
            return self

        async def astream(self, messages, **kw):
            seen["msgs"] = list(messages)
            yield AIMessageChunk(content="好的")

    monkeypatch.setattr("app.agent.nodes.get_llm", lambda: _BizLLM())
    with TestClient(app) as cl:  # context manager 触发 lifespan
        cl.post("/chat", json={"session_id": "p1", "message": "第一轮"})
        seen.clear()
        cl.post("/chat", json={"session_id": "p1", "message": "第二轮"})
    msgs = seen["msgs"]
    contents = [(getattr(m, "type", ""), getattr(m, "content", "")) for m in msgs]
    assert ("human", "第一轮") in contents   # 第一轮 user 历史
    assert ("ai", "好的") in contents        # 第一轮 assistant 历史
    assert ("human", "第二轮") in contents   # 本轮 user


def test_trace_rows_written(monkeypatch):  # 验收 1:强制检索节点被走到(trace 落库)
    import app.agent.nodes as nodes
    monkeypatch.setattr(nodes, "hybrid_search", lambda q, **k: [
        {"chunk_id": 1, "id": 1, "score": 0.9, "question": "q", "answer": "a",
         "category": "售后", "content_type": "faq", "section_path": "售后>运费"}])
    cl = _client(monkeypatch, FakeLLM(
        '{"intent": "商品咨询", "confidence": 0.9}'))
    cl.post("/chat", json={"session_id": "s4", "message": "运费政策"})
    from app.db.models import Base, ConversationTrace
    from app.db.session import SessionLocal, get_engine

    Base.metadata.create_all(get_engine())
    with SessionLocal() as s:
        nodes_seen = {r.node for r in s.query(ConversationTrace).all()}
    assert "retrieval" in nodes_seen and "intent" in nodes_seen
