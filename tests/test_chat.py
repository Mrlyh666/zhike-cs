"""Task 4: /chat SSE 流式 + /health(验收 1/2,Review Focus 3/5)。"""
import json

from fastapi.testclient import TestClient


class FakeLLM:
    def __init__(self, chunks):
        self._chunks = chunks

    def bind_tools(self, tools, **kw):
        return self  # Ch02 编排每轮绑工具,桩原样返回自身

    async def astream(self, messages, **kw):
        for c in self._chunks:
            yield type("Chunk", (), {"content": c})


def _client(monkeypatch, fake):
    monkeypatch.setattr("app.api.chat.get_llm", lambda: fake)
    from app.main import app

    return TestClient(app)


def test_health():
    from app.main import app

    assert TestClient(app).get("/health").json()["status"] == "ok"


def test_chat_streams_tokens(monkeypatch):  # 验收 1
    cl = _client(monkeypatch, FakeLLM(["你", "好", "!"]))
    r = cl.post("/chat", json={"session_id": "s-stream", "message": "hi"})
    assert r.headers["content-type"].startswith("text/event-stream")
    lines = [l for l in r.text.splitlines() if l.startswith("data:")]
    assert lines[-1] == "data: [DONE]"
    bodies = [json.loads(l[5:]) for l in lines[:-1]]  # [DONE] 非 JSON,跳过
    joined = "".join(b["content"] for b in bodies if "content" in b)
    assert joined == "你好!"


def test_chat_keeps_context_across_turns(monkeypatch):  # 验收 2
    seen = {}

    class SpyLLM:
        def bind_tools(self, tools, **kw):
            return self

        async def astream(self, messages, **kw):
            seen["n"] = len(messages)
            yield type("Chunk", (), {"content": "ok"})

    cl = _client(monkeypatch, SpyLLM())
    cl.post("/chat", json={"session_id": "s-ctx", "message": "我是红色M码"})
    cl.post("/chat", json={"session_id": "s-ctx", "message": "帮我换L码"})
    # system + 上一轮(user+assistant) + 本轮 user
    assert seen["n"] >= 4


def test_chat_generates_session_id(monkeypatch):
    cl = _client(monkeypatch, FakeLLM(["ok"]))
    r = cl.post("/chat", json={"message": "hi"})  # 不带 session_id
    assert r.status_code == 200


def test_chat_upstream_error(monkeypatch):  # Review Focus 3
    class BoomLLM:
        def bind_tools(self, tools, **kw):
            return self

        async def astream(self, messages, **kw):
            raise RuntimeError("upstream 500")
            yield  # pragma: no cover

    cl = _client(monkeypatch, BoomLLM())
    r = cl.post("/chat", json={"session_id": "s-err", "message": "hi"})
    assert "error" in r.text
    assert "data: [DONE]" in r.text


def test_chat_client_disconnect(monkeypatch):  # Review Focus 5
    cl = _client(monkeypatch, FakeLLM(["a", "b", "c"]))
    with cl.stream("POST", "/chat", json={"session_id": "s-cut", "message": "hi"}) as r:
        first = next(r.iter_lines())
    assert first.startswith("data:")
