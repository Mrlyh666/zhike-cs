"""Ch05 T6:/chat 图管线工具编排 SSE 测试(迁移自 Ch02 单轮工具编排)。

FakeLLM 桩全部 async;DB 用 sqlite;checkpointer 走 /chat 内 InMemorySaver fallback。
"""
import json  # noqa: E402

from fastapi.testclient import TestClient  # noqa: E402
from langchain_core.messages import AIMessage, AIMessageChunk  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402

from app.tools.faq import query_faq  # noqa: E402


def _chunk(content="", tool_call_chunks=None):
    return AIMessageChunk(content=content,
                          tool_call_chunks=tool_call_chunks or [])


def _tc_chunks(name, args, call_id):
    """模拟真实流式:一个 tool_call 拆成 3 个 AIMessageChunk 碎片。"""
    raw = json.dumps(args, ensure_ascii=False)
    mid = max(1, len(raw) // 2)
    return [
        _chunk(tool_call_chunks=[
            {"name": name, "args": "", "id": call_id, "index": 0}]),
        _chunk(tool_call_chunks=[
            {"name": "", "args": raw[:mid], "id": None, "index": 0}]),
        _chunk(tool_call_chunks=[
            {"name": "", "args": raw[mid:], "id": None, "index": 0}]),
    ]


class FakeLLM:
    """双兼容桩(Ruling T5/T6):ainvoke 供 intent,astream/bind_tools 供 agent。

    astream 按调用次序返回预设 chunk;记录每次收到的 messages。
    """

    def __init__(self, intent_json, turns):
        self._intent = intent_json
        self._turns = turns
        self.turn_idx = 0
        self.calls: list[list] = []

    async def ainvoke(self, messages, **kw):
        return AIMessage(content=self._intent)

    def bind_tools(self, tools, **kw):
        return self

    async def astream(self, messages, **kw):
        self.calls.append(list(messages))
        turn = (self._turns[self.turn_idx]
                if self.turn_idx < len(self._turns) else [_chunk("")])  # 耗尽收敛
        self.turn_idx += 1
        for c in turn:
            yield c


def _client(monkeypatch, fake):
    monkeypatch.setattr("app.agent.nodes.get_llm", lambda: fake)
    from app.main import app

    return TestClient(app)


def _frames(resp):
    out = []
    for line in resp.text.splitlines():
        if line.startswith("data: ") and line != "data: [DONE]":
            out.append(json.loads(line[6:]))
    return out


def _contents(frames):
    return "".join(f["text"] for f in frames if f.get("type") == "content")


def _content_only(frames):
    """agent 流式内容帧拼接(旧两枪管线的 content 帧语义)。"""
    return _contents(frames)


# ---------- 原 6 用例 → 图管线语义 ----------


def test_no_tool_intent_streams_like_ch01(monkeypatch):
    fake = FakeLLM('{"intent": "订单", "confidence": 0.9}',
                   [[_chunk("你"), _chunk("好"), _chunk("!")]])
    cl = _client(monkeypatch, fake)
    r = cl.post("/chat", json={"session_id": "t1", "message": "你好"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    assert "data: [DONE]" in r.text
    assert _content_only(_frames(r)) == "你好!"
    assert fake.turn_idx == 1  # agent 节点只调一次,一次收敛


def test_tool_call_full_flow(monkeypatch):
    """订单查询:agent 一次工具调用收敛,tool 帧 + 落库(tool 角色)。"""
    fake = FakeLLM('{"intent": "订单", "confidence": 0.9}', [
        _tc_chunks("query_order", {"order_id": "1001"}, "c1"),
        [_chunk("订单已发货")],
    ])
    cl = _client(monkeypatch, fake)
    r = cl.post("/chat", json={"session_id": "t2", "message": "查订单1001"})
    frames = _frames(r)
    assert any(f.get("type") == "tool" and f["name"] == "query_order"
               for f in frames)
    assert _content_only(frames) == "订单已发货"
    assert "data: [DONE]" in r.text

    # 落库:user + assistant + tool + assistant 最终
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
    assert len(asst) >= 1


def test_mixed_text_then_tool_frame(monkeypatch):
    fake = FakeLLM('{"intent": "订单", "confidence": 0.9}', [
        [_chunk("我帮您查一下"), *_tc_chunks("query_order",
                                            {"order_id": "1001"}, "c2")],
        [_chunk("订单已发货")],
    ])
    cl = _client(monkeypatch, fake)
    r = cl.post("/chat", json={"session_id": "t3", "message": "查订单1001"})
    frames = _frames(r)
    text_pos = "".join(f.get("text", "") for f in frames
                       if f.get("type") == "content").index("我帮您查一下")
    tool_pos = next(i for i, f in enumerate(frames) if f.get("type") == "tool")
    content_indices = [i for i, f in enumerate(frames) if f.get("type") == "content"]
    assert content_indices[0] < tool_pos  # 混合文本先于工具帧


def test_second_shot_tool_calls_empty_content_fallback(monkeypatch):
    """两枪都带工具但收敛文本空 → 兜底文本(agent_loop 空文本收敛逻辑)。"""
    fake = FakeLLM('{"intent": "订单", "confidence": 0.9}', [
        _tc_chunks("query_order", {"order_id": "1001"}, "c1"),
        _tc_chunks("query_order", {"order_id": "1002"}, "c3"),
    ])
    cl = _client(monkeypatch, fake)
    r = cl.post("/chat", json={"session_id": "t4", "message": "查订单"})
    assert _content_only(_frames(r)) == (
        "抱歉,这个问题我暂时处理不了,已为您记录,建议转人工客服"
    )
    assert "data: [DONE]" in r.text


def test_db_unavailable_degrades(monkeypatch):
    """DB 不可用 → 不 500,error 帧 + 对话照常(trace/落库 fail-silent)。"""
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    bad = sessionmaker(bind=create_engine("sqlite:////nonexistent/dir/x.db"))
    monkeypatch.setattr("app.db.log.engine",
                        create_engine("sqlite:////nonexistent/dir/x.db"))
    monkeypatch.setattr("app.db.log.SessionLocal", bad)

    fake = FakeLLM('{"intent": "订单", "confidence": 0.9}',
                   [[_chunk("不查库也能答")]])
    cl = _client(monkeypatch, fake)
    r = cl.post("/chat", json={"session_id": "t5", "message": "你好"})
    assert r.status_code == 200
    frames = _frames(r)
    assert any(f.get("type") == "error" for f in frames)
    assert "data: [DONE]" in r.text
    assert _content_only(frames) == "不查库也能答"


def test_create_ticket_via_tickets_endpoint(monkeypatch):
    """C9:agent 无 create_ticket;建单走 /tickets 端点写 tickets 表。"""
    fake = FakeLLM('{"intent": "闲聊", "confidence": 0.9}',
                   [[_chunk("好的")]])
    cl = _client(monkeypatch, fake)
    r = cl.post("/tickets", json={
        "session_id": "t6", "description": "衣服破了",
        "ticket_type": "after_sales"})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "open" and isinstance(body["ticket_no"], int)

    from app.db.models import Conversation, Ticket, Base
    from app.db.session import SessionLocal, get_engine
    Base.metadata.create_all(get_engine())
    with SessionLocal() as s:
        ticket = s.query(Ticket).filter_by(ticket_no=body["ticket_no"]).one()
        assert ticket.status == "open" and ticket.ticket_type == "after_sales"
        conv = s.query(Conversation).filter_by(session_id="t6").one()
        assert conv.status == "handled"


# ---------- Ch04 T6: query_faq 升级(改写 → hybrid+rerank → 阈值拒答) ----------


def test_query_faq_hybrid_hit_with_score_and_refs(monkeypatch):
    import app.tools.faq as faq_mod

    seen = {}

    def fake_rewrite(q, **k):
        seen["rewritten"] = "退货运费谁承担"
        return seen["rewritten"]

    def fake_hybrid(q, top_k=None, **k):
        seen["query"] = q
        return [
            {"chunk_id": 11, "id": 11, "score": 0.81, "question": "退货运费?", "answer": "商家承担。",
             "category": "售后", "content_type": "faq", "section_path": "售后>运费"},
            {"chunk_id": 12, "id": 12, "score": 0.40, "question": "低分块", "answer": "x",
             "category": "c", "content_type": "faq", "section_path": "s"},
        ]

    monkeypatch.setattr(faq_mod, "rewrite_query", fake_rewrite)
    monkeypatch.setattr(faq_mod, "hybrid_search", fake_hybrid)
    data = json.loads(query_faq.invoke({"keyword": "退货邮费谁出"}))
    assert seen["query"] == "退货运费谁承担"  # 改写后的 query 进入检索
    assert data["found"] is True
    assert len(data["faqs"]) == 1  # 0.40 低于 kb_min_score=0.55 被滤掉
    f = data["faqs"][0]
    assert f["chunk_id"] == 11 and f["section_path"] == "售后>运费" and f["score"] == 0.81
    assert f["question"] == "退货运费?" and f["answer"] == "商家承担。"


def test_query_faq_all_below_threshold(monkeypatch):
    import app.tools.faq as faq_mod

    monkeypatch.setattr(faq_mod, "rewrite_query", lambda q, **k: q)
    monkeypatch.setattr(
        faq_mod, "hybrid_search",
        lambda q, top_k=None, **k: [
            {"chunk_id": 1, "id": 1, "score": 0.40, "question": "q", "answer": "a",
             "category": "c", "content_type": "faq", "section_path": "s"}
        ],
    )
    data = json.loads(query_faq.invoke({"keyword": "随便问问"}))
    assert data == {"found": False}


def test_query_faq_rerank_degraded_falls_back_to_like(monkeypatch):
    """T6 评审 Important:rerank 降级 → RRF 分不可撞阈值 → 按检索不可用走 LIKE 保底。"""
    import app.tools.faq as faq_mod
    from app.db.models import Base, Faq
    from app.db.session import SessionLocal, get_engine

    Base.metadata.create_all(get_engine())  # 本文件无 setup seed,LIKE 兜底数据自备
    with SessionLocal() as s:
        s.add(Faq(question="退货政策是什么?", answer="7 天无理由退货。", category="售后"))
        s.commit()

    monkeypatch.setattr(faq_mod, "rewrite_query", lambda q, **k: q)
    monkeypatch.setattr(
        faq_mod, "hybrid_search",
        lambda q, top_k=None, **k: [
            {"chunk_id": 1, "id": 1, "score": 0.03, "score_is_rrf": True,
             "question": "q", "answer": "a", "category": "c", "content_type": "faq", "section_path": "s"}
        ],
    )
    data = json.loads(query_faq.invoke({"keyword": "退货"}))  # 自备 faq 含"退货" → LIKE 命中
    assert data["found"] is True
    assert all("退货" in f["question"] for f in data["faqs"])


def test_query_faq_rewrite_fail_open_does_not_break_hit(monkeypatch):
    """改写 fail-open:让 rewrite_query 内部真失败(桩 LLM 抛异常),检索应收到原 query 并照常命中。"""
    import app.knowledge.query_rewrite as qr
    import app.tools.faq as faq_mod

    seen = {}

    def boom(prompt):
        raise RuntimeError("llm down")

    monkeypatch.setattr(qr, "_default_llm", boom)
    monkeypatch.setattr(
        faq_mod, "hybrid_search",
        lambda q, top_k=None, **k: (seen.__setitem__("q", q), [
            {"chunk_id": 2, "id": 2, "score": 0.9, "question": "q", "answer": "a",
             "category": "c", "content_type": "faq", "section_path": "s"}
        ])[1],
    )
    data = json.loads(query_faq.invoke({"keyword": "怎么退货"}))
    assert seen["q"] == "怎么退货"  # 改写失败 → 原 query 兜底进入检索
    assert data["found"] is True and data["faqs"][0]["chunk_id"] == 2
