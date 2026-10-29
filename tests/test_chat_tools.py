"""Task 6:/chat 单轮工具编排 SSE 测试(spec §7 七步流程)。

FakeLLM 桩全部 async(Ch01 教训:同步生成器会破);DB 用 sqlite,
模块顶部先设 DB_URL 再导入 app.db。场景 5 用不可达 sqlite 路径降级。
"""
import json  # noqa: E402
from types import SimpleNamespace  # noqa: E402

from fastapi.testclient import TestClient  # noqa: E402
from langchain_core.messages import (  # noqa: E402
    AIMessageChunk,
    ToolMessage,
)
from app.tools.faq import query_faq  # noqa: E402


def _chunk(content=""):
    """纯文本 chunk(模拟内容流式增量)。"""
    return SimpleNamespace(content=content)


def _tc_chunks(name: str, args: dict, call_id: str):
    """模拟真实流式:一个 tool_call 拆成 3 个 AIMessageChunk 碎片
    (首个带 name/id,后续为 args JSON 增量),验证聚合逻辑。"""
    raw = json.dumps(args, ensure_ascii=False)
    mid = max(1, len(raw) // 2)
    return [
        AIMessageChunk(content="", tool_call_chunks=[
            {"name": name, "args": "", "id": call_id, "index": 0}
        ]),
        AIMessageChunk(content="", tool_call_chunks=[
            {"name": "", "args": raw[:mid], "id": None, "index": 0}
        ]),
        AIMessageChunk(content="", tool_call_chunks=[
            {"name": "", "args": raw[mid:], "id": None, "index": 0}
        ]),
    ]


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
    fake = FakeLLM([
        _tc_chunks("query_faq", {"keyword": "退货"}, "c1"),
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
    fake = FakeLLM([
        [_chunk("我帮您查一下"), *_tc_chunks("query_order",
                                            {"order_id": "1001"}, "c2")],
        [_chunk("订单已发货")],
    ])
    cl = _client(monkeypatch, fake)
    r = cl.post("/chat", json={"session_id": "t3", "message": "查订单1001"})
    text = r.text
    assert text.index("我帮您查一下") < text.index('"type": "tool"')

    # spec §7 拍板:混合文本存 assistant 行的 content 列(与 tool_calls 并存)
    from app.db.log import ensure_conversation
    from app.db.models import Message
    from app.db.session import SessionLocal
    cid = ensure_conversation("t3", "demo")
    with SessionLocal() as s:
        asst = s.query(Message).filter_by(conversation_id=cid, role="assistant")\
            .order_by(Message.id).all()
    first_shot = [m for m in asst if m.tool_calls]
    assert first_shot and first_shot[0].content == "我帮您查一下"


# 场景 4:第二枪再带 tool_calls 且 content 空 → 兜底文本帧
def test_second_shot_tool_calls_empty_content_fallback(monkeypatch):
    fake = FakeLLM([
        _tc_chunks("query_order", {"order_id": "1001"}, "c1"),
        _tc_chunks("query_order", {"order_id": "1002"}, "c3"),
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
    fake = FakeLLM([
        _tc_chunks("create_ticket",
                   {"description": "衣服破了", "ticket_type": "after_sales"},
                   "c9"),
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
