"""Ch05 T2:AgentState + workflow 骨架(七节点 + 分流条件边)。"""
import pytest
from langchain_core.messages import AIMessage, AIMessageChunk
from langgraph.checkpoint.memory import InMemorySaver

from app.agent.workflow import build_workflow, route_next


def test_route_next_all_exits():  # 分流写死,逐出口钉死
    # Ruling(T2):chitchat/complaint 出口统一过 logging(trace flush + 历史落库),不直连 END
    assert route_next({"route": "chitchat"}) == "logging"
    assert route_next({"route": "complaint"}) == "logging"
    assert route_next({"route": "knowledge"}) == "retrieval"
    assert route_next({"route": "business"}) == "agent"
    assert route_next({"route": "fallback"}) == "agent"
    # Ch06 T6:退款/售后走确定性子流程
    assert route_next({"route": "refund"}) == "order_inject"
    assert route_next({"route": "after_sales"}) == "order_inject"


@pytest.mark.asyncio
async def test_chitchat_route_persists_history(monkeypatch):
    """I1 修复复现:chitchat 出口必须产 response_messages——
    State.messages append + messages 表落库(当前实现 response_messages 缺失 → RED)。"""
    from langchain_core.messages import AIMessage

    class _ChitchatLLM:
        async def ainvoke(self, messages, **kw):
            return AIMessage(content='{"intent": "闲聊", "confidence": 0.9}')

    monkeypatch.setattr("app.agent.nodes.get_llm", lambda: _ChitchatLLM())
    g = build_workflow(checkpointer=InMemorySaver())
    from app.db.log import ensure_conversation
    from app.db.models import Base, Message
    from app.db.session import SessionLocal, get_engine

    Base.metadata.create_all(get_engine())  # 本文件无 setup_function,建表先于图运行
    cid = ensure_conversation("s51", "demo")  # 外键:conversation_id 必须是已存在的会话行
    out = await g.ainvoke({"raw_message": "你好呀", "conversation_id": cid},
                          {"configurable": {"thread_id": "i1a"}})
    assert out["route"] == "chitchat"
    assert len(out["messages"]) == 2  # user + assistant(话术)
    with SessionLocal() as s:
        msgs = s.query(Message).filter_by(conversation_id=cid).all()
    assert [m.role for m in msgs] == ["user", "assistant"]
    assert msgs[1].content == "喵~我在喵帮忙,关于商品、订单、售后都可以问我哦!"


@pytest.mark.asyncio
async def test_complaint_route_persists_history(monkeypatch):
    """I1 修复复现:complaint 出口同样产 response_messages。"""
    from langchain_core.messages import AIMessage

    class _ComplaintLLM:
        async def ainvoke(self, messages, **kw):
            return AIMessage(content='{"intent": "投诉", "confidence": 1.0}')

    monkeypatch.setattr("app.agent.nodes.get_llm", lambda: _ComplaintLLM())
    g = build_workflow(checkpointer=InMemorySaver())
    out = await g.ainvoke({"raw_message": "我要投诉", "conversation_id": 52},
                          {"configurable": {"thread_id": "i1b"}})
    assert out["route"] == "complaint"
    assert len(out["messages"]) == 2
    from app.agent.nodes import COMPLAINT_TEXT

    assert out["messages"][1].content == COMPLAINT_TEXT


@pytest.mark.asyncio
async def test_logging_trace_row_written(monkeypatch):
    """I4 修复复现:logging 节点自己的 trace 行要落库——
    当前实现先 flush 再 return 追加自己的行,但它是最后节点 → 该行永不落库 → RED。"""
    from langchain_core.messages import AIMessage

    class _ChitchatLLM:
        async def ainvoke(self, messages, **kw):
            return AIMessage(content='{"intent": "闲聊", "confidence": 0.9}')

    monkeypatch.setattr("app.agent.nodes.get_llm", lambda: _ChitchatLLM())
    g = build_workflow(checkpointer=InMemorySaver())
    from app.db.models import Base, ConversationTrace
    from app.db.session import SessionLocal, get_engine

    Base.metadata.create_all(get_engine())
    await g.ainvoke({"raw_message": "你好", "conversation_id": 61},
                    {"configurable": {"thread_id": "i4a"}})
    with SessionLocal() as s:
        nodes_seen = {r.node for r in s.query(ConversationTrace).all()}
    assert {"coref", "intent", "route", "logging"} <= nodes_seen


@pytest.mark.asyncio
async def test_workflow_coref_passthrough_and_trace_buffer(monkeypatch):
    # Ruling(T3):intent 节点实装后,T2 测试须桩掉 get_llm(返无效 JSON → fallback),
    # 否则触真实端点(单测隔离约定)。其余断言不动。
    from langchain_core.messages import AIMessage

    class _BadIntentLLM:
        """双兼容桩(Ruling T5):ainvoke 返坏 JSON(→fallback),
        astream 返收敛文本(agent 实装后需要)。"""

        async def ainvoke(self, messages, **kw):
            return AIMessage(content="不是 JSON")

        def bind_tools(self, tools, **kw):
            return self

        async def astream(self, messages, **kw):
            yield AIMessageChunk(content="直接回答")

    monkeypatch.setattr("app.agent.nodes.get_llm", lambda: _BadIntentLLM())
    g = build_workflow(checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": "w1"}}
    out = await g.ainvoke({"raw_message": "退货政策", "conversation_id": None}, cfg)
    assert out["resolved_query"] == "退货政策"          # coref 透传
    assert out["route"] == "fallback"                   # intent stub = None → fallback
    assert out["agent_text"] == "直接回答"               # agent 桩文本(Ruling T5)
    node_names = [t["node"] for t in out["trace"]]       # trace 缓冲了全部节点
    assert node_names == ["coref", "intent", "route", "agent", "logging"]
    assert len(out["messages"]) == 2  # logging 桩把 response_messages append 进 messages
