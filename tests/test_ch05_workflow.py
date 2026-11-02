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
