# T1: coref 节点实装(指代消解+改写合一)

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk
from langgraph.checkpoint.memory import InMemorySaver


def test_parse_coref_response_ok():
    from app.agent.nodes import parse_coref_response
    assert parse_coref_response(
        '{"resolved_query": "冻干鸡肉粒订单1001能不能退", "rewritten_query": "订单1001退款条件"}'
    ) == ("冻干鸡肉粒订单1001能不能退", "订单1001退款条件")


def test_parse_coref_response_fenced_and_invalid():
    from app.agent.nodes import parse_coref_response
    # markdown 围栏包裹仍可解析
    ok = parse_coref_response('```json\n{"resolved_query": "a", "rewritten_query": "b"}\n```')
    assert ok == ("a", "b")
    # 畸形 → (None, None)
    assert parse_coref_response("完全不是JSON") == (None, None)
    assert parse_coref_response("") == (None, None)
    assert parse_coref_response('{"resolved_query": "", "rewritten_query": "b"}') == (None, None)


@pytest.mark.asyncio
async def test_coref_llm_completion(monkeypatch):
    from app.agent import nodes
    from app.agent.workflow import build_workflow

    class _CorefLLM:
        """双兼容桩:coref 走 ainvoke,agent 走 astream/bind_tools。"""
        def bind_tools(self, tools, **kw):
            return self

        async def astream(self, messages, **kw):
            yield AIMessageChunk(content="好的")

        async def ainvoke(self, messages, **kw):
            # 桩:结合历史(上一轮提到冻干鸡肉粒 1001)补全指代
            return AIMessage(content='{"resolved_query": "冻干鸡肉粒订单1001能不能退", "rewritten_query": "订单1001退款条件"}')

    monkeypatch.setattr(nodes, "get_llm", lambda: _CorefLLM())
    g = build_workflow(checkpointer=InMemorySaver())
    out = await g.ainvoke({"raw_message": "这个能退吗", "conversation_id": 70},
                          {"configurable": {"thread_id": "c1"}})
    assert out["resolved_query"] == "冻干鸡肉粒订单1001能不能退"
    assert out["rewritten_query"] == "订单1001退款条件"
    modes = [t["payload"].get("mode") for t in out["trace"] if t["node"] == "coref"]
    assert modes == ["llm"]


@pytest.mark.asyncio
async def test_coref_llm_failure_degrades_passthrough(monkeypatch):
    from app.agent import nodes
    from app.agent.workflow import build_workflow

    class _BrokenLLM:
        """coref 调用抛异常(触发降级);intent 调用返回合法 JSON。"""
        def bind_tools(self, tools, **kw):
            return self

        async def astream(self, messages, **kw):
            yield AIMessageChunk(content="好的")

        async def ainvoke(self, messages, **kw):
            sys_text = str(messages[0]) if messages else ""
            if "指代" in sys_text or "改写" in sys_text:
                raise RuntimeError("端点 500")
            return AIMessage(content='{"intent": "闲聊", "confidence": 0.9}')

    monkeypatch.setattr(nodes, "get_llm", lambda: _BrokenLLM())
    g = build_workflow(checkpointer=InMemorySaver())
    out = await g.ainvoke({"raw_message": "这个能退吗", "conversation_id": 71},
                          {"configurable": {"thread_id": "c2"}})
    # 降级透传:不阻塞下游
    assert out["resolved_query"] == "这个能退吗"
    assert out["rewritten_query"] == "这个能退吗"
    modes = [t["payload"].get("mode") for t in out["trace"] if t["node"] == "coref"]
    assert modes == ["passthrough"]
