"""Ch05 T5:主力 Agent —— ReAct 子循环(骨架核心节点)。"""
import json

import pytest
from langchain_core.messages import AIMessageChunk
from langgraph.checkpoint.memory import InMemorySaver


def _chunk(content="", tool_call_chunks=None):
    # langchain-core 1.x pydantic 校验不接受 None(ValidationError),给空列表
    return AIMessageChunk(content=content,
                          tool_call_chunks=tool_call_chunks or [])


def _tc(name, args, call_id):
    # args 分片拼接(同 Ch02 测试):首 chunk args="" + fragments 分半
    return call_id, [
        {"name": name, "args": "", "id": call_id, "index": 0},
        {"name": "", "args": args[: len(args) // 2], "id": None, "index": 0},
        {"name": "", "args": args[len(args) // 2 :], "id": None, "index": 0},
    ]


class MultiStepLLM:
    """验收 5 + Review Focus 1/2:order→logistics 两步 + 空 content 推理块。
    双兼容桩(Ruling T5):intent 节点走 ainvoke(返订单 JSON),agent 走 astream。"""

    def __init__(self):
        self.n = 0

    async def ainvoke(self, messages, **kw):
        return AIMessageChunk(content='{"intent": "订单", "confidence": 0.9}')

    def bind_tools(self, tools, **kw):
        return self

    async def astream(self, messages, **kw):
        self.n += 1
        if self.n == 1:
            yield _chunk("")  # 空 content 推理块(思考模型坑)
            _id, frags = _tc("query_order", json.dumps({"order_id": "1001"}, ensure_ascii=False), "c1")
            yield _chunk("我查下订单", tool_call_chunks=[frags[0]])
            yield _chunk("", tool_call_chunks=[frags[1]])
            yield _chunk("", tool_call_chunks=[frags[2]])
        elif self.n == 2:
            # Ch08: query_logistics 下线(物流走 mcp:logistics),多步桩改查商品
            _id, frags = _tc("query_product", json.dumps({"product_id": "1001"}, ensure_ascii=False), "c2")
            for f in frags:
                yield _chunk("", tool_call_chunks=[f])
        else:
            yield _chunk("订单已发货,物流派送中【转人工】")


@pytest.mark.asyncio
async def test_react_multi_step_and_handoff_marker(monkeypatch):
    import app.agent.nodes as nodes
    monkeypatch.setattr(nodes, "get_llm", lambda: MultiStepLLM())
    from app.agent.workflow import build_workflow
    g = build_workflow(checkpointer=InMemorySaver())
    frames = []
    async for part in g.astream({"raw_message": "先查订单1001再查物流", "conversation_id": None},
                                {"configurable": {"thread_id": "a1"}},
                                stream_mode="custom"):
        frames.append(part)
    tools = [f["name"] for f in frames if f.get("type") == "tool"]
    assert tools == ["query_order", "query_product"]  # 验收 5:多步
    assert len([f for f in frames if f.get("type") == "content"
                and "我查下订单" in f["text"]]) == 1  # 空块已跳
    # I5 修复:RF1 判别式——空 content 帧不得存在(否则说明空块没跳过)
    assert not any(f.get("type") == "content" and not f["text"] for f in frames)
    # I5 修复:RF2 判别式——tool 帧 args 必须是完整聚合后的 JSON(碎片拼接正确)
    order_frame = next(f for f in frames
                       if f.get("type") == "tool" and f["name"] == "query_order")
    assert order_frame["args"] == {"order_id": "1001"}
    product_frame = next(f for f in frames
                         if f.get("type") == "tool" and f["name"] == "query_product")
    assert product_frame["args"] == {"product_id": "1001"}
    hf = [f for f in frames if f.get("type") == "handoff"]
    assert hf and hf[0]["options"] == ["human"]  # 【转人工】标记扫描


class OneStepLLM:
    """双兼容:ainvoke 返闲聊 JSON(意图出口短路,不进 agent);astream 收敛文本。"""

    def __init__(self, intent_json='{"intent": "闲聊", "confidence": 0.9}'):
        self._intent = intent_json

    async def ainvoke(self, messages, **kw):
        return AIMessageChunk(content=self._intent)

    def bind_tools(self, tools, **kw):
        return self

    async def astream(self, messages, **kw):
        yield _chunk("直接回答,无需工具")


@pytest.mark.asyncio
async def test_simple_question_converges_no_tool(monkeypatch):
    import app.agent.nodes as nodes
    monkeypatch.setattr(nodes, "get_llm", lambda: OneStepLLM(
        '{"intent": "订单", "confidence": 0.9}'))
    from app.agent.workflow import build_workflow
    g = build_workflow(checkpointer=InMemorySaver())
    frames = []
    async for part in g.astream({"raw_message": "你好呀", "conversation_id": None},
                                {"configurable": {"thread_id": "a2"}},
                                stream_mode="custom"):
        frames.append(part)
    assert not any(f.get("type") == "tool" for f in frames)  # 一次收敛
    assert any("直接回答" in f["text"] for f in frames if f.get("type") == "content")


class MaxStepsLLM:
    """双兼容:永远带工具 → 撞 max_steps 停止条件。"""

    def __init__(self, steps):
        self._steps = steps

    async def ainvoke(self, messages, **kw):
        return AIMessageChunk(content='{"intent": "订单", "confidence": 0.9}')

    def bind_tools(self, tools, **kw):
        return self

    async def astream(self, messages, **kw):
        n = getattr(self, "n", 0)
        self.n = n + 1
        _id, frags = _tc("query_product", json.dumps({"keyword": "猫粮"}, ensure_ascii=False), f"c{n}")
        for f in frags:
            yield _chunk("又查", tool_call_chunks=[f])


@pytest.mark.asyncio
async def test_max_steps_stop_condition(monkeypatch):
    import app.agent.nodes as nodes
    monkeypatch.setattr(nodes, "get_llm", lambda: MaxStepsLLM(steps=2))
    monkeypatch.setattr(nodes.settings, "max_agent_steps", 2)  # 默认 5,钉 2
    from app.agent.workflow import build_workflow
    g = build_workflow(checkpointer=InMemorySaver())
    frames = []
    async for part in g.astream({"raw_message": "一直查", "conversation_id": None},
                                {"configurable": {"thread_id": "a3"}},
                                stream_mode="custom"):
        frames.append(part)
    assert len([f for f in frames if f.get("type") == "tool"]) == 2  # max_steps=2 内工具帧


@pytest.mark.asyncio
async def test_agent_tools_exclude_create_ticket(monkeypatch):
    """C9:Agent 工具箱不含写工具——建单只能走 /tickets 端点。"""
    import app.agent.nodes as nodes
    seen_tools = {}

    class SpyLLM:
        async def ainvoke(self, messages, **kw):
            return AIMessageChunk(content='{"intent": "订单", "confidence": 0.9}')

        def bind_tools(self, tools, **kw):
            seen_tools["names"] = [t.name for t in tools]
            return self

        async def astream(self, messages, **kw):
            yield _chunk("ok")

    monkeypatch.setattr(nodes, "get_llm", lambda: SpyLLM())
    from app.agent.workflow import build_workflow
    g = build_workflow(checkpointer=InMemorySaver())
    async for _ in g.astream({"raw_message": "查订单", "conversation_id": None},
                             {"configurable": {"thread_id": "a4"}}, stream_mode="custom"):
        pass
    assert seen_tools["names"] == ["query_order", "query_product", "query_faq"]


@pytest.mark.asyncio
async def test_agent_text_persists_marker_in_messages(monkeypatch):
    """C14:标记文本保留在用户可见回答里(response_messages 原样含标记)。"""
    import app.agent.nodes as nodes

    class MarkLLM(OneStepLLM):
        async def astream(self, messages, **kw):
            yield _chunk("建议【建工单】处理")

    monkeypatch.setattr(nodes, "get_llm", lambda: MarkLLM(
        '{"intent": "订单", "confidence": 0.9}'))
    from app.agent.workflow import build_workflow
    g = build_workflow(checkpointer=InMemorySaver())
    out = await g.ainvoke({"raw_message": "怎么建工单", "conversation_id": None},
                          {"configurable": {"thread_id": "a5"}})
    assert "【建工单】" in out["agent_text"]
    assert out["handoff_options"] == ["ticket"]
