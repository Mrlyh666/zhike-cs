"""Ch05 T0:祛魅热身——裸 Agent 循环(教学物,不进主链路)。

看清它就是个带工具的循环:调 LLM,有 tool_calls 就执行并喂回 ToolMessage,
没有就收敛出答案。T5 的 agent_loop.py 与它同构(后者流式 emit)。
"""
import pytest  # noqa: E402

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage  # noqa: E402


class FakeChat:
    """第一次调用带 tool_calls,之后返回文本(convergence)。"""

    def bind_tools(self, tools, **kw):
        return self

    async def ainvoke(self, messages, **kw):
        if len(messages) == 1:  # 仅 [HumanMessage],还没喂过工具结果
            return AIMessage(
                content="",
                tool_calls=[{"name": "query_order", "args": {"order_id": "1001"},
                             "id": "c1"}],
            )
        return AIMessage(content="订单已发货")


@pytest.mark.asyncio
async def test_naive_loop_converges_after_one_tool():
    from app.agent.naive_loop import naive_agent_loop
    from app.tools.ecommerce import query_order

    msgs = [HumanMessage("订单1001到哪了")]
    text, steps = await naive_agent_loop(FakeChat(), [query_order], msgs)
    assert text == "订单已发货"
    assert steps == [{"name": "query_order", "args": {"order_id": "1001"}}]


@pytest.mark.asyncio
async def test_naive_loop_feeds_tool_message_back():
    """工具结果确实喂回去:FakeChat 第二次调用时 messages 含 ToolMessage。"""
    from app.agent.naive_loop import naive_agent_loop
    from app.tools.ecommerce import query_order

    seen = {}

    class SpyChat(FakeChat):
        async def ainvoke(self, messages, **kw):
            seen["messages"] = list(messages)
            return await super().ainvoke(messages, **kw)

    msgs = [HumanMessage("查一下")]
    text, _ = await naive_agent_loop(SpyChat(), [query_order], msgs)
    assert text == "订单已发货"
    assert any(isinstance(m, ToolMessage) for m in seen["messages"])
    assert seen["messages"][-1].tool_call_id == "c1"
