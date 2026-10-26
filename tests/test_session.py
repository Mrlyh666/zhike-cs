"""Task 2: 内存会话存储 + token 预算裁剪(Review Focus 1/2)。
Final-review:trim 改为按"轮"为原子单位,不拆散工具交换。
"""
from langchain_core.messages import (SystemMessage, HumanMessage, AIMessage,
                                     ToolMessage)

from app.context.session import SessionStore, trim_to_budget, estimate_tokens


def _pair(i: int):
    # 每条 20 字符 → 估算 5 tokens,确保预算裁剪真实生效
    return HumanMessage(f"q{i:02d}" + "y" * 17), AIMessage(f"a{i:02d}" + "z" * 17)


def test_trim_keeps_system_and_latest():
    msgs = [SystemMessage("SYS")]
    for i in range(20):
        msgs.extend(_pair(i))
    out = trim_to_budget(msgs, budget=10)
    assert out[0].content == "SYS"            # system 恒留
    assert out[-1] == _pair(19)[1]            # 最新一轮恒留
    assert len(out) < len(msgs)               # 确实裁了


def test_trim_preserves_latest_long_message():   # Review Focus 1
    long = "x" * 1000                 # 单条就超预算(估算 //4 → 250 tokens > 10)
    out = trim_to_budget([SystemMessage("SYS"), HumanMessage(long)], budget=10)
    assert out[-1].content == long    # 当轮问题不丢


def test_trim_respects_budget_approximately():
    msgs = [SystemMessage("SYS")]
    for i in range(50):               # 每条 ~5 tokens,共 ~255 tokens(算上 system 1)
        msgs.extend(_pair(i))
    out = trim_to_budget(msgs, budget=50)
    assert estimate_tokens(out) <= 50 or len(out) == 3  # 预算内,或只剩 system+最新一轮


def test_session_isolation():                                # Review Focus 2
    s = SessionStore()
    s.append("s1", "hi", "hello")
    s.append("s2", "yo", "hey")
    assert [m.content for m in s.get_messages("s1")] == ["hi", "hello"]
    assert [m.content for m in s.get_messages("s2")] == ["yo", "hey"]
    assert s.get_messages("nope") == []


def test_session_append_accumulates():
    s = SessionStore()
    s.append("s1", "q1", "a1")
    s.append("s1", "q2", "a2")
    assert [m.content for m in s.get_messages("s1")] == ["q1", "a1", "q2", "a2"]


def test_estimate_tokens():
    assert estimate_tokens([HumanMessage("abcdabcdabcdabcd")]) == 4  # 16 字符 //4


def test_trim_never_splits_tool_exchange():
    # 工具交换是"旧轮",其后还有更新的纯文本轮:预算截断必须整轮丢弃旧交换轮
    # (len//4 估算:交换轮 Human"查订单1001"=2 + 其余短串=1 → 共 3;
    #  新轮 Human"换个话题聊聊天气"=2 + "好的呀"=0 → 共 2。budget=3 时
    #  新轮 2≤3 保留,旧轮 2+3=5>3 整轮丢弃,截断点不落在交换中间)
    msgs = [SystemMessage("SYS"),
            HumanMessage("查订单1001"),
            AIMessage(content="帮您查", tool_calls=[{"name": "query_order",
                                                    "args": {}, "id": "c1"}]),
            ToolMessage(content="已发货", tool_call_id="c1"),
            AIMessage("订单已发货"),
            HumanMessage("换个话题聊聊天气"),
            AIMessage("好的呀")]
    out = trim_to_budget(msgs, budget=3)
    assert not any(getattr(m, "tool_calls", None)
                   for m in out)                    # 旧交换轮整轮丢弃
    assert not any(isinstance(m, ToolMessage) for m in out)  # 无孤儿 ToolMessage
    assert out[-1].content == "好的呀"               # 最新一轮恒留


def test_trim_keeps_whole_tool_exchange_when_it_fits():
    msgs = [HumanMessage("查订单"),
            AIMessage(content="帮您查", tool_calls=[{"name": "query_order",
                                                    "args": {}, "id": "c1"}]),
            ToolMessage(content="已发货", tool_call_id="c1"),
            AIMessage("已发货")]
    out = trim_to_budget(msgs, budget=100)
    assert len(out) == 4                            # 整轮保留,不截断


def test_trim_str_content_still_trims_message_by_message_within_turn():
    # 同轮多条 str 消息:预算足够时逐条保留语义不变(现有行为回归)
    msgs = [SystemMessage("SYS"), *_pair(0), *_pair(1)]
    out = trim_to_budget(msgs, budget=100)
    assert len(out) == 5  # system + 两轮全保留
