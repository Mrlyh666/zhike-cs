"""Task 2: 内存会话存储 + token 预算裁剪(Review Focus 1/2)。"""
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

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
