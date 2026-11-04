"""Ch05 T3:意图识别——JSON 容错解析 + 分流路由 + 标注评估集。"""
import pytest
from langchain_core.messages import AIMessage, AIMessageChunk
from langgraph.checkpoint.memory import InMemorySaver

from app.agent.nodes import parse_intent_response


def test_parse_plain_json():
    assert parse_intent_response('{"intent": "物流", "confidence": 0.9}') == ("物流", 0.9)


def test_parse_markdown_fenced_json():  # Review Focus 3
    text = '好的,判断如下:\n```json\n{"intent": "退款退货", "confidence": 0.8}\n```'
    assert parse_intent_response(text)[0] == "退款退货"


def test_parse_json_with_prose_around():
    text = '结果如下 {"intent": "投诉", "confidence": 1.0} 以上'
    assert parse_intent_response(text)[0] == "投诉"


def test_parse_unknown_intent_becomes_other():
    # Ch06 T2:八类外归「其他」(不再 None)
    intent, conf = parse_intent_response('{"intent": "天气", "confidence": 0.9}')
    assert intent == "其他"
    assert conf == 0.9


def test_parse_garbage_is_none():
    assert parse_intent_response("完全不是 JSON")[0] is None
    assert parse_intent_response("")[0] is None


class StubLLM:
    """按调用次序返回预设文本;记录收到的 messages。
    双兼容桩(Ruling T5):ainvoke 供 intent 节点,astream/bind_tools 供 agent 节点。"""

    def __init__(self, texts):
        self._texts = list(texts)
        self.calls = []

    async def ainvoke(self, messages, **kw):
        self.calls.append(list(messages))
        return AIMessage(content=self._texts.pop(0))

    def bind_tools(self, tools, **kw):
        return self

    async def astream(self, messages, **kw):
        yield AIMessageChunk(content="好的")


@pytest.mark.asyncio
@pytest.mark.parametrize("intent_text,route", [
    ('{"intent": "物流", "confidence": 0.9}', "business"),
    ('{"intent": "退款退货", "confidence": 0.8}', "refund"),  # Ch06 T6:退款走确定性子流程
    ('{"intent": "投诉", "confidence": 1.0}', "complaint"),
    ('{"intent": "闲聊", "confidence": 0.7}', "chitchat"),
    ("坏输出", "fallback"),
])
async def test_intent_node_routes_all_exits(monkeypatch, intent_text, route):
    import app.agent.nodes as nodes
    monkeypatch.setattr(nodes, "get_llm", lambda: StubLLM([intent_text]))
    from app.agent.workflow import build_workflow
    g = build_workflow(checkpointer=InMemorySaver())
    out = await g.ainvoke({"raw_message": "测试问题", "conversation_id": None},
                          {"configurable": {"thread_id": "t-route"}})
    assert out["route"] == route


@pytest.mark.asyncio
async def test_complaint_emits_handoff_options(monkeypatch):
    import app.agent.nodes as nodes
    monkeypatch.setattr(nodes, "get_llm", lambda: StubLLM([
        '{"intent": "投诉", "confidence": 1.0}']))
    from app.agent.workflow import build_workflow
    g = build_workflow(checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": "t-hf"}}
    frames = []
    async for part in g.astream({"raw_message": "我要投诉", "conversation_id": None},
                                cfg, stream_mode="custom"):
        frames.append(part)
    hf = [f for f in frames if f.get("type") == "handoff"]
    assert hf and hf[0]["options"] == ["human", "ticket"]
    out = await g.ainvoke({"raw_message": "我要投诉", "conversation_id": None}, cfg)
    assert out["fixed_response"] == nodes.COMPLAINT_TEXT  # 安抚话术含双标记
