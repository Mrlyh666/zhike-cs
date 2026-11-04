# T0: Settings 双层模型配置 + should_escalate(计划见 docs/ch06-plan.md)

from app.core.config import should_escalate


def test_should_escalate_none_conf_no_upgrade():
    # 解析失败(conf=None)不触发升级——输出格式崩溃而非置信度低
    assert should_escalate(None, 0.7) is False


def test_should_escalate_low_conf_upgrades():
    assert should_escalate(0.5, 0.7) is True


def test_should_escalate_high_conf_no_upgrade():
    assert should_escalate(0.9, 0.7) is False


def test_should_escalate_boundary_conf():
    # 等于阈值不升级(< 语义,conf 0.7 不升级)
    assert should_escalate(0.7, 0.7) is False


# ── T2 追加:八类解析 + 双层升级 ────────────────────────────────────────

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk
from langgraph.checkpoint.memory import InMemorySaver


class _SettingsStub:
    """测试桩:intent 双层两字段 + agent 节点所需字段。"""
    def __init__(self, intent_model, threshold):
        self.intent_model = intent_model
        self.intent_confidence_threshold = threshold
        self.max_agent_steps = 5
        self.max_agent_output_tokens = 800
        self.max_context_tokens = 4096
        self.kb_min_score = 0.55
        self.kb_top_k = 3


def test_parse_intent_unknown_label_becomes_other():
    from app.agent.nodes import parse_intent_response
    # 模型输出八类外的标签 → 归「其他」
    assert parse_intent_response('{"intent": "查天气", "confidence": 0.5}') == ("其他", 0.5)


def test_parse_intent_fenced_ok():
    from app.agent.nodes import parse_intent_response
    assert parse_intent_response('```json\n{"intent": "物流", "confidence": 0.9}\n```') == ("物流", 0.9)


@pytest.fixture(autouse=True)
def _ensure_db_tables():
    """图级用例 logging 节点落库需要表存在(conftest 只设 DB_URL 不建表)。"""
    from app.db.models import Base
    from app.db.session import get_engine
    Base.metadata.create_all(get_engine())
    yield


@pytest.mark.asyncio
async def test_intent_node_escalates_to_intent_model(monkeypatch):
    from app.agent import nodes
    from app.agent.workflow import build_workflow

    calls = {"main": 0, "big": 0}

    class _MainLLM:
        """双兼容桩:coref 走 ainvoke(返 coref JSON),intent 走 ainvoke(计数)。"""
        def bind_tools(self, tools, **kw):
            return self
        async def astream(self, messages, **kw):
            yield AIMessageChunk(content="好的")
        async def ainvoke(self, messages, **kw):
            sys_text = str(messages[0]) if messages else ""
            if "指代" in sys_text or "改写" in sys_text:
                return AIMessage(content='{"resolved_query": "这单能退吗", "rewritten_query": "这单能退吗"}')
            calls["main"] += 1  # intent 调用才计数
            return AIMessage(content='{"intent": "订单", "confidence": 0.5}')  # 低置信

    class _BigLLM:
        async def ainvoke(self, messages, **kw):
            calls["big"] += 1
            return AIMessage(content='{"intent": "退款退货", "confidence": 0.9}')  # 重判结果

    monkeypatch.setattr(nodes, "get_llm", lambda: _MainLLM())
    monkeypatch.setattr(nodes, "_build_intent_llm", lambda s: _BigLLM())
    import app.agent.nodes as n
    monkeypatch.setattr(n, "Settings", lambda: _SettingsStub("test-big", 0.7))

    g = build_workflow(checkpointer=InMemorySaver())
    out = await g.ainvoke({"raw_message": "这单能退吗", "conversation_id": 72},
                          {"configurable": {"thread_id": "i1"}})
    # 重判结果覆盖首轮
    intent_rows = [t for t in out["trace"] if t["node"] == "intent"]
    assert intent_rows[0]["payload"]["intent"] == "退款退货"
    assert intent_rows[0]["payload"]["escalated"] is True
    assert calls["main"] == 1 and calls["big"] == 1


@pytest.mark.asyncio
async def test_intent_node_no_escalation_when_conf_high(monkeypatch):
    """主模型高置信 → 不升级,只调一次。"""
    from app.agent import nodes
    from app.agent.workflow import build_workflow

    calls = {"main": 0, "big": 0}

    class _MainLLM:
        """双兼容桩:coref 走 ainvoke(返 coref JSON),intent 走 ainvoke(计数)。"""
        def bind_tools(self, tools, **kw):
            return self
        async def astream(self, messages, **kw):
            yield AIMessageChunk(content="好的")
        async def ainvoke(self, messages, **kw):
            sys_text = str(messages[0]) if messages else ""
            if "指代" in sys_text or "改写" in sys_text:
                return AIMessage(content='{"resolved_query": "快递到哪了", "rewritten_query": "快递到哪了"}')
            calls["main"] += 1  # intent 调用才计数
            return AIMessage(content='{"intent": "物流", "confidence": 0.95}')

    class _BigLLM:
        async def ainvoke(self, messages, **kw):
            calls["big"] += 1
            return AIMessage(content='{"intent": "物流", "confidence": 0.1}')

    monkeypatch.setattr(nodes, "get_llm", lambda: _MainLLM())
    monkeypatch.setattr(nodes, "_build_intent_llm", lambda s: _BigLLM())
    import app.agent.nodes as n
    monkeypatch.setattr(n, "Settings", lambda: _SettingsStub("test-big", 0.7))

    g = build_workflow(checkpointer=InMemorySaver())
    out = await g.ainvoke({"raw_message": "快递到哪了", "conversation_id": 73},
                          {"configurable": {"thread_id": "i2"}})
    intent_rows = [t for t in out["trace"] if t["node"] == "intent"]
    assert intent_rows[0]["payload"]["intent"] == "物流"
    assert intent_rows[0]["payload"]["escalated"] is False
    assert calls["main"] == 1 and calls["big"] == 0
