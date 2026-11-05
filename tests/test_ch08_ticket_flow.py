# Ch08 T6: 建单确认流(intent 分支 + 核对追问 + interrupt + Command resume)

import json
import pytest


@pytest.fixture(autouse=True)
def _tables():
    from app.db.models import Base
    from app.db.session import get_engine
    Base.metadata.create_all(bind=get_engine())
    yield
    Base.metadata.drop_all(bind=get_engine())


def _make_dual_stub(intent_json: str, check_json: str):
    """桩 LLM: ainvoke+astream,3次调用(coref→intent→ticket_check)。"""
    from langchain_core.messages import AIMessage, AIMessageChunk

    class _TripleStub:
        def __init__(self):
            self._call = 0

        def bind_tools(self, tools):
            return self

        def _next(self) -> str:
            self._call += 1
            if self._call == 1:
                return self._raw  # coref: 原样透传(解析失败降级)
            elif self._call == 2:
                return self._intent
            else:
                return self._check

        async def ainvoke(self, messages):
            return AIMessage(content=self._next())

        async def astream(self, messages):
            yield AIMessageChunk(content=self._next())

    stub = _TripleStub()
    stub._raw = "帮我建个工单"
    stub._intent = intent_json
    stub._check = check_json
    return stub


async def test_ticket_info_missing_returns_followup():
    """信息缺(无描述) → ticket_check 返追问文本,不 interrupt。"""
    from app.agent.workflow import build_workflow
    from langgraph.checkpoint.memory import InMemorySaver

    intent_json = json.dumps({"intent": "建工单", "confidence": 0.95, "resolved_query": "帮我建个工单"})
    check_json = json.dumps({"complete": False, "missing": ["description"], "followup": "请描述一下您遇到的问题"})

    g = build_workflow(checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": "t6-missing"}}

    import app.core.llm as llm_mod
    import app.agent.nodes as nodes_mod
    orig = llm_mod.get_llm
    stub = _make_dual_stub(intent_json, check_json)
    llm_mod.get_llm = lambda: stub
    nodes_mod.get_llm = lambda: stub
    try:
        result = await g.ainvoke(
            {"raw_message": "帮我建个工单", "conversation_id": None},
            cfg,
        )
    finally:
        llm_mod.get_llm = orig

    assert "请描述" in str(result.get("agent_text", ""))


async def test_ticket_info_complete_interrupts():
    """信息齐 → 图停在 interrupt,ticket_preview 有值。"""
    from app.agent.workflow import build_workflow
    from langgraph.checkpoint.memory import InMemorySaver

    intent_json = json.dumps({"intent": "建工单", "confidence": 0.95, "resolved_query": "帮我建个工单,商品有质量问题"})
    check_json = json.dumps({
        "complete": True, "ticket_type": "商品问题", "description": "商品有质量问题",
    })

    g = build_workflow(checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": "t6-complete"}}

    import app.core.llm as llm_mod
    import app.agent.nodes as nodes_mod
    orig = llm_mod.get_llm
    stub = _make_dual_stub(intent_json, check_json)
    llm_mod.get_llm = lambda: stub
    nodes_mod.get_llm = lambda: stub
    try:
        result = await g.ainvoke(
            {"raw_message": "帮我建个工单,商品有质量问题", "conversation_id": None},
            cfg,
        )
    finally:
        llm_mod.get_llm = orig

    # interrupt 后: graph state 有 pending 任务 + interrupts 含 preview
    snapshot = g.get_state(cfg)
    assert snapshot.next, "图应停在 interrupt(pending 任务非空)"
    interrupts = snapshot.tasks[0].interrupts
    assert interrupts, "应有 interrupt 值"
    assert interrupts[0].value.get("type") == "ticket_preview"


async def test_ticket_confirm_creates_ticket():
    """resume=confirm → tickets 表 +1,回复含工单号。"""
    from app.agent.workflow import build_workflow
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.types import Command
    from app.db.models import Ticket
    from app.db.session import SessionLocal

    intent_json = json.dumps({"intent": "建工单", "confidence": 0.95, "resolved_query": "帮我建个工单,商品有质量问题"})
    check_json = json.dumps({
        "complete": True, "ticket_type": "商品问题", "description": "商品有质量问题",
    })

    g = build_workflow(checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": "t6-confirm"}}

    import app.core.llm as llm_mod
    import app.agent.nodes as nodes_mod
    orig = llm_mod.get_llm
    stub = _make_dual_stub(intent_json, check_json)
    llm_mod.get_llm = lambda: stub
    nodes_mod.get_llm = lambda: stub
    try:
        await g.ainvoke(
            {"raw_message": "帮我建个工单,商品有质量问题", "conversation_id": None},
            cfg,
        )
        result = await g.ainvoke(Command(resume={"action": "confirm"}), cfg)
    finally:
        llm_mod.get_llm = orig

    with SessionLocal() as session:
        count = session.query(Ticket).count()
    assert count >= 1
    assert "工单" in str(result) or "ticket" in str(result).lower()


async def test_ticket_cancel_no_ticket_denied_audit():
    """resume=cancel → tickets 表不变,审计 blocked。"""
    from app.agent.workflow import build_workflow
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.types import Command
    from app.db.models import Ticket, ToolAuditLog
    from app.db.session import SessionLocal

    intent_json = json.dumps({"intent": "建工单", "confidence": 0.95, "resolved_query": "帮我建个工单,商品有质量问题"})
    check_json = json.dumps({
        "complete": True, "ticket_type": "商品问题", "description": "商品有质量问题",
    })

    g = build_workflow(checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": "t6-cancel"}}

    import app.core.llm as llm_mod
    import app.agent.nodes as nodes_mod
    orig = llm_mod.get_llm
    stub = _make_dual_stub(intent_json, check_json)
    llm_mod.get_llm = lambda: stub
    nodes_mod.get_llm = lambda: stub
    try:
        await g.ainvoke(
            {"raw_message": "帮我建个工单,商品有质量问题", "conversation_id": None},
            cfg,
        )
        result = await g.ainvoke(Command(resume={"action": "cancel"}), cfg)
    finally:
        llm_mod.get_llm = orig

    with SessionLocal() as session:
        count = session.query(Ticket).count()
    assert count == 0
    with SessionLocal() as session:
        audit = session.query(ToolAuditLog).filter_by(tool_name="create_ticket").first()
    assert audit is not None
    assert audit.status == "blocked"
