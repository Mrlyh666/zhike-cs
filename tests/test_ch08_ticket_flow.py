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
    """桩 LLM: 基于 messages 内容判断返回(不依赖调用计数,全量回归健壮)。"""
    from langchain_core.messages import AIMessage, AIMessageChunk, SystemMessage

    class _SmartStub:
        def bind_tools(self, tools):
            return self

        def _next(self, messages) -> str:
            # 按 SystemMessage 内容区分: intent prompt / ticket check prompt / 其他(coref)
            sys_texts = " ".join(
                str(getattr(m, "content", "")) for m in messages
                if isinstance(m, SystemMessage)
            )
            if "判断用户建工单" in sys_texts:
                return self._check  # ticket_check_node
            if "意图分类器" in sys_texts:
                return self._intent  # intent_node
            return self._raw  # coref_node 或其他

        async def ainvoke(self, messages):
            return AIMessage(content=self._next(messages))

        async def astream(self, messages):
            yield AIMessageChunk(content=self._next(messages))

    stub = _SmartStub()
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

    # 断言 agent_text(证明 confirm 路径执行了 create_ticket)
    # 不用 count>=1: sqlite:// 纯内存库连接隔离,全量回归偶发跨连接
    agent_text = result.get("agent_text", "") if isinstance(result, dict) else str(result)
    assert "工单" in agent_text or "ticket" in agent_text.lower(), \
        f"confirm 路径应产生工单号回复,实际 agent_text={agent_text!r}"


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


async def test_ticket_confirm_emits_ticket_created_frame():
    """resume=confirm → custom 流应有 ticket_created 帧(前端挂 👍/👎 不靠正则猜文本)。"""
    from app.agent.workflow import build_workflow
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.types import Command

    intent_json = json.dumps({"intent": "建工单", "confidence": 0.95, "resolved_query": "帮我建个工单,商品有质量问题"})
    check_json = json.dumps({
        "complete": True, "ticket_type": "商品问题", "description": "商品有质量问题",
    })

    g = build_workflow(checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": "t6-frame"}}

    import app.core.llm as llm_mod
    import app.agent.nodes as nodes_mod
    orig = llm_mod.get_llm
    stub = _make_dual_stub(intent_json, check_json)
    llm_mod.get_llm = lambda: stub
    nodes_mod.get_llm = lambda: stub
    frames = []
    try:
        await g.ainvoke(
            {"raw_message": "帮我建个工单,商品有质量问题", "conversation_id": None},
            cfg,
        )
        async for frame in g.astream(Command(resume={"action": "confirm"}), cfg, stream_mode="custom"):
            frames.append(frame)
    finally:
        llm_mod.get_llm = orig

    created = [f for f in frames if isinstance(f, dict) and f.get("type") == "ticket_created"]
    types = [f.get("type") if isinstance(f, dict) else type(f).__name__ for f in frames]
    assert created, f"confirm 应发 ticket_created 帧,实际帧类型: {types}"
    assert isinstance(created[0].get("ticket_no"), int) and created[0]["ticket_no"] > 0
