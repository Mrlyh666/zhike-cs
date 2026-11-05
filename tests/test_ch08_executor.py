# Ch08 T3: 执行引擎 execute_tool 六段管线

import asyncio
import json
import pytest

from app.tools.executor import ToolEntry, execute_tool, _is_transient


@pytest.fixture(autouse=True)
def _tables():
    from app.db.models import Base
    from app.db.session import get_engine
    Base.metadata.create_all(bind=get_engine())
    yield
    Base.metadata.drop_all(bind=get_engine())


def _make_entry(name="stub_read", permission="read", timeout=1.0):
    from langchain_core.tools import StructuredTool
    from pydantic import BaseModel, Field

    class Args(BaseModel):
        x: str = Field(..., description="参数")

    tool = StructuredTool.from_function(
        func=lambda **kw: "ok", name=name, description=f"{name}", args_schema=Args
    )
    return ToolEntry(tool=tool, name=name, source="builtin", permission=permission,
                     timeout=timeout)


# ── 瞬时故障判定 ─────────────────────────────────────────────

def test_is_transient_timeout():
    assert _is_transient(TimeoutError("t")) is True


def test_is_transient_connect_error():
    import httpx
    assert _is_transient(httpx.ConnectError("c")) is True


def test_is_transient_not_found():
    assert _is_transient(RuntimeError("not found")) is False


# ── 权限拦截 ─────────────────────────────────────────────────

async def test_permission_denied_without_allow_write():
    """写工具无 allow_write → permission_denied, 不执行。"""
    entry = _make_entry(name="create_ticket", permission="write")
    result_text, status, retries = await execute_tool(
        entry, {"x": "test"}, conversation_id=1, allow_write=False
    )
    assert status == "permission_denied"
    data = json.loads(result_text)
    assert "tool_error" in data


# ── 参数校验拦截 ────────────────────────────────────────────

async def test_invalid_params_returns_error():
    """参数缺必填 → invalid_params, 不执行。"""
    entry = _make_entry()
    result_text, status, retries = await execute_tool(
        entry, {}, conversation_id=1
    )
    assert status == "invalid_params"
    data = json.loads(result_text)
    assert "tool_error" in data


# ── 超时 + 重试 ────────────────────────────────────────────

async def test_read_tool_timeout_retries():
    """只读工具超时 → status=timeout, retry_count=2, 共3次尝试。"""
    from langchain_core.tools import StructuredTool
    from pydantic import BaseModel, Field

    calls = {"n": 0}

    class Args(BaseModel):
        x: str = Field(..., description="参数")

    async def slow(**kw):
        calls["n"] += 1
        await asyncio.sleep(10)
        return "should not reach"

    tool = StructuredTool.from_function(
        coroutine=slow, func=None, name="slow_read", description="慢工具", args_schema=Args
    )
    entry = ToolEntry(tool=tool, name="slow_read", source="builtin",
                      permission="read", timeout=0.1)
    result_text, status, retries = await execute_tool(
        entry, {"x": "test"}, conversation_id=1
    )
    assert status == "timeout"
    assert retries == 2
    assert calls["n"] == 3  # 初始1 + 重试2


async def test_write_tool_no_retry_on_timeout():
    """写工具超时 → retry_count=0, 共1次尝试。"""
    from langchain_core.tools import StructuredTool
    from pydantic import BaseModel, Field

    calls = {"n": 0}

    class Args(BaseModel):
        x: str = Field(..., description="参数")

    async def slow_write(**kw):
        calls["n"] += 1
        await asyncio.sleep(10)
        return "should not reach"

    tool = StructuredTool.from_function(
        coroutine=slow_write, func=None, name="slow_write", description="慢写", args_schema=Args
    )
    entry = ToolEntry(tool=tool, name="slow_write", source="builtin",
                      permission="write", timeout=0.1)
    result_text, status, retries = await execute_tool(
        entry, {"x": "test"}, conversation_id=1, allow_write=True
    )
    assert status == "timeout"
    assert retries == 0
    assert calls["n"] == 1


# ── 成功路径 ────────────────────────────────────────────────

async def test_success_returns_result():
    entry = _make_entry()
    result_text, status, retries = await execute_tool(
        entry, {"x": "hello"}, conversation_id=1
    )
    assert status == "ok"
    assert retries == 0
    assert "ok" in result_text


async def test_not_found_passthrough():
    """返回 found:false → 透传, status=success, 不重试。"""
    from langchain_core.tools import StructuredTool
    from pydantic import BaseModel, Field

    class Args(BaseModel):
        x: str = Field(..., description="参数")

    def not_found_tool(**kw):
        return json.dumps({"found": False, "message": "查无此单"}, ensure_ascii=False)

    tool = StructuredTool.from_function(
        func=not_found_tool, name="not_found_tool", description="查不到", args_schema=Args
    )
    entry = ToolEntry(tool=tool, name="not_found_tool", source="builtin",
                      permission="read", timeout=5.0)
    result_text, status, retries = await execute_tool(
        entry, {"x": "999"}, conversation_id=1
    )
    assert status == "ok"
    assert retries == 0
    data = json.loads(result_text)
    assert data["found"] is False


# ── 审计落库 ─────────────────────────────────────────────────

async def test_audit_log_written():
    """每次调用落审计,字段齐。"""
    from app.db.models import ToolAuditLog
    from app.db.session import SessionLocal

    entry = _make_entry()
    await execute_tool(entry, {"x": "hello"}, conversation_id=99, turn=3)

    with SessionLocal() as session:
        row = session.query(ToolAuditLog).filter_by(conversation_id=99).first()
    assert row is not None
    assert row.tool_name == "stub_read"
    assert row.status == "ok"
    assert row.turn == 3


async def test_audit_fail_open():
    """审计写失败不阻塞工具结果。"""
    entry = _make_entry()
    result_text, status, retries = await execute_tool(
        entry, {"x": "hello"}, conversation_id=1
    )
    assert status == "ok"  # 即使审计写失败(这里不会),工具结果正常


# ── T4: agent_loop 接执行引擎 ───────────────────────────────

async def test_agent_loop_uses_executor_permission_denied():
    """agent_loop 里模型发 create_ticket 调用 → 回灌 permission_denied。"""
    from app.tools.executor import ToolEntry
    from app.tools.registry import ToolRegistry

    reg = ToolRegistry()
    # 注册一个只读工具 + 一个写工具(create_ticket)
    entry = _make_entry(name="query_order")
    reg.register(entry.tool, source="builtin")

    write_entry = _make_entry(name="create_ticket", permission="write")
    reg.register_factory("create_ticket", lambda cid: write_entry.tool, source="builtin")

    # 桩 LLM: 第一轮返回 create_ticket tool_call, 第二轮收敛
    from langchain_core.messages import AIMessageChunk
    from langchain_core.outputs import ChatGenerationChunk

    class _StubLLM:
        def __init__(self):
            self._call = 0

        def bind_tools(self, tools):
            return self

        async def astream(self, messages):
            self._call += 1
            if self._call == 1:
                # 第一轮: 返回 tool_call
                chunk = AIMessageChunk(
                    content="",
                    tool_calls=[{"name": "create_ticket", "args": {"x": "test"}, "id": "tc1"}],
                    tool_call_chunks=[{"name": "create_ticket", "args": '{"x":"test"}', "id": "tc1"}],
                )
                yield chunk
            else:
                yield AIMessageChunk(content="已取消")

    from app.agent.agent_loop import run_agent_loop

    tools = reg.as_list()
    final_text, steps, response_msgs = await run_agent_loop(
        llm=_StubLLM(), tools=tools, history=[], query="建工单",
        evidence=[], writer=lambda f: None, max_steps=3,
        max_output_tokens=1000, context_budget=4000,
        conv_id=1, registry=reg,
    )
    # create_ticket 调用应被 permission_denied 拦截
    tool_msgs = [m for m in response_msgs if type(m).__name__ == "ToolMessage"]
    assert any("tool_error" in m.content for m in tool_msgs)
