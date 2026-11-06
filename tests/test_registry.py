"""tests for app/tools/registry.py —— 注册表、超时、重试、错误防护。"""
import asyncio
import json

import pytest
from langchain_core.tools import BaseTool

from app.tools.registry import TOOLS, build_request_tools, run_tool


class _StubTool(BaseTool):
    """测试桩:可配置异步行为(睡眠/异常/调用计数)。"""

    name: str = "stub"
    description: str = "stub tool"
    sleep_seconds: float = 0.0
    raise_exc: bool = False
    calls: int = 0

    def _run(self, *args, **kwargs) -> str:  # pragma: no cover
        raise NotImplementedError

    async def _arun(self, *args, **kwargs) -> str:
        self.calls += 1
        if self.sleep_seconds:
            await asyncio.sleep(self.sleep_seconds)
        if self.raise_exc:
            raise RuntimeError("boom")
        return "{}"


def _stub(**kwargs) -> _StubTool:
    return _StubTool(**kwargs)


def test_tools_registry_contains_exactly_3_readonly_tools():
    # Ch08: query_logistics 下线,物流查询由 mcp:logistics Server 接管(spec §9)
    names = [t.name for t in TOOLS]
    assert names == ["query_order", "query_product", "query_faq"]


def test_build_request_tools_appends_create_ticket():
    tools = build_request_tools(conversation_id=1)
    assert tools[: len(TOOLS)] == TOOLS
    assert tools[-1].name == "create_ticket"


@pytest.mark.asyncio
async def test_run_tool_timeout_returns_tool_error_without_raising():
    stub = _stub(name="query_slow", sleep_seconds=10)
    result = await run_tool(stub, {})
    payload = json.loads(result)
    assert "tool_error" in payload
    assert stub.calls == 2  # 只读工具超时后重试 1 次,仍错误


@pytest.mark.asyncio
async def test_run_tool_readonly_retried_once():
    stub = _stub(name="query_x", raise_exc=True)
    result = await run_tool(stub, {})
    assert "tool_error" in json.loads(result)
    assert stub.calls == 2  # 初次 + 重试 1 次


@pytest.mark.asyncio
async def test_run_tool_write_tool_not_retried():
    stub = _stub(name="create_ticket", sleep_seconds=10)
    result = await run_tool(stub, {})
    assert "tool_error" in json.loads(result)
    assert stub.calls == 1  # 写工具不重试


@pytest.mark.asyncio
async def test_run_tool_exception_returns_tool_error():
    stub = _stub(name="query_x", raise_exc=True, sleep_seconds=0)
    result = await run_tool(stub, {})
    assert "tool_error" in json.loads(result)


@pytest.mark.asyncio
async def test_run_tool_success_returns_result_text():
    stub = _stub(name="query_ok")
    result = await run_tool(stub, {})
    assert result == "{}"
    assert stub.calls == 1
