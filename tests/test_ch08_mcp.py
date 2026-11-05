# Ch08 T5: MCP Server + Client 接入 + refresh

import pytest

from app.tools.registry import ToolRegistry


@pytest.fixture()
def registry():
    reg = ToolRegistry()
    # 注册一个内置工具
    from langchain_core.tools import StructuredTool
    from pydantic import BaseModel, Field

    class Args(BaseModel):
        order_id: str = Field(..., description="订单号")

    tool = StructuredTool.from_function(
        func=lambda **kw: '{"found": true}', name="query_order",
        description="订单查询", args_schema=Args,
    )
    reg.register(tool, source="builtin")
    return reg


def test_mcp_manager_discover_unreachable():
    """MCP Server 不可达 → discover 返回空列表,不抛(优雅跳过)。"""
    from app.api.mcp_client import McpManager

    async def _run():
        mgr = McpManager(servers={"logistics": {"url": "http://127.0.0.1:1/mcp", "transport": "http"}})
        return await mgr.discover()

    result = _run()
    # 用 asyncio 跑
    import asyncio
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
    servers = loop.run_until_complete(result)
    assert servers == []  # 不可达 → 空


def test_mcp_manager_discover_success(registry, monkeypatch):
    """MCP Server 可达 → 返回 server 名列表,工具登记进 registry。"""
    from app.api.mcp_client import McpManager
    from langchain_core.tools import StructuredTool
    from pydantic import BaseModel, Field

    # 桩 get_tools 返回两个工具
    class MArgs(BaseModel):
        order_id: str = Field(..., description="订单号")

    fake_tools = [
        StructuredTool.from_function(
            func=lambda **kw: '{"trace": []}', name="get_logistics_trace",
            description="物流轨迹", args_schema=MArgs,
        ),
    ]

    async def _fake_get_tools(self, *, server_name=None):
        return fake_tools

    import app.api.mcp_client as mcp_mod
    monkeypatch.setattr(
        mcp_mod.MultiServerMCPClient, "get_tools", _fake_get_tools
    )

    async def _run():
        mgr = McpManager(servers={"logistics": {"url": "http://localhost:8901/mcp", "transport": "http"}})
        return await mgr.discover_and_register(registry)

    import asyncio
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
    servers = loop.run_until_complete(_run())
    assert "logistics" in servers
    # registry 里有 mcp:logistics 的工具
    names = [t.name for t in registry.as_list()]
    assert "get_logistics_trace" in names


def test_tools_api_get():
    """GET /api/tools 返回当前清单。"""
    from fastapi.testclient import TestClient
    from app.main import app

    client = TestClient(app)
    resp = client.get("/api/tools")
    assert resp.status_code == 200
    data = resp.json()
    assert isinstance(data, list)


def test_tools_api_refresh(registry):
    """POST /api/tools/refresh 200。"""
    from fastapi.testclient import TestClient
    from app.main import app

    client = TestClient(app)
    resp = client.post("/api/tools/refresh")
    assert resp.status_code == 200
    data = resp.json()
    assert "servers" in data


# ── Server 真进程集成(需要起 Server 进程,默认跳过) ─────────────

@pytest.mark.skipif(
    True, reason="需要 MCP Server 真进程,手工演示时去掉 skip"
)
async def test_mcp_server_real_process():
    """真进程集成:起 logistics_server.py → Client get_tools 含 get_logistics_trace。"""
    import subprocess
    import time
    from langchain_mcp_adapters.client import MultiServerMCPClient

    proc = subprocess.Popen(
        ["python", "-m", "mcp_servers.logistics_server"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        time.sleep(3)  # 等 Server 起来
        client = MultiServerMCPClient({
            "logistics": {"url": "http://localhost:8901/mcp", "transport": "http"},
        })
        tools = await client.get_tools()
        names = [t.name for t in tools]
        assert "get_logistics_trace" in names
    finally:
        proc.terminate()
        proc.wait()
