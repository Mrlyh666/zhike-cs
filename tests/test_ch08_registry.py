# Ch08 T1: ToolRegistry 统一注册中心(重名拒绝/全量替换/只读形)

import pytest

from app.tools.registry import ToolRegistry


def _tool(name: str):
    from langchain_core.tools import StructuredTool

    return StructuredTool.from_function(
        func=lambda **kw: "ok", name=name, description=f"{name} 工具"
    )


def test_register_and_list():
    reg = ToolRegistry()
    reg.register(_tool("query_order"), source="builtin")
    names = [t.name for t in reg.as_list()]
    assert "query_order" in names


def test_register_duplicate_rejected():
    reg = ToolRegistry()
    reg.register(_tool("query_order"), source="builtin")
    with pytest.raises(ValueError, match="重名"):
        reg.register(_tool("query_order"), source="builtin")


def test_replace_source_full_swap():
    reg = ToolRegistry()
    reg.register(_tool("mcp_a"), source="mcp:kb")
    reg.register(_tool("mcp_b"), source="mcp:kb")
    # 同 source 全量替换: 新列表不含旧 mcp_a/mcp_b
    reg.replace_source("mcp:kb", [_tool("mcp_a2"), _tool("mcp_c")])
    names = [t.name for t in reg.as_list()]
    assert "mcp_a2" in names and "mcp_c" in names
    assert "mcp_a" not in names and "mcp_b" not in names


def test_replace_source_keeps_other_sources():
    reg = ToolRegistry()
    reg.register(_tool("query_order"), source="builtin")
    reg.register(_tool("mcp_a"), source="mcp:kb")
    reg.replace_source("mcp:kb", [])
    names = [t.name for t in reg.as_list()]
    assert "query_order" in names and "mcp_a" not in names


def test_create_ticket_factory_shape():
    """create_ticket 走 factory: 每次取都是一个可调新实例,绑定当前会话参数。"""
    reg = ToolRegistry()

    def _factory(conv_id=None):
        return _tool("create_ticket")

    reg.register_factory("create_ticket", _factory, source="builtin")
    t1 = reg.get_create_ticket(conv_id=1)
    t2 = reg.get_create_ticket(conv_id=2)
    assert t1 is not None and t2 is not None
    assert t1.name == "create_ticket"
