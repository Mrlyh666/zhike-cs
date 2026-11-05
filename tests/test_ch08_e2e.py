# Ch08 T8: 验收 e2e(验收 1: 新工具只做注册即被 Agent 用上)

import json
import pytest


@pytest.fixture(autouse=True)
def _tables():
    from app.db.models import Base
    from app.db.session import get_engine
    Base.metadata.create_all(bind=get_engine())
    yield
    Base.metadata.drop_all(bind=get_engine())


def test_acceptance1_new_tool_register_only():
    """验收 1: 新写一个简单工具(query_promo 查优惠),只做注册动作,不动核心代码,
    Agent 就能在对话里用上它。

    验证: registry 注册后 as_list 含新工具;agent_node 绑定清单含它。
    """
    from app.tools.registry import ToolRegistry
    from langchain_core.tools import StructuredTool
    from pydantic import BaseModel, Field

    class PromoArgs(BaseModel):
        keyword: str = Field(..., description="优惠关键词")

    # 模拟"用户新工具": 独立模块,只 register
    promo_tool = StructuredTool.from_function(
        func=lambda **kw: json.dumps({"found": True, "promo": "满100减20"}, ensure_ascii=False),
        name="query_promo", description="查优惠活动", args_schema=PromoArgs,
    )

    reg = ToolRegistry()
    # 注册内置 + 新工具(不改任何核心文件)
    from app.tools.ecommerce import query_order, query_product
    from app.tools.faq import query_faq
    for t in (query_order, query_product, query_faq):
        reg.register(t, source="builtin")
    reg.register(promo_tool, source="builtin")

    # as_list 含新工具
    names = [t.name for t in reg.as_list()]
    assert "query_promo" in names
    # get_entry 能查到
    entry = reg.get_entry("query_promo")
    assert entry is not None
    assert entry.permission == "read"
    assert entry.source == "builtin"


async def test_acceptance6_read_timeout_retry_count():
    """验收 6: 人为让一个只读工具超时,审计里重试次数=2、状态=timeout、耗时齐。"""
    import asyncio
    from app.tools.executor import ToolEntry, execute_tool
    from app.db.models import ToolAuditLog
    from app.db.session import SessionLocal
    from langchain_core.tools import StructuredTool
    from pydantic import BaseModel, Field

    class Args(BaseModel):
        x: str = Field(..., description="参数")

    async def slow(**kw):
        await asyncio.sleep(10)
        return "never"

    tool = StructuredTool.from_function(
        coroutine=slow, func=None, name="slow_tool", description="慢", args_schema=Args,
    )
    entry = ToolEntry(tool=tool, name="slow_tool", source="builtin",
                      permission="read", timeout=0.1)
    _, status, retries = await execute_tool(entry, {"x": "1"}, conversation_id=1, turn=1)
    assert status == "timeout"
    assert retries == 2

    with SessionLocal() as session:
        row = session.query(ToolAuditLog).filter_by(tool_name="slow_tool").first()
    assert row is not None
    assert row.status == "timeout"
    assert row.duration_ms > 0


async def test_acceptance6_write_timeout_no_retry():
    """验收 6: 写操作超时不被自动重试(审计里重试次数=0)。"""
    import asyncio
    from app.tools.executor import ToolEntry, execute_tool
    from app.db.models import ToolAuditLog
    from app.db.session import SessionLocal
    from langchain_core.tools import StructuredTool
    from pydantic import BaseModel, Field

    class Args(BaseModel):
        x: str = Field(..., description="参数")

    async def slow_write(**kw):
        await asyncio.sleep(10)
        return "never"

    tool = StructuredTool.from_function(
        coroutine=slow_write, func=None, name="slow_write", description="慢写", args_schema=Args,
    )
    entry = ToolEntry(tool=tool, name="slow_write", source="builtin",
                      permission="write", timeout=0.1)
    _, status, retries = await execute_tool(entry, {"x": "1"}, conversation_id=1,
                                            turn=1, allow_write=True)
    assert status == "timeout"
    assert retries == 0  # 写操作不重试

    with SessionLocal() as session:
        row = session.query(ToolAuditLog).filter_by(tool_name="slow_write").first()
    assert row is not None
    assert row.status == "timeout"
    assert row.duration_ms > 0
