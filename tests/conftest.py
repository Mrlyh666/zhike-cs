"""测试全局环境:必须在任何 app.db 导入之前设置 DB_URL。

conftest.py 在所有调用顺序(pytest tests/test_db.py、全量、IDE 单文件)
下都先于测试模块导入,保证引擎单例不会在未设 DB_URL 时指向真实 MySQL。
"""
import os

os.environ.setdefault("DB_URL", "sqlite://")
# Ch03:单测不触真实外部服务——嵌入 key 强制空(语义路径走降级),Milvus 指向不可达本地地址;
# setdefault 与 DB_URL 同模式,个别测试需要时仍可显式覆盖
os.environ.setdefault("SILICONFLOW_API_KEY", "")
os.environ.setdefault("MILVUS_URI", "http://127.0.0.1:1")

import pytest


@pytest.fixture(autouse=True)
def _builtin_tools_registered():
    """Ch08:默认注册内置四只读工具 + create_ticket factory 进全局 registry。

    生产里这段由 app/main.py lifespan 做;测试不走 lifespan,
    agent_node 经 get_global_registry() 从空 registry 取不到工具会把每次
    tool_call 判"未知工具"(不发 tool 帧)。autouse fixture 补上,
    与 lifespan 顺序保持一致(注册四只读 + 登记 factory,不连 MCP)。
    """
    from app.tools.registry import (
        ToolRegistry,
        get_global_registry,
        init_global_registry,
    )
    from app.tools.ecommerce import query_order, query_product
    from app.tools.faq import query_faq
    from app.tools.ticket import make_create_ticket_tool

    reg = ToolRegistry()
    # Ch08: query_logistics 下线(物流走 mcp:logistics),与生产 lifespan 登记一致
    for t in (query_order, query_product, query_faq):
        reg.register(t, source="builtin")
    reg.register_factory(
        "create_ticket", lambda cid: make_create_ticket_tool(cid or 0),
        source="builtin",
    )
    init_global_registry(reg)
    yield
