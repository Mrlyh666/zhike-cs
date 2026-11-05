"""Ch08 T5: MCP Client 生命周期管理(spec §9)。

McpManager: 封装 MultiServerMCPClient,提供 discover/refresh 两个入口。
- discover: 首次连接(服务启动时),连不上的 Server 优雅跳过
- refresh: 全量替换(POST /api/tools/refresh),重建 Client 重读 .env
"""
import logging

from langchain_mcp_adapters.client import MultiServerMCPClient

from app.core.config import settings

logger = logging.getLogger(__name__)


def _build_connections() -> dict:
    """从 .env 构建连接配置;未配置的 Server 不加入(优雅跳过)。"""
    connections = {}
    if settings.mcp_logistics_url:
        connections["logistics"] = {
            "url": settings.mcp_logistics_url, "transport": "http",
        }
    if settings.mcp_aftersales_url:
        connections["aftersales"] = {
            "url": settings.mcp_aftersales_url, "transport": "http",
        }
    return connections


class McpManager:
    """MCP Client 生命周期:discover(首次)/refresh(重建全量替换)。"""

    def __init__(self, servers: dict | None = None):
        self._servers = servers or _build_connections()
        self._client: MultiServerMCPClient | None = None

    def _make_client(self) -> MultiServerMCPClient:
        return MultiServerMCPClient(self._servers, tool_name_prefix=False)

    async def discover(self) -> list[str]:
        """首次连接:逐个 Server 尝试 get_tools,连不上的跳过。返回成功 Server 名列表。"""
        from app.tools.registry import ToolRegistry

        successful = []
        # 逐个 Server 独立连接,一个挂了不影响其他
        for name, conn in self._servers.items():
            try:
                client = MultiServerMCPClient({name: conn})
                tools = await client.get_tools(server_name=name)
                successful.append(name)
                # 不在此处登记,由 discover_and_register 统一做
            except Exception as exc:
                logger.warning("MCP Server [%s] 连接失败(跳过): %s", name, exc)
        return successful

    async def discover_and_register(self, registry) -> list[str]:
        """首次连接 + 登记工具进 registry。返回成功 Server 名列表。"""
        from langchain_core.tools import BaseTool

        successful = []
        for name, conn in self._servers.items():
            try:
                client = MultiServerMCPClient({name: conn})
                tools = await client.get_tools(server_name=name)
                if tools:
                    # 全量替换该 source 的条目
                    registry.replace_source(f"mcp:{name}", tools)
                successful.append(name)
            except Exception as exc:
                logger.warning("MCP Server [%s] 连接失败(跳过): %s", name, exc)
        return successful

    async def refresh(self, registry) -> list[str]:
        """全量替换:aclose 旧 Client,重建,重读 .env,重新 get_tools + register。"""
        # 重建 connections(重读 .env)
        self._servers = _build_connections()
        return await self.discover_and_register(registry)
