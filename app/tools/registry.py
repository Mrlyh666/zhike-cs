"""工具注册表与运行时防护:注册、超时、重试、错误处理(spec §8)。

- TOOLS:模块级只读工具注册表(固定顺序)。
- build_request_tools:按会话补上 create_ticket 写工具。
- run_tool:统一超时(默认 5s,query_faq 覆盖 15s);只读工具(query_*)超时/失败重试 1 次;
  create_ticket(写工具)不重试;任何异常折叠为 {"tool_error": ...} 文本,不抛穿。
"""
import asyncio
import json

from langchain_core.tools import BaseTool

from app.tools.ecommerce import query_order, query_product
from app.tools.faq import query_faq
from app.tools.ticket import make_create_ticket_tool

# 模块级只读工具注册表(固定顺序,勿改动)
# Ch08: query_logistics 下线,物流查询由 mcp:logistics Server 接管(spec §9)
TOOLS: list[BaseTool] = [query_order, query_product, query_faq]

_TOOL_TIMEOUT_SECONDS = 5
# Ch04:query_faq 管线含 LLM 改写(思考模型可达 30s+)+embed+Milvus+rerank,15s 已不够(实测 ~36s)
_TOOL_TIMEOUTS: dict[str, float] = {"query_faq": 45.0}
_MAX_READ_RETRIES = 1  # 只读工具失败后额外重试次数


def build_request_tools(conversation_id: int) -> list[BaseTool]:
    """组装某次会话可用的全部工具:只读注册表 + 会话级 create_ticket。"""
    return TOOLS + [make_create_ticket_tool(conversation_id)]


def _is_read_only(tool: BaseTool) -> bool:
    """只读工具以 query_ 开头;写工具(create_ticket 等)不重试。"""
    return tool.name.startswith("query_")


def _timeout_for(tool: BaseTool) -> float:
    """按工具名查超时覆盖表,未覆盖用默认 5s。"""
    return float(_TOOL_TIMEOUTS.get(tool.name, _TOOL_TIMEOUT_SECONDS))


def _error_text(tool_name: str, err: Exception) -> str:
    """统一错误 JSON 文本(不抛穿);TimeoutError 的 str 为空,给明文。"""
    msg = str(err) or ("执行超时" if isinstance(err, TimeoutError) else "执行失败")
    return json.dumps(
        {"tool_error": f"{tool_name} {msg}"}, ensure_ascii=False
    )


async def run_tool(tool: BaseTool, args: dict) -> str:
    """带超时/重试/错误防护地执行单个工具,总是返回字符串。"""
    retries = _MAX_READ_RETRIES if _is_read_only(tool) else 0
    timeout = _timeout_for(tool)
    for attempt in range(retries + 1):
        try:
            return await asyncio.wait_for(tool.ainvoke(args), timeout=timeout)
        except Exception as exc:  # noqa: BLE001 —— 兜底,含 TimeoutError
            if attempt >= retries:
                return _error_text(tool.name, exc)
    return _error_text(tool.name, RuntimeError("unreachable"))


class ToolRegistry:
    """Ch08 统一注册中心(spec §4):重名拒绝、同 source 全量替换、factory 形态。

    - register(tool, source): 重名抛 ValueError(内置与 MCP 不得互相覆盖)
    - register_factory(name, factory, source): 写工具每轮经 factory 造新实例
    - replace_source(source, tools): MCP refresh 全量替换,其他 source 不动
    - as_list(): 只读形直接列;写工具按需 get_create_ticket 取
    """

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}
        self._sources: dict[str, str] = {}
        self._factories: dict[str, callable] = {}

    def register(self, tool: BaseTool, source: str) -> None:
        if tool.name in self._tools or tool.name in self._factories:
            raise ValueError(f"工具重名拒绝注册: {tool.name}")
        self._tools[tool.name] = tool
        self._sources[tool.name] = source

    def register_factory(self, name: str, factory, source: str) -> None:
        if name in self._tools or name in self._factories:
            raise ValueError(f"工具重名拒绝注册: {name}")
        self._factories[name] = factory
        self._sources[name] = source

    def replace_source(self, source: str, tools: list[BaseTool]) -> None:
        for name, src in list(self._sources.items()):
            if src == source:
                self._tools.pop(name, None)
                self._factories.pop(name, None)
                self._sources.pop(name, None)
        for tool in tools:
            self.register(tool, source)

    def as_list(self) -> list[BaseTool]:
        return list(self._tools.values())

    def get_entry(self, name: str) -> "ToolEntry | None":
        """按工具名查注册条目;未注册返回 None。

        timeout 沿用旧 _TOOL_TIMEOUTS 覆盖表(query_faq 管线含 LLM 改写+embed+
        Milvus+rerank,实测 ~36s,默认 10s 必超时,H3 连带修复)。
        """
        from app.tools.executor import ToolEntry

        timeout = _timeout_for(self._tools[name]) if name in self._tools else 10.0
        if name in self._tools:
            return ToolEntry(
                tool=self._tools[name], name=name,
                source=self._sources[name], permission="read",
                timeout=timeout,
            )
        if name in self._factories:
            return ToolEntry(
                tool=self._factories[name](None),
                name=name, source=self._sources[name], permission="write",
                timeout=timeout, is_factory=True, factory=self._factories[name],
            )
        return None

    def get_create_ticket(self, conv_id: int | None = None):
        """写工具专用取法:拿绑定了指定会话的实例(旧调用点兼容)。"""
        factory = self._factories.get("create_ticket")
        return factory(conv_id) if factory else None


# ── H3: 全局 registry 单例(lifespan 初始化,节点函数无 Request 也能拿) ──
_global_registry: ToolRegistry | None = None


def init_global_registry(reg: ToolRegistry) -> None:
    """lifespan 里调用,初始化全局 registry。"""
    global _global_registry
    _global_registry = reg


def get_global_registry() -> ToolRegistry:
    """节点函数/执行引擎取全局 registry;未初始化时返回空 registry(fail-safe)。"""
    global _global_registry
    if _global_registry is None:
        _global_registry = ToolRegistry()
    return _global_registry
