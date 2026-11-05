"""Ch08 T3: 统一执行引擎(spec §7)。

六段管线: 参数校验 → 权限判定 → 超时执行 → 分诊重试 → 结果净化 → 审计落库。
所有工具调用走 execute_tool, 是唯一执行入口。
"""
import asyncio
import json
import time
from dataclasses import dataclass
from typing import Any, Callable

from langchain_core.tools import BaseTool

from app.tools.validate import validate_tool_args


@dataclass
class ToolEntry:
    """注册中心条目: 工具对象 + 元信息。"""

    tool: BaseTool
    name: str
    source: str            # "builtin" 或 "mcp:{server}"
    permission: str        # "read" / "write"
    timeout: float = 10.0
    is_factory: bool = False
    factory: Callable | None = None


_MAX_TRANSIENT_RETRIES = 2   # 瞬时故障最多重试 2 次(共 3 次尝试)
_RETRY_DELAY = 0.5           # 重试间隔(秒)


def _is_transient(exc: Exception) -> bool:
    """瞬时故障判定: 超时 / 连接类错误可重试; 业务错误不重试。"""
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        return True
    # httpx 连接类异常
    try:
        import httpx
        if isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout)):
            return True
    except ImportError:
        pass
    return False


def _error_text(tool_name: str, err: Exception, status: str) -> str:
    """统一错误 JSON 文本(不抛穿)。"""
    msg = str(err) or ("执行超时" if status == "timeout" else "执行失败")
    return json.dumps(
        {"tool_error": f"{tool_name}: [{status}] {msg}"}, ensure_ascii=False
    )


def _format_result(raw: str) -> str:
    """结果净化: 确保合法 JSON, 中文不转义。"""
    try:
        data = json.loads(raw)
        return json.dumps(data, ensure_ascii=False)
    except (json.JSONDecodeError, TypeError):
        return raw


async def _audit_log(
    tool_name: str, status: str, reason: str | None,
    payload: str | None, conversation_id: int | None, turn: int,
    duration_ms: int | None = None,
) -> None:
    """审计落库 fail-open: 写失败只记 warning, 不阻塞工具执行。

    M2 修复: 用 asyncio.to_thread 把同步 DB 写挪出事件循环, MySQL 不可达时
    不阻塞其他并发请求; reason 截断 300 字符(列宽 String(300),
    MySQL 严格模式超长抛 DataError 把整条审计弄丢)。
    """
    try:
        text = _audit_row(
            tool_name, status, reason, payload, conversation_id, turn, duration_ms
        )
        await asyncio.to_thread(_audit_insert, text)
    except Exception as exc:
        import logging
        logging.getLogger(__name__).warning("审计落库失败(不影响工具执行): %s", exc)


def _audit_row(tool_name: str, status: str, reason: str | None,
               payload: str | None, conversation_id: int | None,
               turn: int, duration_ms: int | None) -> dict:
    """组装审计行(保持字段不变);reason 截断到列宽。"""
    return {
        "conversation_id": conversation_id,
        "turn": turn,
        "tool_name": tool_name,
        "status": status,
        "reason": (reason or "")[:299] or None,
        "payload": payload,
        "duration_ms": duration_ms,
    }


def _audit_insert(row: dict) -> None:
    """同步落库(在 to_thread 线程里跑);异常交给调用方 fail-open。"""
    from app.db.models import ToolAuditLog
    from app.db.session import SessionLocal

    with SessionLocal() as session:
        session.add(ToolAuditLog(**row))
        session.commit()


async def execute_tool(
    entry: ToolEntry,
    args: dict,
    *,
    conversation_id: int | None = None,
    allow_write: bool = False,
    turn: int = 0,
) -> tuple[str, str, int]:
    """统一执行入口。返回 (result_text, status, retry_count)。

    管线:
      ① 参数校验 → invalid_params
      ② 权限判定 → permission_denied
      ③④ 超时执行 + 分诊重试
      ⑤ 结果净化
      ⑥ 审计落库
    """
    name = entry.name
    start = time.monotonic()

    # M1 修复:factory 工具用真实会话重绑(否则工厂闭包绑的是 conv 0,生产 FK 必挂)
    if entry.is_factory and entry.factory and conversation_id is not None:
        entry = ToolEntry(
            tool=entry.factory(conversation_id), name=entry.name,
            source=entry.source, permission=entry.permission,
            timeout=entry.timeout, is_factory=entry.is_factory,
            factory=entry.factory,
        )

    # ① 参数校验
    schema_err = validate_tool_args(entry.tool, args)
    if schema_err is not None:
        await _audit_log(name, "schema_blocked", "参数不合法", json.dumps(args, ensure_ascii=False), conversation_id, turn)
        return schema_err, "invalid_params", 0

    # ② 权限判定
    if entry.permission == "write" and not allow_write:
        reason = "写操作需 allow_write=True 才放行"
        await _audit_log(name, "blocked", reason, json.dumps(args, ensure_ascii=False), conversation_id, turn)
        return json.dumps(
            {"tool_error": f"{name}: 写操作需用户确认后才可执行"}, ensure_ascii=False
        ), "permission_denied", 0

    # ③④ 超时执行 + 分诊重试
    max_retries = 0 if entry.permission == "write" else _MAX_TRANSIENT_RETRIES
    last_exc: Exception | None = None
    raw_result: str | None = None
    retry_count = 0

    for attempt in range(max_retries + 1):
        retry_count = attempt
        try:
            result = await asyncio.wait_for(
                entry.tool.ainvoke(args), timeout=entry.timeout
            )
            raw_result = result if isinstance(result, str) else str(result)
            break  # 成功,退出重试循环
        except Exception as exc:
            last_exc = exc
            if _is_transient(exc) and attempt < max_retries:
                await asyncio.sleep(_RETRY_DELAY)
                continue
            break

    duration_ms = int((time.monotonic() - start) * 1000)

    if raw_result is None:
        # 全部尝试失败
        status = "timeout" if isinstance(last_exc, (TimeoutError, asyncio.TimeoutError)) else "error"
        text = _error_text(name, last_exc, status)
        await _audit_log(name, status, str(last_exc), json.dumps(args, ensure_ascii=False), conversation_id, turn, duration_ms)
        return text, status, retry_count

    # ⑤ 结果净化
    text = _format_result(raw_result)

    # ⑥ 审计落库
    await _audit_log(name, "ok", None, text[:500], conversation_id, turn, duration_ms)
    return text, "ok", retry_count
