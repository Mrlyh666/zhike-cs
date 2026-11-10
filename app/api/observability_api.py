"""Ch09 可观测 API:Langfuse handler 工厂(fail-open)+ 按意图 token 聚合。

fail-open 铁律(spec §4):未配置/构造失败/不可达 → None/[] + warning,
对话与页面照常,观测是旁路不是主链。
"""
import contextvars
import logging
from typing import Any

from fastapi import APIRouter

from app.core.config import Settings, settings

logger = logging.getLogger(__name__)

router = APIRouter(tags=["observability"])


def _CallbackHandler(**kw):  # 测试 patch 点;默认代理自定义 trace/span 回调
    from app.observability.langfuse_handler import LangfuseChatCallback
    return LangfuseChatCallback(**kw)


# 当前请求的 handler 句柄(intent 归因用)。ContextVar 按请求上下文隔离:
# 并发 chat 各请求读写各自副本,不会互相覆盖串号(模块级全局会串)。
_current_handler: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "lf_current_handler", default=None)


def set_current_handler(h: Any) -> None:
    """chat 流式入口在请求开始时绑定当前 handler(仅本请求上下文可见)。"""
    _current_handler.set(h)


def clear_current_handler() -> None:
    """请求结束(finally)清理,防残留句柄影响后续复用上下文的请求。"""
    _current_handler.set(None)


def notify_langfuse_intent(intent: str) -> None:
    """intent_node 完成后通知 handler(fail-open,观测是旁路)。"""
    handler = _current_handler.get()
    if handler is not None:
        try:
            handler.set_intent(intent)
        except Exception as exc:  # noqa: BLE001 —— 与本文件其他 fail-open 分支同口径
            logger.warning("Langfuse intent 归因失败(对话照常): %s", exc)


def make_langfuse_handler(metadata: dict | None = None):
    """未配置/构造失败 → None(对话照常);配置齐 → 每请求一个 handler。"""
    try:
        s = Settings()
        if not (s.langfuse_public_key and s.langfuse_secret_key):
            return None
        handler = _CallbackHandler(
            public_key=s.langfuse_public_key,
            secret_key=s.langfuse_secret_key,
            host=s.langfuse_host,
            session_id=(metadata or {}).get("session_id"),
            metadata=metadata or {},
        )
        set_current_handler(handler)  # intent_node 归因用
        return handler
    except Exception as exc:  # noqa: BLE001 —— fail-open
        logger.warning("Langfuse handler 创建失败(对话照常): %s", exc)
        return None


def _fetch_traces() -> list:
    """Langfuse trace 拉取(patch 点);v2 SDK get_traces,失败抛给调用方。

    limit 上限 100(服务端校验),更多需走分页。
    """
    return _langfuse_client().get_traces(limit=100).data


def _langfuse_client():
    from langfuse import Langfuse
    return Langfuse(public_key=settings.langfuse_public_key,
                    secret_key=settings.langfuse_secret_key,
                    host=settings.langfuse_host)


def cost_by_intent() -> list[dict]:
    """按意图聚合 token 花销。

    SDK get_traces 的 trace 对象可能无 usage 字段(真实服务端如此)——
    usage 缺失时按 trace_id 回退拉 observations 聚合 token(量小,N+1 可接受)。
    不可达/无数据 → [](fail-open)。
    """
    agg: dict[str, dict] = {}
    try:
        traces = _fetch_traces()
    except Exception as exc:  # noqa: BLE001
        logger.warning("cost-by-intent 拉取失败: %s", exc)
        return []
    lf = None
    for t in traces:
        meta = getattr(t, "metadata", None) or {}
        intent = meta.get("intent") if isinstance(meta, dict) else None
        if not intent:
            continue
        row = agg.setdefault(intent, {"intent": intent, "total_tokens": 0, "req_count": 0})
        row["req_count"] += 1
        usage = getattr(t, "usage", None) or {}
        tokens = usage.get("total", 0) if isinstance(usage, dict) else 0
        if tokens:
            row["total_tokens"] += tokens
            continue
        try:  # 真实 trace 无 usage → 从 GENERATION observations 回退聚合
            if lf is None:
                lf = _langfuse_client()
            for o in lf.get_observations(trace_id=getattr(t, "id", None)).data:
                row["total_tokens"] += getattr(o, "totalTokens", 0) or 0
        except Exception as exc:  # noqa: BLE001 —— 单条 trace 拉取失败不影响整体
            logger.warning("observations 拉取失败 trace=%s: %s", getattr(t, "id", "?"), exc)
    return sorted(agg.values(), key=lambda r: -r["total_tokens"])


_cost_cache: dict = {"ts": 0.0, "data": []}  # 页面层缓存;cost 聚合 N+1 较慢


@router.get("/api/observability/cost-by-intent")
def cost_by_intent_endpoint() -> list[dict]:
    import time
    if time.time() - _cost_cache["ts"] < 60:
        return _cost_cache["data"]
    data = cost_by_intent()
    _cost_cache.update(ts=time.time(), data=data)
    return data


@router.get("/api/eval/trend")
def eval_trend() -> list[dict]:
    """eval_runs 按时间升序;畸形 metrics 行容错跳过(Review Focus 5)。"""
    from app.db.models import EvalRun
    from app.db.session import SessionLocal

    out = []
    with SessionLocal() as session:
        rows = session.query(EvalRun).order_by(EvalRun.created_at).all()
        for r in rows:
            metrics = r.metrics
            if not isinstance(metrics, dict):
                continue  # 畸形行(JSON 解析失败/非 dict)跳过
            out.append({"id": r.id, "created_at": r.created_at.isoformat(),
                        "triggered_by": r.triggered_by, "metrics": metrics})
    return out


# ── B 组:最近对话 + 按天成本(一次拉取,不碰 N+1 的 observations 回退) ──

_recent_cache: dict = {"ts": 0.0, "data": {"traces": [], "by_day": []}}


def _recent_activity() -> dict:
    """最近 50 条 trace + 按天聚合,token 取精确值。

    usage 缺失时按 trace_id 回退拉 GENERATION observations 聚合(与
    cost-by-intent 同模式;N+1 由 60s 端点缓存兜住,最近对话需要精确
    token 才有解读价值)。Langfuse 不可达 → {traces: [], by_day: []}。
    """
    try:
        traces = _fetch_traces()
    except Exception as exc:  # noqa: BLE001
        logger.warning("recent-activity 拉取失败: %s", exc)
        return {"traces": [], "by_day": []}
    items, by_day = [], {}
    lf = None
    for t in traces[:50]:
        meta = getattr(t, "metadata", None) or {}
        intent = meta.get("intent") if isinstance(meta, dict) else None
        usage = getattr(t, "usage", None) or {}
        tokens = usage.get("total", 0) if isinstance(usage, dict) else 0
        if not tokens:  # 精确回退:从 GENERATION observations 聚合
            try:
                if lf is None:
                    lf = _langfuse_client()
                for o in lf.get_observations(trace_id=getattr(t, "id", None)).data:
                    tokens += getattr(o, "totalTokens", 0) or 0
            except Exception as exc:  # noqa: BLE001 —— 单条失败不影响整体
                logger.warning("observations 拉取失败 trace=%s: %s", getattr(t, "id", "?"), exc)
        ts = getattr(t, "timestamp", None)
        ts_str = ts.isoformat() if ts is not None and hasattr(ts, "isoformat") else str(ts or "")
        day = ts_str[:10] or "未知"
        agg = by_day.setdefault(day, {"day": day, "tokens": 0, "count": 0})
        agg["tokens"] += tokens
        agg["count"] += 1
        items.append({"id": getattr(t, "id", ""), "timestamp": ts_str,
                      "intent": intent or "未标注", "total_tokens": tokens})
    by_day_list = sorted(by_day.values(), key=lambda r: r["day"])
    return {"traces": items, "by_day": by_day_list}


@router.get("/api/observability/recent-activity")
def recent_activity_endpoint() -> dict:
    import time
    if time.time() - _recent_cache["ts"] < 60:
        return _recent_cache["data"]
    data = _recent_activity()
    _recent_cache.update(ts=time.time(), data=data)
    return data
