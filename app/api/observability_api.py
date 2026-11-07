"""Ch09 可观测 API:Langfuse handler 工厂(fail-open)+ 按意图 token 聚合。

fail-open 铁律(spec §4):未配置/构造失败/不可达 → None/[] + warning,
对话与页面照常,观测是旁路不是主链。
"""
import logging

from fastapi import APIRouter

from app.core.config import Settings, settings

logger = logging.getLogger(__name__)

router = APIRouter(tags=["observability"])


def _CallbackHandler(**kw):  # 测试 patch 点;真实实现在函数体内延迟导入
    from langfuse.callback import CallbackHandler
    return CallbackHandler(**kw)


def make_langfuse_handler(metadata: dict | None = None):
    """未配置/构造失败 → None(对话照常);配置齐 → 每请求一个 handler。"""
    try:
        s = Settings()
        if not (s.langfuse_public_key and s.langfuse_secret_key):
            return None
        return _CallbackHandler(
            public_key=s.langfuse_public_key,
            secret_key=s.langfuse_secret_key,
            host=s.langfuse_host,
            session_id=(metadata or {}).get("session_id"),
            metadata=metadata or {},
        )
    except Exception as exc:  # noqa: BLE001 —— fail-open
        logger.warning("Langfuse handler 创建失败(对话照常): %s", exc)
        return None


def _fetch_traces() -> list:
    """Langfuse trace 拉取(patch 点);v2 SDK get_traces,失败抛给调用方。"""
    from langfuse import Langfuse
    lf = Langfuse(public_key=settings.langfuse_public_key,
                  secret_key=settings.langfuse_secret_key,
                  host=settings.langfuse_host)
    return lf.get_traces(limit=1000).data


def cost_by_intent() -> list[dict]:
    """按意图聚合 token 花销;不可达/无数据 → []。"""
    agg: dict[str, dict] = {}
    try:
        traces = _fetch_traces()
    except Exception as exc:  # noqa: BLE001
        logger.warning("cost-by-intent 拉取失败: %s", exc)
        return []
    for t in traces:
        meta = getattr(t, "metadata", None) or {}
        intent = meta.get("intent") if isinstance(meta, dict) else None
        if not intent:
            continue
        usage = getattr(t, "usage", None) or {}
        tokens = usage.get("total", 0) if isinstance(usage, dict) else 0
        row = agg.setdefault(intent, {"intent": intent, "total_tokens": 0, "req_count": 0})
        row["total_tokens"] += tokens or 0
        row["req_count"] += 1
    return sorted(agg.values(), key=lambda r: -r["total_tokens"])


@router.get("/api/observability/cost-by-intent")
def cost_by_intent_endpoint() -> list[dict]:
    return cost_by_intent()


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
