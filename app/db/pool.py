"""低置信问题落池(ch04/ch09):self_check 与三入口统一出口;落池失败静默。

ch09 扩展:source 由调用方给(retrieval_low_conf/self_check/user_feedback);
retrieved_chunks 为召回片段快照(Top5×200 字截断,没走检索为 None)。
"""
import logging

from app.db.models import LowConfidenceQuestion
from app.db.session import SessionLocal

logger = logging.getLogger(__name__)

_SNAPSHOT_TOP_K = 5
_SNAPSHOT_CHARS = 200


def clip_snapshot(chunks: list[dict] | None) -> list[dict] | None:
    """快照截断:Top 5 条、每条原文 200 字(spec §10 裁定);落池与 gate 快照共用。"""
    if not chunks:
        return None
    return [
        {**c, "content": (c.get("content") or "")[:_SNAPSHOT_CHARS]}
        for c in chunks[:_SNAPSHOT_TOP_K]
    ]


def add_low_confidence_question(
    raw_question: str, reason: str, conversation_id: int | None = None,
    source: str = "self_check", retrieved_chunks: list[dict] | None = None,
) -> None:
    """低置信问题入池(统一出口);失败静默记日志,对话链路不断。"""
    try:
        with SessionLocal() as session:
            session.add(
                LowConfidenceQuestion(
                    conversation_id=conversation_id,
                    raw_question=raw_question,
                    source=source,
                    reason=reason,
                    retrieved_chunks=clip_snapshot(retrieved_chunks),
                )
            )
            session.commit()
    except Exception as exc:  # noqa: BLE001 —— 落池失败不影响对话
        logger.warning("低置信问题落池失败: %s", exc)
