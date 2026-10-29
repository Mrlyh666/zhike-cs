"""低置信问题落池(ch04):只 self_check 入口(useful=false);检索空不入池、user_feedback 留 ch09。

落池失败(DB 故障)吞掉记日志——对话链路不因落池失败而断;faith_cases 台账写入在 T9(eval 侧)。
"""
import logging

from app.db.models import LowConfidenceQuestion
from app.db.session import SessionLocal

logger = logging.getLogger(__name__)


def add_low_confidence_question(
    raw_question: str, reason: str, conversation_id: int | None = None
) -> None:
    """低置信问题入池(source='self_check',用户 DDL 权威);失败静默记日志。"""
    try:
        with SessionLocal() as session:
            session.add(
                LowConfidenceQuestion(
                    conversation_id=conversation_id,
                    raw_question=raw_question,
                    source="self_check",
                    reason=reason,
                )
            )
            session.commit()
    except Exception as exc:  # noqa: BLE001 —— 落池失败不影响对话
        logger.warning("低置信问题落池失败: %s", exc)
