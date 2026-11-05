"""Ch07 摘要任务:层2超预算时后台异步摘要,不阻塞当前轮。"""
import time


def cap_segments(segments: list[str], max_segments: int) -> list[str]:
    """段落上限:超过 max_segments 丢弃最旧段(滚动丢弃,不重写已存在段)。"""
    if len(segments) <= max_segments:
        return list(segments)
    return segments[-max_segments:]


class SummarizeTask:
    """per-conversation 摘要任务,进程内 _summary_in_flight 字典管理在途标记。"""

    _in_flight: dict[int, bool] = {}

    def __init__(self, conv_id: int):
        self.conv_id = conv_id
        self.in_flight = SummarizeTask._in_flight.get(conv_id, False)

    async def trigger(self, layer2_tokens: int, layer2_budget: int) -> None:
        """层2超预算且未在途 → 标记在途(摘要实际执行走 run_summary_task)。"""
        if layer2_tokens <= layer2_budget:
            return
        if self.in_flight:
            return  # 在途守卫:跳过本轮触发
        SummarizeTask._in_flight[self.conv_id] = True
        self.in_flight = True

    def clear_in_flight(self) -> None:
        """摘要完成/失败后清除在途标记。"""
        SummarizeTask._in_flight[self.conv_id] = False
        self.in_flight = False


async def run_summary_task(conv_id: int, layer2_messages: list[dict],
                           upto_msg_id: int, llm) -> str | None:
    """完整摘要执行:层2消息 → LLM 梗概 → 落 conversation_summaries 表。

    uk_conv_seq 兜底幂等;失败 fail-silent(返回 None,已落段不回滚)。
    """
    from sqlalchemy import func as sa_func

    from app.context.logger import ContextLogger
    from app.context.summary_prompt import (
        SUMMARY_PROMPT_TEMPLATE, build_summary_dialogue)
    from app.db.models import ConversationSummary
    from app.db.session import SessionLocal

    dialogue = build_summary_dialogue(layer2_messages)
    if not dialogue.strip():
        return None
    t0 = time.monotonic()
    logger = ContextLogger()
    try:
        resp = await llm.ainvoke(SUMMARY_PROMPT_TEMPLATE.format(dialogue=dialogue))
        gist = (resp.content or "").strip()
        if not gist:
            raise ValueError("empty summary output")
        with SessionLocal() as session:
            max_seq = (
                session.query(sa_func.max(ConversationSummary.seq))
                .filter(ConversationSummary.conversation_id == conv_id)
                .scalar()
            ) or 0
            session.add(ConversationSummary(
                conversation_id=conv_id,
                layer1_from_msg_id=layer2_messages[0].get("id", 0),
                summary_upto_msg_id=upto_msg_id,
                summary=gist,
                seq=max_seq + 1,
            ))
            session.commit()
        logger.log_summary_done(
            conv_id=conv_id, seq=max_seq + 1, upto_msg=upto_msg_id,
            tokens=len(gist) // 4, elapsed_ms=int((time.monotonic() - t0) * 1000),
        )
        return gist
    except Exception as e:  # fail-silent:摘要失败不阻塞主链路
        try:
            logger.log_summary_fail(conv_id=conv_id, seq=0, error=str(e)[:200])
        except Exception:
            pass
        return None
