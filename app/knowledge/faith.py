"""faith_cases 台账写入(ch04):uk_eval_id 幂等 upsert + 复发退回(用户 DDL 权威语义)。

- 一题一行(eval_id 唯一):重复判编造 → 刷新 answer/reason/citations/strategy + seen_count+1;
- status ∈ {已解决, 无需解决} 时再次判编造 → 退回"未解决"、resolution 清空、
  resolved_at 保留(标「复发」)——台账上空着的 resolution 等于没有交代;
- 写入失败抛出(T9 eval 侧调用,非对话链路,失败即评估中断,不静默)。
"""
import logging
from datetime import datetime

from sqlalchemy import select

from app.db.models import FaithCase
from app.db.session import SessionLocal

logger = logging.getLogger(__name__)


def upsert_faith_case(case: dict) -> None:
    """按 eval_id 幂等写入编造个案;复发退回未解决。case 需含 eval_id/bucket/query/answer/reason,
    可选 citations(list)/strategy/judge_model。"""
    eval_id = case["eval_id"]
    with SessionLocal() as session:
        row = session.execute(
            select(FaithCase).where(FaithCase.eval_id == eval_id)
        ).scalar_one_or_none()
        if row is None:
            row = FaithCase(
                eval_id=eval_id,
                bucket=case["bucket"],
                query=case["query"],
                seen_count=0,  # python 端 default 不在 flush 前生效,下方 +=1 需要初值
                status="未解决",
            )
            session.add(row)
        row.bucket = case["bucket"]
        row.query = case["query"]
        row.answer = case["answer"]
        row.reason = case["reason"]
        row.citations = case.get("citations")
        row.strategy = case.get("strategy") or row.strategy
        row.judge_model = case.get("judge_model") or row.judge_model
        row.seen_count += 1
        row.last_seen_at = datetime.now()  # ORM 侧显式刷新(重复判编造=最近一次)
        if row.status in ("已解决", "无需解决"):
            # 复发:退回未解决,清处置说明;resolved_at 保留以标「复发」
            row.status = "未解决"
            row.resolution = ""
        session.commit()
        logger.info("faith_cases upsert eval_id=%s seen_count=%s status=%s",
                    eval_id, row.seen_count, row.status)
