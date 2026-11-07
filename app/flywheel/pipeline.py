"""Ch09 飞轮流水线(spec §7):标准化 → 查重归并 → 待审队列;审核动作。

ingest 触发时机裁定:不在对话链路同步跑(会拖慢对话),由 /review 列表接口
拉取前对积压行(matched_review_id IS NULL)批量触发——审核人打开页面时数据已标准化。
"""
import json
import logging

from langchain_core.messages import HumanMessage, SystemMessage

from app.core.llm import get_llm
from app.db.models import LowConfidenceQuestion, ReviewQueue
from app.db.session import SessionLocal
from app.knowledge.builder import add_single_knowledge  # 模块级绑定(测试可 patch)
from app.prompts.flywheel import DEDUP_PROMPT, NORMALIZE_PROMPT

logger = logging.getLogger(__name__)


def _llm_or_default(llm):
    return llm if llm is not None else get_llm()


def normalize_question(raw: str, llm=None) -> dict:
    """口语原话 → {question, suggested_answer};解析失败抛给调用方降级。"""
    import asyncio

    llm = _llm_or_default(llm)

    async def _call():
        return await llm.ainvoke([SystemMessage(content=NORMALIZE_PROMPT.format(raw=raw)),
                                  HumanMessage(content=raw)])

    resp = asyncio.run(_call())
    data = json.loads(resp.content)
    return {"question": data["question"], "suggested_answer": data["suggested_answer"]}


def ingest_low_confidence(lcq_id: int, llm=None) -> dict:
    """单条原话 → 标准化 → 查重归并。返回 {"action": "merged"|"created", "queue_id"}。"""
    import asyncio

    llm = _llm_or_default(llm)
    with SessionLocal() as session:
        lcq = session.get(LowConfidenceQuestion, lcid := lcq_id)
        if lcq is None:
            raise ValueError(f"lcq {lcq_id} 不存在")

        norm = normalize_question(lcq.raw_question, llm=llm)  # 同步函数(内部自桥接事件循环)

        pending = session.query(ReviewQueue).filter_by(review_status="待审").all()
        matched = None
        if pending:
            candidates = json.dumps(
                [{"id": q.id, "question": q.normalized_question} for q in pending],
                ensure_ascii=False)

            async def _dedup():
                return await llm.ainvoke([
                    SystemMessage(content=DEDUP_PROMPT.format(
                        question=norm["question"], candidates=candidates)),
                    HumanMessage(content=norm["question"]),
                ])

            resp = asyncio.run(_dedup())
            try:
                mid = json.loads(resp.content).get("matched_id")
                matched = int(mid) if mid is not None else None
            except (json.JSONDecodeError, TypeError, ValueError):
                matched = None

        if matched is not None:
            q = session.get(ReviewQueue, matched)
            q.occurrence_count += 1
            lcq.matched_review_id = q.id
            session.commit()
            return {"action": "merged", "queue_id": q.id}

        q = ReviewQueue(normalized_question=norm["question"],
                        ai_suggested_answer=norm["suggested_answer"])
        session.add(q)
        session.flush()
        lcq.matched_review_id = q.id
        session.commit()
        return {"action": "created", "queue_id": q.id}


def process_pending(llm=None) -> list[dict]:
    """批量处理积压行(matched_review_id IS NULL);/review 列表接口拉取前调用。"""
    with SessionLocal() as session:
        backlog = session.query(LowConfidenceQuestion).filter(
            LowConfidenceQuestion.matched_review_id.is_(None)
        ).all()
        ids = [r.id for r in backlog]
    return [ingest_low_confidence(i, llm=llm) for i in ids]


def _default_backends() -> tuple:
    """知识库写回后端工厂(可 patch):真实 MilvusKB + embed_query(函数即嵌入器)。"""
    from app.core.config import settings
    from app.knowledge.builder import MilvusKB
    from app.knowledge.embedding import embed_query
    return MilvusKB(settings.milvus_uri), embed_query


def approve_review(queue_id: int, approved_answer: str,
                   milvus=None, embed=None) -> dict:
    """审核通过:核准答案走 ch03 单条落库写回知识库,状态置通过。"""
    if milvus is None or embed is None:
        milvus, embed = _default_backends()

    with SessionLocal() as session:
        q = session.get(ReviewQueue, queue_id)
        if q is None:
            raise ValueError(f"review_queue {queue_id} 不存在")
        result = add_single_knowledge(q.normalized_question, approved_answer,
                                      milvus=milvus, embed=embed)
        q.approved_answer = approved_answer
        q.review_status = "通过"
        session.commit()
    return result


def reject_review(queue_id: int) -> dict:
    """审核驳回:状态置驳回,不落知识库。"""
    with SessionLocal() as session:
        q = session.get(ReviewQueue, queue_id)
        if q is None:
            raise ValueError(f"review_queue {queue_id} 不存在")
        q.review_status = "驳回"
        session.commit()
        return {"queue_id": queue_id, "review_status": q.review_status}
