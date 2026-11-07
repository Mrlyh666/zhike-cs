"""Ch09 /review 后台页 API:待审队列列表/详情/通过/驳回(spec §8)。

列表拉取前先 process_pending() 批量标准化归并积压行(裁定见 pipeline 模块注释);
通过/驳回委托 pipeline(知识库写回依赖在该层可注入/可 patch)。
"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.db.models import LowConfidenceQuestion, ReviewQueue
from app.db.session import SessionLocal
from app.flywheel.pipeline import approve_review, process_pending, reject_review

router = APIRouter(prefix="/api/review", tags=["review"])


@router.get("/queue")
def review_queue_list() -> list[dict]:
    """待审队列列表(全部状态;前端按状态过滤)。"""
    process_pending()
    with SessionLocal() as session:
        rows = session.query(ReviewQueue).order_by(ReviewQueue.id.desc()).all()
        return [{"id": q.id, "normalized_question": q.normalized_question,
                 "ai_suggested_answer": q.ai_suggested_answer,
                 "occurrence_count": q.occurrence_count,
                 "review_status": q.review_status} for q in rows]


@router.get("/queue/{queue_id}")
def review_queue_detail(queue_id: int) -> dict:
    """详情:缺口行 + 归并进来的用户原话(含落池时召回快照)。"""
    with SessionLocal() as session:
        q = session.get(ReviewQueue, queue_id)
        if q is None:
            raise HTTPException(status_code=404, detail="review_queue not found")
        sources = session.query(LowConfidenceQuestion).filter(
            LowConfidenceQuestion.matched_review_id == queue_id
        ).all()
        return {
            "id": q.id, "normalized_question": q.normalized_question,
            "ai_suggested_answer": q.ai_suggested_answer,
            "occurrence_count": q.occurrence_count, "review_status": q.review_status,
            "approved_answer": q.approved_answer,
            "sources": [{"id": s.id, "raw_question": s.raw_question,
                         "source": s.source, "retrieved_chunks": s.retrieved_chunks,
                         "created_at": s.created_at.isoformat()} for s in sources],
        }


class ApproveReq(BaseModel):
    approved_answer: str


@router.post("/queue/{queue_id}/approve")
def review_queue_approve(queue_id: int, req: ApproveReq) -> dict:
    """通过:核准答案走 ch03 单条落库写回知识库,状态置通过。"""
    with SessionLocal() as session:
        if session.get(ReviewQueue, queue_id) is None:
            raise HTTPException(status_code=404, detail="review_queue not found")
    result = approve_review(queue_id, req.approved_answer)
    return {"queue_id": queue_id, "review_status": "通过", **result}


@router.post("/queue/{queue_id}/reject")
def review_queue_reject(queue_id: int) -> dict:
    with SessionLocal() as session:
        if session.get(ReviewQueue, queue_id) is None:
            raise HTTPException(status_code=404, detail="review_queue not found")
    return reject_review(queue_id)
