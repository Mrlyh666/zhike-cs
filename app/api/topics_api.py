"""Ch10 主题分类旁路 API(spec §8):批量归类 + 主题分布 + 类目问题列表。

实时对话主链路不触本模块(纯旁路);classify-batch 手动触发,把问题池未归类
行攒批过分类器,结果落 topic_classifications 喂主题分布页。
分类器未训练/不可用 → 503(fail-open,不裸栈);无待归类 → {"classified": 0}。
"""
from fastapi import APIRouter, HTTPException, Query
from sqlalchemy.exc import IntegrityError

from app.db.models import LowConfidenceQuestion, TopicClassification
from app.db.session import SessionLocal
from app.topics.service import get_classifier
from app.topics.taxonomy import LABELS

router = APIRouter(prefix="/api/topics", tags=["topics"])

_VALID_LABELS = set(LABELS)


@router.post("/classify-batch")
def classify_batch(limit: int = Query(500, ge=1, le=2000)) -> dict:
    """问题池未归类行(id 升序,limit)→ 分类 → 写表;幂等,重复触发 classified=0。"""
    clf = get_classifier()
    if clf is None:
        raise HTTPException(status_code=503, detail="分类器未训练或不可用(先跑 ch10 训练)")
    try:
        with SessionLocal() as session:
            done = {r[0] for r in session.query(TopicClassification.question_id).all()}
            rows = (
                session.query(LowConfidenceQuestion)
                .order_by(LowConfidenceQuestion.id)
                .all()
            )
            pending = [r for r in rows if r.id not in done][:limit]
            if not pending:
                return {"classified": 0}
            predicted = clf.predict([r.raw_question for r in pending])
            for r, labs in zip(pending, predicted):
                labs = [l for l in labs if l in _VALID_LABELS] or ["其他"]
                session.add(TopicClassification(question_id=r.id, labels=labs))
            try:
                session.commit()
            except IntegrityError:
                # 并发/重复触发撞 question_id 唯一键 → 回滚视为已归类(兜底,不 503)
                session.rollback()
            return {"classified": len(pending)}
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001 —— DB/推理异常不裸栈
        raise HTTPException(status_code=503, detail=f"归类失败: {exc}") from exc


@router.get("/stats")
def topics_stats() -> list[dict]:
    """17 类问题量分布(零计数类也返回),按 LABELS 顺序。"""
    try:
        with SessionLocal() as session:
            rows = session.query(TopicClassification.labels).all()
        counts = {label: 0 for label in LABELS}
        for (labs,) in rows:
            for l in labs or []:
                if l in counts:
                    counts[l] += 1
        return [{"label": label, "count": counts[label]} for label in LABELS]
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=f"统计失败: {exc}") from exc


@router.get("/questions")
def topics_questions(label: str = Query(..., min_length=1)) -> list[dict]:
    """某类目下的问题列表(join 问题池原文)。"""
    if label not in _VALID_LABELS:
        raise HTTPException(status_code=422, detail=f"label 必须是 17 类之一: {label}")
    try:
        with SessionLocal() as session:
            pairs = (
                session.query(TopicClassification, LowConfidenceQuestion)
                .join(
                    LowConfidenceQuestion,
                    TopicClassification.question_id == LowConfidenceQuestion.id,
                )
                .all()
            )
            out = []
            for tc, lcq in pairs:
                if label in (tc.labels or []):
                    out.append({
                        "id": tc.id,
                        "question": lcq.raw_question,
                        "labels": tc.labels,
                        "classified_at": tc.classified_at.isoformat()
                        if tc.classified_at
                        else None,
                    })
            return out
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=f"查询失败: {exc}") from exc
