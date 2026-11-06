"""Ch09 CSAT:工单反馈标记 + 满意度问卷提交(spec §6)。

状态机(T1/T2 共用):
  👍 resolved → resolved(任意态直达,幂等)
  👎 unresolved → open/processing → csat_pending;resolved 保持;csat_pending 保持
  问卷提交 → csat_pending 一律回 processing;其他态不动(评价历史仍落行)
"""
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.db.models import CsatSurvey, Ticket
from app.db.session import SessionLocal

router = APIRouter(tags=["csat"])


class FeedbackAction(BaseModel):
    action: Literal["resolved", "unresolved"]


class SurveyReq(BaseModel):
    # Ch09 T4 裁定:conversation_id 可选——前端只有 sessionId(UUID)拿不到 DB id;
    # ticket_id 给了就后端从工单行取;两者都缺才 422
    conversation_id: int | None = None
    ticket_id: int | None = None
    score: int = Field(ge=1, le=5)
    comment: str | None = None


@router.post("/api/tickets/{ticket_no}/feedback")
def ticket_feedback(ticket_no: int, req: FeedbackAction) -> dict:
    """工单满意度反馈标记(Ch07 前端 👍/👎 接后端)。"""
    with SessionLocal() as session:
        ticket = session.get(Ticket, ticket_no)
        if ticket is None:
            raise HTTPException(status_code=404, detail="ticket not found")
        if req.action == "resolved":
            ticket.status = "resolved"  # 任意态直达 resolved(含 csat_pending 回退)
        elif ticket.status not in ("resolved", "csat_pending"):
            ticket.status = "csat_pending"  # resolved/csat_pending 态 👎 保持原态
        session.commit()
        return {"ticket_no": ticket.ticket_no, "status": ticket.status}


@router.post("/api/csat/survey", status_code=201)
def submit_survey(req: SurveyReq) -> dict:
    """满意度问卷提交:落独立调查表;csat_pending 工单回 processing。

    conversation_id 兜底链:显式传入 > ticket 行反查;两者皆缺 422。
    """
    with SessionLocal() as session:
        ticket = None
        if req.ticket_id is not None:
            ticket = session.get(Ticket, req.ticket_id)
            if ticket is None:
                raise HTTPException(status_code=404, detail="ticket not found")
        conv_id = req.conversation_id
        if conv_id is None:
            if ticket is None:
                raise HTTPException(
                    status_code=422,
                    detail="conversation_id required when ticket_id absent",
                )
            conv_id = ticket.conversation_id
        survey = CsatSurvey(
            conversation_id=conv_id,
            ticket_id=req.ticket_id,
            score=req.score,
            comment=req.comment,
        )
        session.add(survey)
        if ticket is not None and ticket.status == "csat_pending":
            ticket.status = "processing"  # 评价过的工单回处理中(裁定见 plan Global Constraints)
        # Ch09 T3:user_feedback 入口——低分评价把该轮用户问题送进飞轮问题池;
        # 用户原话用工单 description(建单时的原始诉求),快照尽力回捞此处为 None(问卷链路无 State)
        if ticket is not None and req.score <= 3:
            from app.db.pool import add_low_confidence_question
            add_low_confidence_question(
                ticket.description, "用户反馈未解决",
                conversation_id=conv_id, source="user_feedback",
            )
        session.commit()
        session.refresh(survey)
        return {"survey_id": survey.id}
