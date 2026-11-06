"""Ch07 会话侧栏只读接口(spec §9):列表 + 消息回载,纯查询无鉴权。"""
from fastapi import APIRouter, HTTPException
from sqlalchemy import desc

from app.db.models import Conversation, Message, Ticket
from app.db.session import SessionLocal

router = APIRouter(prefix="/api/conversations", tags=["conversations"])

_FIRST_QUESTION_PREVIEW = 40


@router.get("")
def list_conversations() -> list[dict]:
    """全部会话列表(新在前):id、session_id、user、首问预览、created_at、摘要/工单徽章。"""
    db = SessionLocal()
    try:
        convs = db.query(Conversation).order_by(desc(Conversation.id)).all()
        # 批量查有工单的会话集合(一次查询,避免逐会话 N+1)
        ticket_conv_ids = {
            row[0] for row in db.query(Ticket.conversation_id).distinct().all()
        }
        out = []
        for c in convs:
            first = (
                db.query(Message)
                .filter(Message.conversation_id == c.id, Message.role == "user")
                .order_by(Message.id)
                .first()
            )
            first_q = (first.content if first else "")[:_FIRST_QUESTION_PREVIEW]
            has_summary = (
                db.query(Message.summary)
                .filter(Message.conversation_id == c.id, Message.summary.isnot(None))
                .first()
                is not None
            )
            out.append({
                "id": c.id,
                "session_id": c.session_id,
                "user": c.user,
                "first_question": first_q,
                "created_at": c.created_at.isoformat() if c.created_at else None,
                "has_summary": has_summary,
                "has_ticket": c.id in ticket_conv_ids,
            })
        return out
    finally:
        db.close()


@router.get("/{conversation_id}/messages")
def get_conversation_messages(conversation_id: int) -> list[dict]:
    """某会话全部消息(历史完整回载):id、role、content、tool_calls、created_at。"""
    db = SessionLocal()
    try:
        conv = db.get(Conversation, conversation_id)
        if conv is None:
            raise HTTPException(status_code=404, detail="conversation not found")
        msgs = (
            db.query(Message)
            .filter(Message.conversation_id == conversation_id)
            .order_by(Message.id)
            .all()
        )
        return [
            {
                "id": m.id,
                "role": m.role,
                "content": m.content,
                "tool_calls": m.tool_calls,
                "created_at": m.created_at.isoformat() if m.created_at else None,
            }
            for m in msgs
        ]
    finally:
        db.close()
