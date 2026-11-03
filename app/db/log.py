"""落痕写入器:供 /chat 调用,落痕不应打断对话(DB 异常吞掉并记日志)。"""
import json
import logging

from sqlalchemy.orm import Session, sessionmaker

from app.db.models import Base, Conversation, ConversationTrace, Message
from app.db.session import SessionLocal, engine

logger = logging.getLogger(__name__)


def _init() -> None:
    Base.metadata.create_all(engine)


def ensure_conversation(
    session_id: str, user: str, session_factory: sessionmaker | None = None
) -> int:
    """返回 conversation.id;session_id 已存在则复用。"""
    if session_factory is None:
        _init()
        session_factory = SessionLocal
    with session_factory() as session:  # type: Session
        conv = (
            session.query(Conversation).filter_by(session_id=session_id).one_or_none()
        )
        if conv is None:
            conv = Conversation(session_id=session_id, user=user, status="open")
            session.add(conv)
            session.commit()
        return conv.id


def append_message(
    conversation_id: int,
    role: str,
    content: str,
    tool_calls: list | None = None,
    tool_call_id: str | None = None,
    session_factory: sessionmaker | None = None,
) -> None:
    """同步追加消息并自行 commit;任何 DB 异常记日志吞掉,不向上抛。"""
    if session_factory is None:
        session_factory = SessionLocal
    try:
        with session_factory() as session:  # type: Session
            session.add(
                Message(
                    conversation_id=conversation_id,
                    role=role,
                    content=content,
                    tool_calls=tool_calls,
                    tool_call_id=tool_call_id,
                )
            )
            session.commit()
    except Exception:
        logger.exception("落痕写入失败 conversation_id=%s", conversation_id)


def append_trace_row(
    conversation_id: int | None,
    node: str,
    payload: dict | None = None,
    duration_ms: int | None = None,
    session_factory: sessionmaker | None = None,
) -> None:
    """节点级轨迹落库(Ch05 spec §9.1):节点行由 logging 节点统一 flush(C7)。

    SQLAlchemy insert 直接构造 ConversationTrace,fail-silent(DB 故障不阻塞对话)。
    """
    if session_factory is None:
        session_factory = SessionLocal
    try:
        with session_factory() as session:  # type: Session
            session.add(
                ConversationTrace(
                    conversation_id=conversation_id,
                    node=node,
                    payload=json.dumps(payload, ensure_ascii=False) if payload else None,
                    duration_ms=duration_ms,
                )
            )
            session.commit()
    except Exception:
        logger.exception("trace 落库失败 node=%s", node)


def mark_handled(conversation_id: int) -> None:
    """create_ticket 成功后调用,置 status='handled'。"""
    with SessionLocal() as session:  # type: Session
        conv = session.get(Conversation, conversation_id)
        if conv is not None:
            conv.status = "handled"
            session.commit()
