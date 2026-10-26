"""DB 基建测试:sqlite 下 create_all + SessionLocal 增查四张表。"""
import os

os.environ["DB_URL"] = "sqlite://"

from sqlalchemy.orm import Session  # noqa: E402

from app.db.models import (  # noqa: E402
    Base,
    Conversation,
    Faq,
    Message,
    Ticket,
)
from app.db.session import SessionLocal, get_engine  # noqa: E402


def setup_function():
    Base.metadata.drop_all(get_engine())
    Base.metadata.create_all(get_engine())


def test_create_and_read_all_tables():
    with SessionLocal() as session:  # type: Session
        conv = Conversation(session_id="s1", user="alice", status="open")
        session.add(conv)
        session.flush()

        msg = Message(
            conversation_id=conv.id,
            role="tool",
            content="查询结果",
            tool_call_id="c1",
        )
        ticket = Ticket(
            conversation_id=conv.id,
            description="衣服有质量问题",
            ticket_type="after_sales",
            status="processing",
        )
        faq = Faq(question="退货政策是什么?", answer="7天无理由退货", category="退货")
        session.add_all([msg, ticket, faq])
        session.commit()

        got_conv = session.query(Conversation).one()
        assert got_conv.session_id == "s1"
        assert got_conv.user == "alice"
        assert got_conv.status == "open"
        assert got_conv.created_at is not None

        got_msg = session.query(Message).one()
        assert got_msg.role == "tool"
        assert got_msg.content == "查询结果"
        assert got_msg.tool_call_id == "c1"
        assert got_msg.tool_calls is None
        assert got_msg.conversation_id == conv.id

        got_ticket = session.query(Ticket).one()
        assert got_ticket.ticket_no is not None and got_ticket.ticket_no > 0
        assert got_ticket.description == "衣服有质量问题"
        assert got_ticket.ticket_type == "after_sales"
        assert got_ticket.status == "processing"

        got_faq = session.query(Faq).one()
        assert got_faq.question == "退货政策是什么?"
        assert got_faq.answer == "7天无理由退货"
        assert got_faq.category == "退货"


def test_ticket_no_autoincrement():
    with SessionLocal() as session:
        conv = Conversation(session_id="s2", user="bob")
        session.add(conv)
        session.flush()
        session.add_all(
            [
                Ticket(conversation_id=conv.id, description="d1", ticket_type="t"),
                Ticket(conversation_id=conv.id, description="d2", ticket_type="t"),
            ]
        )
        session.commit()
        nos = sorted(t.ticket_no for t in session.query(Ticket).all())
        assert nos[0] > 0 and nos[1] == nos[0] + 1
