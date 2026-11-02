"""DB 基建测试:sqlite 下 create_all + SessionLocal 增查四张表。"""
from sqlalchemy.orm import Session  # noqa: E402

from app.db.models import (  # noqa: E402
    Base,
    Conversation,
    Faq,
    Message,
    Ticket,
)
from app.db.seed import seed_conversations  # noqa: E402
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


def test_seed_conversations(tmp_path):
    (tmp_path / "demo_a.md").write_text(
        "user: 怎么退货\nassistant: 7 天内无理由退货\nuser: 运费呢\nassistant: 满 99 免运费\n",
        encoding="utf-8",
    )
    r = seed_conversations(dir=tmp_path)
    assert r == {"seeded": 1, "skipped": 0}
    with SessionLocal() as session:
        conv = session.query(Conversation).filter_by(session_id="demo_a").one()
        assert conv.user == "seed" and conv.status == "open"
        msgs = session.query(Message).filter_by(conversation_id=conv.id).order_by(Message.id).all()
        assert [(m.role, m.content) for m in msgs] == [
            ("user", "怎么退货"), ("assistant", "7 天内无理由退货"),
            ("user", "运费呢"), ("assistant", "满 99 免运费"),
        ]


def test_seed_conversations_idempotent(tmp_path):
    (tmp_path / "demo_b.md").write_text("user: 你好\nassistant: 您好\n", encoding="utf-8")
    seed_conversations(dir=tmp_path)
    assert seed_conversations(dir=tmp_path) == {"seeded": 0, "skipped": 1}
    with SessionLocal() as session:
        assert session.query(Message).count() == 2  # 未重复灌入


def test_conversation_trace_model_roundtrip():
    """Ch05 T1:conversation_traces 表往返;匿名会话 conversation_id 为 NULL。"""
    from app.db.models import ConversationTrace

    with SessionLocal() as session:
        session.add(ConversationTrace(node="retrieval", payload='{"hits": 3}',
                                      duration_ms=42))
        session.commit()
        row = session.query(ConversationTrace).one()
        assert row.node == "retrieval" and row.payload == '{"hits": 3}'
        assert row.duration_ms == 42
        assert row.conversation_id is None
        assert row.created_at is not None
