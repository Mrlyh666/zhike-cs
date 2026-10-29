"""DB 工具测试:query_faq / make_create_ticket_tool(sqlite 内存库)。"""
import json  # noqa: E402

from app.db.models import (  # noqa: E402
    Base,
    Conversation,
    Ticket,
)
from app.db.seed import seed  # noqa: E402
from app.db.session import SessionLocal, get_engine  # noqa: E402
from app.tools.faq import like_faq_rows, query_faq  # noqa: E402
from app.tools.ticket import make_create_ticket_tool  # noqa: E402


def setup_function():
    Base.metadata.drop_all(get_engine())
    Base.metadata.create_all(get_engine())
    seed()


def test_query_faq_hit():
    raw = query_faq.invoke({"keyword": "退货"})
    data = json.loads(raw)
    assert data["found"] is True
    assert 0 < len(data["faqs"]) <= 3
    assert all("退货" in f["question"] for f in data["faqs"])


def test_query_faq_miss():
    raw = query_faq.invoke({"keyword": "邮费"})
    data = json.loads(raw)
    assert data == {"found": False}


def test_like_faq_rows():
    rows = like_faq_rows("退")
    assert len(rows) == 2  # seed 的 4 条里 question 含"退"的两条
    assert all(set(r) == {"question", "answer", "category"} for r in rows)
    assert like_faq_rows("不存在的词") == []


def test_create_ticket_inserts_and_marks_handled():
    with SessionLocal() as session:
        conv = Conversation(session_id="s1", user="alice", status="open")
        session.add(conv)
        session.commit()
        conv_id = conv.id

    create_ticket = make_create_ticket_tool(conv_id)
    before = session_ticket_count()
    raw = create_ticket.invoke(
        {"description": "衣服有质量问题", "ticket_type": "after_sales"}
    )
    data = json.loads(raw)
    assert data["ticket_no"]

    assert session_ticket_count() == before + 1
    with SessionLocal() as session:
        ticket = session.query(Ticket).filter_by(ticket_no=data["ticket_no"]).one()
        assert ticket.status == "open"
        conv = session.get(Conversation, conv_id)
        assert conv.status == "handled"


def session_ticket_count() -> int:
    with SessionLocal() as session:
        return session.query(Ticket).count()


def test_args_schema_hides_conversation_id():
    create_ticket = make_create_ticket_tool(1)
    props = create_ticket.args_schema.model_json_schema().get("properties", {})
    assert "conversation_id" not in props
    assert set(props) == {"description", "ticket_type"}
