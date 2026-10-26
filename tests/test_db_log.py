"""落痕写入器 + 灌数脚本测试。"""
import os

os.environ["DB_URL"] = "sqlite://"

from app.db.log import (  # noqa: E402
    append_message,
    ensure_conversation,
    mark_handled,
)
from app.db.models import (  # noqa: E402
    Base,
    Conversation,
    Faq,
    Message,
)
from app.db.seed import seed  # noqa: E402
from app.db.session import SessionLocal, get_engine  # noqa: E402


def setup_function():
    Base.metadata.drop_all(get_engine())
    Base.metadata.create_all(get_engine())


def test_seed_idempotent_and_data():
    seed()
    with SessionLocal() as session:
        first = session.query(Faq).count()
        assert first > 0
    seed()
    with SessionLocal() as session:
        assert session.query(Faq).count() == first
        questions = [f.question for f in session.query(Faq).all()]
        joined = "".join(questions)
        assert "退货" in joined
        assert "邮费" not in joined


def test_ensure_conversation_reuses():
    cid1 = ensure_conversation("sess-1", "alice")
    cid2 = ensure_conversation("sess-1", "alice")
    assert cid1 == cid2
    with SessionLocal() as session:
        assert session.query(Conversation).count() == 1


def test_append_message_tool_role():
    cid = ensure_conversation("sess-2", "bob")
    append_message(cid, "user", "你好")
    append_message(
        cid,
        "tool",
        "查询结果",
        tool_calls=[{"id": "c1"}],
        tool_call_id="c1",
    )
    with SessionLocal() as session:
        msgs = session.query(Message).order_by(Message.id).all()
        assert [m.role for m in msgs] == ["user", "tool"]
        tool_msg = msgs[-1]
        assert tool_msg.tool_call_id == "c1"
        assert tool_msg.tool_calls == [{"id": "c1"}]
        assert tool_msg.conversation_id == cid


def test_mark_handled():
    cid = ensure_conversation("sess-3", "carol")
    mark_handled(cid)
    with SessionLocal() as session:
        assert session.query(Conversation).one().status == "handled"


def test_append_message_swallows_db_error():
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    bad = sessionmaker(bind=create_engine("sqlite:////nonexistent/dir/x.db"))
    cid = 1  # 表都不存在,必失败
    append_message(cid, "user", "test", session_factory=bad)
