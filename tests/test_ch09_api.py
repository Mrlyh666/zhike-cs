# Ch09 T1: POST /api/tickets/{no}/feedback 状态机

import pytest


@pytest.fixture(autouse=True)
def _tables():
    from app.db.models import Base
    from app.db.session import get_engine
    Base.metadata.create_all(bind=get_engine())
    yield
    Base.metadata.drop_all(bind=get_engine())


def _make_ticket(status: str = "processing") -> int:
    """造一个指定状态的工单,返回 ticket_no。"""
    from app.db.models import Ticket
    from app.db.session import SessionLocal
    with SessionLocal() as session:
        t = Ticket(conversation_id=1, description="测试工单",
                   ticket_type="after_sales", status=status)
        session.add(t)
        session.commit()
        return t.ticket_no


def _feedback(ticket_no: int, action: str):
    from fastapi.testclient import TestClient
    from app.main import app
    client = TestClient(app)
    return client.post(f"/api/tickets/{ticket_no}/feedback",
                       json={"action": action})


def _status_of(ticket_no: int) -> str:
    from app.db.models import Ticket
    from app.db.session import SessionLocal
    with SessionLocal() as session:
        return session.get(Ticket, ticket_no).status


def test_feedback_unresolved_moves_to_csat_pending():
    no = _make_ticket("processing")
    resp = _feedback(no, "unresolved")
    assert resp.status_code == 200
    assert resp.json()["status"] == "csat_pending"
    assert _status_of(no) == "csat_pending"


def test_feedback_resolved_direct():
    no = _make_ticket("open")
    resp = _feedback(no, "resolved")
    assert resp.status_code == 200
    assert _status_of(no) == "resolved"


def test_feedback_thumb_up_from_pending():
    """Review Focus 4: csat_pending 态点 👍 → 回退 resolved。"""
    no = _make_ticket("csat_pending")
    resp = _feedback(no, "resolved")
    assert resp.status_code == 200
    assert _status_of(no) == "resolved"


def test_feedback_unknown_ticket_404():
    """Review Focus 5: 不存在的 ticket_no → 404。"""
    assert _feedback(99999, "unresolved").status_code == 404


def test_feedback_invalid_action_400():
    """pydantic/FastAPI 请求校验失败走标准 422(裁定见 plan 修订)。"""
    no = _make_ticket("open")
    assert _feedback(no, "meh").status_code == 422
