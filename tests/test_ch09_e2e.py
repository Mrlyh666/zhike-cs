# Ch09 T3: 验收 e2e(状态机全链路,走 TestClient 不直连函数)

import pytest


@pytest.fixture(autouse=True)
def _tables():
    from app.db.models import Base
    from app.db.session import get_engine
    Base.metadata.create_all(bind=get_engine())
    yield
    Base.metadata.drop_all(bind=get_engine())


def _make_ticket(status: str = "open") -> int:
    from app.db.models import Conversation, Ticket
    from app.db.session import SessionLocal
    with SessionLocal() as session:
        conv = Conversation(session_id=f"ch09e2e-{status}-{id(status)}", user="e2e用户")
        session.add(conv)
        session.flush()
        t = Ticket(conversation_id=conv.id, description="e2e 工单",
                   ticket_type="after_sales", status=status)
        session.add(t)
        session.commit()
        return t.ticket_no


def _post(url: str, json: dict):
    from fastapi.testclient import TestClient
    from app.main import app
    return TestClient(app).post(url, json=json)


def test_acceptance1_thumb_up_resolves():
    """验收 1: 👍 → 工单直接 resolved,无调查行。"""
    no = _make_ticket("open")
    assert _post(f"/api/tickets/{no}/feedback", {"action": "resolved"}).status_code == 200
    from sqlalchemy import func
    from app.db.models import Ticket, CsatSurvey
    from app.db.session import SessionLocal
    with SessionLocal() as session:
        assert session.get(Ticket, no).status == "resolved"
        assert session.query(func.count(CsatSurvey.id)).scalar() == 0


def test_acceptance2_thumb_down_pends():
    """验收 2: 👎 → 工单 csat_pending。"""
    no = _make_ticket("processing")
    resp = _post(f"/api/tickets/{no}/feedback", {"action": "unresolved"})
    assert resp.status_code == 200
    from app.db.models import Ticket
    from app.db.session import SessionLocal
    with SessionLocal() as session:
        assert session.get(Ticket, no).status == "csat_pending"


def test_acceptance3_survey_closes_loop():
    """验收 3: 👎 → 提交 3 星+文字 → 调查行落库(含 comment),工单回 processing。"""
    no = _make_ticket("processing")
    assert _post(f"/api/tickets/{no}/feedback", {"action": "unresolved"}).status_code == 200
    resp = _post("/api/csat/survey", {"conversation_id": 7, "ticket_id": no,
                                      "score": 3, "comment": "回复不够详细"})
    assert resp.status_code == 201
    from app.db.models import CsatSurvey, Ticket
    from app.db.session import SessionLocal
    with SessionLocal() as session:
        row = session.query(CsatSurvey).one()
        assert row.score == 3 and row.comment == "回复不够详细"
        assert session.get(Ticket, no).status == "processing"


def test_acceptance5_closed_survey_not_blocking():
    """验收 5: 👎 置 csat_pending 后不提交问卷 → 工单保持,后续 👍 仍可走 resolved。"""
    no = _make_ticket("open")
    assert _post(f"/api/tickets/{no}/feedback", {"action": "unresolved"}).status_code == 200
    from app.db.models import Ticket
    from app.db.session import SessionLocal
    with SessionLocal() as session:
        assert session.get(Ticket, no).status == "csat_pending"
    assert _post(f"/api/tickets/{no}/feedback", {"action": "resolved"}).status_code == 200
    with SessionLocal() as session:
        assert session.get(Ticket, no).status == "resolved"
