"""Ch05 T7:/tickets 端点契约(写 tickets 表)。"""
import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client():
    from app.main import app
    return TestClient(app)


def test_tickets_creates_row_and_marks_handled(client):
    r = client.post("/tickets", json={
        "session_id": "tk-1", "description": "衣服破了", "ticket_type": "after_sales"})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "open" and isinstance(body["ticket_no"], int)

    from app.db.models import Conversation, Ticket, Base
    from app.db.session import SessionLocal, get_engine
    Base.metadata.create_all(get_engine())
    with SessionLocal() as s:
        ticket = s.query(Ticket).filter_by(ticket_no=body["ticket_no"]).one()
        assert ticket.status == "open" and ticket.ticket_type == "after_sales"
        assert ticket.description == "衣服破了"
        conv = s.query(Conversation).filter_by(session_id="tk-1").one()
        assert conv.status == "handled"


def test_tickets_unknown_session_creates_conversation(client):
    r = client.post("/tickets", json={
        "session_id": "tk-new", "description": "x", "ticket_type": "other"})
    assert r.status_code == 200
