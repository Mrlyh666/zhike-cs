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
    """造一个指定状态的工单(先建会话行满足 FK),返回 ticket_no。"""
    from app.db.models import Conversation, Ticket
    from app.db.session import SessionLocal
    with SessionLocal() as session:
        conv = Conversation(session_id=f"ch09-{status}-{id(status)}", user="测试用户")
        session.add(conv)
        session.flush()
        t = Ticket(conversation_id=conv.id, description="测试工单",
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


# ── T2: POST /api/csat/survey ────────────────────────────────

def _survey(conv_id: int = 1, ticket_id: int | None = None,
            score: int = 3, comment: str | None = None):
    from fastapi.testclient import TestClient
    from app.main import app
    client = TestClient(app)
    return client.post("/api/csat/survey", json={
        "conversation_id": conv_id, "ticket_id": ticket_id,
        "score": score, "comment": comment,
    })


def _survey_count() -> int:
    from sqlalchemy import func
    from app.db.models import CsatSurvey
    from app.db.session import SessionLocal
    with SessionLocal() as session:
        return session.query(func.count(CsatSurvey.id)).scalar()


def test_survey_creates_row_and_reverts_ticket():
    no = _make_ticket("csat_pending")
    resp = _survey(ticket_id=no, score=3, comment="客服回复太快")
    assert resp.status_code == 201
    assert resp.json()["survey_id"] > 0
    assert _status_of(no) == "processing"  # 评价后回处理中
    assert _survey_count() == 1


def test_survey_score_out_of_range_400():
    """Review Focus 1: score 越界三例 → pydantic 校验 422。"""
    assert _survey(score=0).status_code == 422
    assert _survey(score=6).status_code == 422
    assert _survey(score="abc").status_code == 422
    assert _survey_count() == 0


def test_survey_unknown_ticket_404_no_orphan():
    """Review Focus 2: ticket 不存在 → 404,不落孤儿调查行。"""
    assert _survey(ticket_id=99999).status_code == 404
    assert _survey_count() == 0


def test_survey_double_submit_appends_and_idempotent_ticket():
    """Review Focus 3: 重复评价 → 历史保留两行,工单状态幂等。"""
    no = _make_ticket("csat_pending")
    assert _survey(ticket_id=no, score=2).status_code == 201
    assert _survey(ticket_id=no, score=4).status_code == 201
    assert _survey_count() == 2
    assert _status_of(no) == "processing"  # 首次已回退,二次不再变


def test_survey_no_ticket_ok():
    """闲聊会话无工单也可反馈,ticket_id 可空。"""
    resp = _survey(conv_id=42, ticket_id=None, score=5)
    assert resp.status_code == 201


def test_survey_conversation_id_from_ticket():
    """T4 裁定:前端只有 sessionId,conversation_id 缺省时从工单行反查。"""
    no = _make_ticket("processing")  # 工单挂 conversation_id=1
    resp = _survey(conv_id=None, ticket_id=no, score=4)
    assert resp.status_code == 201
    from app.db.models import CsatSurvey
    from app.db.session import SessionLocal
    with SessionLocal() as session:
        assert session.query(CsatSurvey).one().conversation_id == 1


def test_survey_no_conversation_no_ticket_422():
    """两者皆缺 → 422(无归属)。"""
    assert _survey(conv_id=None, ticket_id=None, score=3).status_code == 422


# ── T3: user_feedback 入口(问卷 score<=3 落池) ────────────────

def test_survey_low_score_enters_pool():
    """验收 4 前半: score<=3 的问卷把该轮用户问题落池(source=user_feedback)。"""
    from sqlalchemy import select
    from app.db.models import LowConfidenceQuestion
    from app.db.session import SessionLocal
    no = _make_ticket("csat_pending")
    assert _survey(conv_id=None, ticket_id=no, score=2,
                   comment="没解决我的问题").status_code == 201
    with SessionLocal() as session:
        row = session.scalars(
            select(LowConfidenceQuestion).order_by(LowConfidenceQuestion.id)
        ).all()
    assert row and row[-1].source == "user_feedback"


def test_survey_high_score_no_pool():
    """score>=4 满意 → 不落池。"""
    before = len(_lcq_rows()) if False else 0
    no = _make_ticket("processing")
    assert _survey(conv_id=None, ticket_id=no, score=5).status_code == 201
    from sqlalchemy import func
    from app.db.models import LowConfidenceQuestion
    from app.db.session import SessionLocal
    with SessionLocal() as session:
        count = session.query(func.count(LowConfidenceQuestion.id)).scalar()
    assert count == before
