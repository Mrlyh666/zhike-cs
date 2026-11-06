# Ch09 T0: CsatSurvey 模型 + tickets 枚举扩展


def test_csat_survey_model():
    from app.db.models import CsatSurvey
    assert CsatSurvey.__tablename__ == "csat_surveys"
    cols = {c.name for c in CsatSurvey.__table__.columns}
    assert {"id", "conversation_id", "ticket_id", "score", "comment", "created_at"} <= cols
    # ticket_id FK 指向 tickets.ticket_no
    fk = [fk for fk in CsatSurvey.__table__.foreign_keys if fk.parent.name == "ticket_id"]
    assert fk and fk[0].column.name == "ticket_no"


def test_ticket_status_enum_extended():
    from app.db.models import Ticket
    enums = Ticket.__table__.c.status.type.enums
    assert "csat_pending" in enums
