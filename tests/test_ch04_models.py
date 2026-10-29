"""Ch04 两张新表模型测试:低置信度问题池 + 编造个案台账(sqlite,照 test_db.py 风格)。"""
from sqlalchemy.orm import Session  # noqa: E402

from app.db.models import (  # noqa: E402
    Base,
    Conversation,
    FaithCase,
    LowConfidenceQuestion,
)
from app.db.session import SessionLocal, get_engine  # noqa: E402


def setup_function():
    Base.metadata.drop_all(get_engine())
    Base.metadata.create_all(get_engine())


def test_low_confidence_question_roundtrip():
    with SessionLocal() as session:  # type: Session
        conv = Conversation(session_id="s1", user="alice")
        session.add(conv)
        session.flush()
        row = LowConfidenceQuestion(
            conversation_id=conv.id,
            raw_question="你们公司注册地址在哪啊?急!",
            source="self_check",
            reason="召回证据为空,无法回答",
        )
        session.add(row)
        session.commit()

        got = session.query(LowConfidenceQuestion).one()
        assert got.id is not None
        assert got.conversation_id == conv.id
        assert got.raw_question.startswith("你们公司")
        assert got.source == "self_check"
        assert got.reason == "召回证据为空,无法回答"
        assert got.created_at is not None

    # conversation_id 可空、reason 可空、枚举三值均可用(排除上一块数据)
    with SessionLocal() as session:
        session.add(LowConfidenceQuestion(raw_question="q1", source="retrieval_low_conf"))
        session.add(LowConfidenceQuestion(raw_question="q2", source="user_feedback", reason=None))
        session.commit()
        rows = (
            session.query(LowConfidenceQuestion)
            .filter(LowConfidenceQuestion.id > got.id)
            .order_by(LowConfidenceQuestion.id)
            .all()
        )
        assert [r.source for r in rows] == ["retrieval_low_conf", "user_feedback"]
        assert rows[0].conversation_id is None and rows[0].reason is None


def test_faith_case_defaults():
    with SessionLocal() as session:
        session.add(
            FaithCase(
                eval_id="A43",
                bucket="A_policy",
                query="退款多久到账?",
                answer="我们承诺24小时内到账。",
                reason="「24小时内到账」在证据中没有依据",
            )
        )
        session.commit()
        got = session.query(FaithCase).one()
        assert got.strategy == "hybrid_rerank"
        assert got.status == "未解决"
        assert got.seen_count == 1
        assert got.citations is None
        assert got.judge_model is None
        assert got.resolution is None
        assert got.resolved_at is None
        assert got.first_seen_at is not None and got.last_seen_at is not None
