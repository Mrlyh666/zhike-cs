"""faith_cases 台账写入测试(sqlite):uk_eval_id 幂等 upsert + 复发退回(T1 模型,DDL 权威语义)。"""
from sqlalchemy import event  # noqa: E402

from app.db.models import Base, FaithCase  # noqa: E402
from app.db.session import SessionLocal, get_engine  # noqa: E402
from app.knowledge.faith import upsert_faith_case  # noqa: E402


@event.listens_for(get_engine(), "connect")
def _fk_pragma_on(dbapi_conn, _record):
    cursor = dbapi_conn.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


def setup_function():
    Base.metadata.drop_all(get_engine())
    Base.metadata.create_all(get_engine())


def _case(answer="嫌疑答案", reason="「24小时内到账」无依据", citations=None):
    return {
        "eval_id": "A43",
        "bucket": "A_policy",
        "query": "退款多久到账?",
        "answer": answer,
        "reason": reason,
        "citations": citations or [{"n": 1, "chunk_id": 1, "section_path": "s", "question": "q", "answer": "a"}],
        "judge_model": "test-judge",
    }


def test_upsert_faith_case_creates_then_updates_seen_count():
    upsert_faith_case(_case())
    upsert_faith_case(_case(answer="第二轮答案", reason="第二轮理由"))
    with SessionLocal() as s:
        rows = s.query(FaithCase).all()
        assert len(rows) == 1  # uk_eval_id 幂等,一题一行
        r = rows[0]
        assert r.seen_count == 2
        assert r.answer == "第二轮答案" and r.reason == "第二轮理由"  # 快照刷新
        assert r.last_seen_at >= r.first_seen_at


def test_faith_case_relapse_resets_status_and_clears_resolution():
    upsert_faith_case(_case())
    with SessionLocal() as s:
        r = s.query(FaithCase).one()
        r.status = "已解决"
        r.resolution = "补了退款时效文档"
        r.resolved_at = r.last_seen_at
        s.commit()
    upsert_faith_case(_case(reason="复发:又编了到账时间"))
    with SessionLocal() as s:
        r = s.query(FaithCase).one()
        assert r.status == "未解决"  # 复发退回
        assert r.resolution == ""   # 处置清空(resolution 非空语义:空着=没交代)
        assert r.resolved_at is not None  # 复发后保留,用来标「复发」
        assert r.seen_count == 2


def test_faith_case_no_relapse_when_unresolved():
    upsert_faith_case(_case())
    with SessionLocal() as s:
        r = s.query(FaithCase).one()
        r.status = "无需解决"
        r.resolution = "口径如此"
        r.resolved_at = r.last_seen_at
        s.commit()
    upsert_faith_case(_case())
    with SessionLocal() as s:
        r = s.query(FaithCase).one()
        assert r.status == "未解决" and r.resolution == ""  # 无需解决 同样复发退回
