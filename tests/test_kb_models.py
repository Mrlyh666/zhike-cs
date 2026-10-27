"""知识库模型测试:sqlite 下 create_all + CRUD 两张新表(含自关联 FK 与默认值)。"""
from sqlalchemy import event  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from app.db.models import Base  # noqa: E402
from app.db.session import SessionLocal, get_engine  # noqa: E402
from app.knowledge.models import KnowledgeChunk, QaExtractionStaging  # noqa: E402


@event.listens_for(get_engine(), "connect")
def _fk_pragma_on(dbapi_conn, _record):
    """SQLite 默认不启用 FK 约束,测试需手动开启以验证 ON DELETE SET NULL。"""
    cursor = dbapi_conn.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


def setup_function():
    Base.metadata.drop_all(get_engine())
    Base.metadata.create_all(get_engine())


def test_create_and_read_knowledge_chunk():
    """插入 KnowledgeChunk,验证默认值与字段回读。"""
    with SessionLocal() as session:  # type: Session
        chunk = KnowledgeChunk(
            category="退货政策",
            questions="退货需要多少天?",
            answer="7 天无理由退货,运费由买家承担。",
            section_path="退货政策 > 退货条件",
            content_type="policy",
        )
        session.add(chunk)
        session.commit()

        got = session.query(KnowledgeChunk).one()
        assert got.id is not None and got.id > 0
        assert got.category == "退货政策"
        assert got.questions == "退货需要多少天?"
        assert got.answer == "7 天无理由退货,运费由买家承担。"
        assert got.section_path == "退货政策 > 退货条件"
        assert got.content_type == "policy"
        assert got.is_key_clause is False  # TINYINT(1) DEFAULT 0
        assert got.prev_chunk_id is None
        assert got.next_chunk_id is None
        assert got.vector_id is None
        assert got.vectorize_status == "pending"  # ENUM 默认值
        assert got.created_at is not None
        assert got.updated_at is not None


def test_knowledge_chunk_nullable_fields():
    """section_path / content_type / vector_id 可为 NULL。"""
    with SessionLocal() as session:
        chunk = KnowledgeChunk(
            category="FAQ",
            questions="运费多少?",
            answer="满 99 免运费。",
        )
        session.add(chunk)
        session.commit()
        got = session.query(KnowledgeChunk).one()
        assert got.section_path is None
        assert got.content_type is None
        assert got.vector_id is None


def test_knowledge_chunk_prev_next_self_fk():
    """prev_chunk_id / next_chunk_id 自关联,ON DELETE SET NULL 验证。"""
    with SessionLocal() as session:
        c1 = KnowledgeChunk(category="A", questions="q1", answer="a1")
        c2 = KnowledgeChunk(category="A", questions="q2", answer="a2")
        session.add_all([c1, c2])
        session.commit()

        c2.prev_chunk_id = c1.id
        c1.next_chunk_id = c2.id
        session.commit()

        got_c1 = session.query(KnowledgeChunk).filter_by(id=c1.id).one()
        got_c2 = session.query(KnowledgeChunk).filter_by(id=c2.id).one()
        assert got_c1.next_chunk_id == c2.id
        assert got_c2.prev_chunk_id == c1.id


def test_knowledge_chunk_on_delete_set_null():
    """删除前块后,后块的 prev_chunk_id 应变 NULL(ON DELETE SET NULL)。"""
    with SessionLocal() as session:
        c1 = KnowledgeChunk(category="A", questions="q1", answer="a1")
        c2 = KnowledgeChunk(category="A", questions="q2", answer="a2")
        session.add_all([c1, c2])
        session.commit()

        c2.prev_chunk_id = c1.id
        session.commit()

        session.delete(c1)
        session.commit()

        got_c2 = session.query(KnowledgeChunk).filter_by(id=c2.id).one()
        assert got_c2.prev_chunk_id is None


def test_knowledge_chunk_vectorize_status_values():
    """vectorize_status 可设为 done。"""
    with SessionLocal() as session:
        chunk = KnowledgeChunk(
            category="A",
            questions="q",
            answer="a",
            vectorize_status="done",
            vector_id="vec-001",
        )
        session.add(chunk)
        session.commit()
        got = session.query(KnowledgeChunk).one()
        assert got.vectorize_status == "done"
        assert got.vector_id == "vec-001"


def test_create_and_read_staging():
    """插入 QaExtractionStaging,验证默认值与字段回读。"""
    with SessionLocal() as session:
        row = QaExtractionStaging(
            batch_no="batch-2025-001",
            source_ref="session-abc123",
            question="怎么退货?",
            answer="7 天无理由退货。",
        )
        session.add(row)
        session.commit()

        got = session.query(QaExtractionStaging).one()
        assert got.id is not None and got.id > 0
        assert got.batch_no == "batch-2025-001"
        assert got.source_ref == "session-abc123"
        assert got.question == "怎么退货?"
        assert got.answer == "7 天无理由退货。"
        assert got.status == "extracted"  # ENUM 默认值
        assert got.created_at is not None


def test_staging_nullable_source_ref():
    """source_ref 可为 NULL。"""
    with SessionLocal() as session:
        row = QaExtractionStaging(
            batch_no="batch-002",
            question="q",
            answer="a",
        )
        session.add(row)
        session.commit()
        got = session.query(QaExtractionStaging).one()
        assert got.source_ref is None


def test_staging_status_values():
    """status 可设为 kept / discarded。"""
    with SessionLocal() as session:
        r1 = QaExtractionStaging(batch_no="b1", question="q1", answer="a1", status="kept")
        r2 = QaExtractionStaging(batch_no="b1", question="q2", answer="a2", status="discarded")
        session.add_all([r1, r2])
        session.commit()

        kept = session.query(QaExtractionStaging).filter_by(status="kept").one()
        discarded = session.query(QaExtractionStaging).filter_by(status="discarded").one()
        assert kept.question == "q1"
        assert discarded.question == "q2"
