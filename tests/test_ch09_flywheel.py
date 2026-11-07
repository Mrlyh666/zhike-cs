# Ch09 T4: 飞轮流水线(标准化/查重/归并 + ch03 单条落库)

import json

import pytest

from app.db.models import ReviewQueue


@pytest.fixture(autouse=True)
def _tables():
    from app.db.models import Base
    from app.db.session import get_engine
    Base.metadata.create_all(bind=get_engine())
    yield
    Base.metadata.drop_all(bind=get_engine())


class _FlywheelStub:
    """桩 LLM: 按 SystemMessage 内容区分返回(normalize / dedup),样例驱动。"""

    def __init__(self):
        samples = json.loads(open("evals/ch09_flywheel_samples.json", encoding="utf-8").read())
        self._norm = samples["normalize"]
        self._dedup = samples["dedup"]

    def bind_tools(self, tools):
        return self

    def _reply(self, messages) -> str:
        sys_text = " ".join(str(getattr(m, "content", "")) for m in messages
                            if type(m).__name__ == "SystemMessage")
        if "知识库编辑" in sys_text:  # NORMALIZE_PROMPT 特征词
            s = self._norm[0]
            return json.dumps({"question": s["question"], "suggested_answer": s["suggested_answer"]},
                              ensure_ascii=False)
        if "查重" in sys_text or "同义" in sys_text:  # DEDUP_PROMPT 特征词
            return json.dumps({"matched_id": None}, ensure_ascii=False)
        return "{}"

    async def ainvoke(self, messages):
        from langchain_core.messages import AIMessage
        return AIMessage(content=self._reply(messages))


def _seed_lcq(raw="我家猫最近老吐毛球咋整啊", source="retrieval_low_conf",
              snapshot=None) -> int:
    from app.db.models import LowConfidenceQuestion
    from app.db.session import SessionLocal
    with SessionLocal() as session:
        row = LowConfidenceQuestion(raw_question=raw, source=source,
                                    reason="证据不足", retrieved_chunks=snapshot)
        session.add(row)
        session.commit()
        return row.id


def _latest_queue_id():
    from app.db.session import SessionLocal
    with SessionLocal() as s:
        row = s.query(ReviewQueue).order_by(ReviewQueue.id.desc()).first()
        return row.id if row else None


class _MergeStub(_FlywheelStub):
    """查重恒命中最新缺口行的桩(模拟同义句合并)。"""

    def _reply(self, messages) -> str:
        sys_text = " ".join(str(getattr(m, "content", "")) for m in messages
                            if type(m).__name__ == "SystemMessage")
        if "知识库编辑" in sys_text:
            return super()._reply(messages)
        if "查重" in sys_text or "同义" in sys_text:
            qid = _latest_queue_id()
            return json.dumps({"matched_id": qid}, ensure_ascii=False)
        return "{}"


def test_normalize_question_shapes():
    """标准化: 口语原话 → FAQ 式问题 + 示例答案(样例驱动)。"""
    from app.flywheel.pipeline import normalize_question
    out = normalize_question("我家猫最近老吐毛球咋整啊", llm=_FlywheelStub())
    assert "吐毛球" in out["question"]
    assert out["suggested_answer"]


def test_ingest_creates_queue_row():
    """未命中 → 新建缺口行(occurrence_count=1)+ 原话行记 matched_review_id。"""
    from app.db.models import LowConfidenceQuestion, ReviewQueue
    from app.db.session import SessionLocal
    lcid = _seed_lcq()
    from app.flywheel.pipeline import ingest_low_confidence
    out = ingest_low_confidence(lcid, llm=_FlywheelStub())
    assert out["action"] == "created"
    with SessionLocal() as session:
        q = session.query(ReviewQueue).one()
        assert q.occurrence_count == 1 and q.review_status == "待审"
        lcq = session.get(LowConfidenceQuestion, lcid)
        assert lcq.matched_review_id == q.id


def test_ingest_dedup_merges():
    """Review Focus 2: 同义句两次落池 → 1 行缺口,occurrence_count=2,不新建。"""
    from sqlalchemy import func
    from app.db.models import ReviewQueue
    from app.db.session import SessionLocal
    id1 = _seed_lcq("我家猫最近老吐毛球咋整啊")
    id2 = _seed_lcq("猫最近老吐毛球怎么办")
    from app.flywheel.pipeline import ingest_low_confidence

    class _SameStub(_FlywheelStub):
        def _reply(self, messages):
            sys_text = " ".join(str(getattr(m, "content", "")) for m in messages
                                if type(m).__name__ == "SystemMessage")
            if "查重" in sys_text or "同义" in sys_text:
                qid = session_qid()
                return json.dumps({"matched_id": qid}, ensure_ascii=False)
            return super()._reply(messages)

    def session_qid():
        from app.db.session import SessionLocal as SL
        with SL() as s:
            row = s.query(ReviewQueue).order_by(ReviewQueue.id.desc()).first()
            return row.id if row else None

    stub = _SameStub()
    ingest_low_confidence(id1, llm=stub)
    ingest_low_confidence(id2, llm=stub)
    with SessionLocal() as session:
        assert session.query(func.count(ReviewQueue.id)).scalar() == 1
        q = session.query(ReviewQueue).one()
        assert q.occurrence_count == 2
        from app.db.models import LowConfidenceQuestion
        mids = [r.matched_review_id for r in session.query(LowConfidenceQuestion).all()]
        assert mids == [q.id, q.id]


def test_process_pending_batch():
    """批量处理积压行(matched_review_id IS NULL)。"""
    _seed_lcq("问题A")
    _seed_lcq("问题B")
    from app.flywheel.pipeline import process_pending
    outs = process_pending(llm=_FlywheelStub())
    assert len(outs) == 2


def test_approve_review_writes_knowledge():
    """通过 → 核准答案走单条落库(milvus/embed 桩)+ 状态=通过。"""
    from app.db.models import ReviewQueue
    from app.db.session import SessionLocal
    lcid = _seed_lcq()
    from app.flywheel.pipeline import ingest_low_confidence
    ingest_low_confidence(lcid, llm=_FlywheelStub())
    with SessionLocal() as session:
        qid = session.query(ReviewQueue).one().id

    class _FakeMilvus:
        def ensure_collection(self, dim): pass
        def upsert(self, ids, vectors, rows): pass

    class _FakeEmbed:
        dim = 4
        def __call__(self, text): return [0.1] * 4
        def embed_query(self, text): return [0.1] * 4

    from app.flywheel.pipeline import approve_review
    out = approve_review(qid, "核准答案:定期喂化毛膏。",
                         milvus=_FakeMilvus(), embed=_FakeEmbed())
    assert out["vectorized"] >= 0
    with SessionLocal() as session:
        q = session.get(ReviewQueue, qid)
        assert q.review_status == "通过" and q.approved_answer


def test_reject_review():
    from app.db.models import ReviewQueue
    from app.db.session import SessionLocal
    lcid = _seed_lcq()
    from app.flywheel.pipeline import ingest_low_confidence, reject_review
    ingest_low_confidence(lcid, llm=_FlywheelStub())
    with SessionLocal() as session:
        qid = session.query(ReviewQueue).one().id
    reject_review(qid)
    with SessionLocal() as session:
        assert session.get(ReviewQueue, qid).review_status == "驳回"


# ── T7: /review 后台页 API ───────────────────────────────────

def _client():
    from fastapi.testclient import TestClient
    from app.main import app
    return TestClient(app)


def test_review_queue_list_and_detail():
    """列表 + 详情(归并原话含召回快照);同义句经合并桩收敛为 1 个缺口。"""
    snap = [{"chunk_id": "kb-1", "score": 0.42, "content": "猫粮说明片段"}]
    id1 = _seed_lcq("我家猫最近老吐毛球咋整啊", snapshot=snap)
    id2 = _seed_lcq("猫最近老吐毛球怎么办")
    from app.flywheel.pipeline import ingest_low_confidence
    ingest_low_confidence(id1, llm=_MergeStub())
    ingest_low_confidence(id2, llm=_MergeStub())

    items = _client().get("/api/review/queue").json()
    assert len(items) == 1
    assert items[0]["occurrence_count"] == 2
    qid = items[0]["id"]

    detail = _client().get(f"/api/review/queue/{qid}").json()
    assert len(detail["sources"]) == 2
    assert any(s["raw_question"].startswith("我家猫") for s in detail["sources"])
    assert any((s.get("retrieved_chunks") or [{}])[0].get("chunk_id") == "kb-1"
               for s in detail["sources"])


def test_review_approve_reject_flow():
    lcid = _seed_lcq()
    from app.flywheel.pipeline import ingest_low_confidence
    ingest_low_confidence(lcid, llm=_FlywheelStub())
    qid = _client().get("/api/review/queue").json()[0]["id"]

    class _FakeMilvus:
        def ensure_collection(self, dim): pass
        def upsert(self, ids, vectors, rows): pass

    class _FakeEmbed:
        def __call__(self, text): return [0.1] * 4
        def embed_query(self, text): return [0.1] * 4

    # 通过 → 状态=通过(单条落库 patch pipeline 模块级绑定,不触真实 Milvus)
    import app.flywheel.pipeline as pipe
    pipe.add_single_knowledge = lambda q, a, milvus, embed: {"inserted": 1}
    resp = _client().post(f"/api/review/queue/{qid}/approve",
                          json={"approved_answer": "核准答案文本"})
    assert resp.status_code == 200
    from app.db.session import SessionLocal
    with SessionLocal() as session:
        assert session.get(ReviewQueue, qid).review_status == "通过"

    # 驳回
    lcid2 = _seed_lcq("另一个问题")
    from app.flywheel.pipeline import ingest_low_confidence as ingest
    ingest(lcid2, llm=_FlywheelStub())
    qid2 = _client().get("/api/review/queue").json()[0]["id"]
    resp = _client().post(f"/api/review/queue/{qid2}/reject")
    assert resp.status_code == 200
    with SessionLocal() as session:
        assert session.get(ReviewQueue, qid2).review_status == "驳回"


def test_review_detail_404():
    assert _client().get("/api/review/queue/99999").status_code == 404
