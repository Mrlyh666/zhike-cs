# Ch10 T5: 主题分类旁路 API(全桩,sqlite,不触真实外部服务)

import pytest

from app.db.models import Base
from app.db.session import get_engine


@pytest.fixture(autouse=True)
def _tables():
    Base.metadata.create_all(bind=get_engine())
    yield
    Base.metadata.drop_all(bind=get_engine())
    # 每个用例后清掉分类器单例,避免跨用例污染
    from app.topics import service
    service.reset_classifier()


class _StubClassifier:
    """桩分类器:text → 标签映射;未命中的兜底 ["其他"]。"""

    def __init__(self, mapping: dict[str, list[str]]):
        self.mapping = mapping
        self.calls: list[list[str]] = []

    def predict(self, texts: list[str]) -> list[list[str]]:
        self.calls.append(list(texts))
        return [self.mapping.get(t, ["其他"]) for t in texts]


def _make_lcq(question: str, source: str = "retrieval_low_conf") -> int:
    from app.db.models import LowConfidenceQuestion
    from app.db.session import SessionLocal
    with SessionLocal() as session:
        lcq = LowConfidenceQuestion(raw_question=question, source=source)
        session.add(lcq)
        session.commit()
        return lcq.id


def _client():
    from fastapi.testclient import TestClient
    from app.main import app
    return TestClient(app)


def _patch_classifier(monkeypatch, stub: _StubClassifier):
    import app.api.topics_api as topics_api
    monkeypatch.setattr(topics_api, "get_classifier", lambda *a, **k: stub)


# ── 表结构 ────────────────────────────────────────────────────

def test_table_created_and_unique_constraint():
    """question_id 唯一约束生效:同一问题二次写 → 冲突。"""
    from sqlalchemy.exc import IntegrityError
    from app.db.models import TopicClassification
    from app.db.session import SessionLocal
    qid = _make_lcq("怎么退货")
    with SessionLocal() as session:
        session.add(TopicClassification(question_id=qid, labels=["退换货"]))
        session.commit()
        session.add(TopicClassification(question_id=qid, labels=["物流"]))
        with pytest.raises(IntegrityError):
            session.commit()


# ── classify-batch ────────────────────────────────────────────

def test_classify_batch_writes_rows(monkeypatch):
    """桩分类器:2 条未归类 → 写 2 行,labels 与桩预测一致。"""
    from app.db.models import TopicClassification
    from app.db.session import SessionLocal
    _make_lcq("买大了想退")
    _make_lcq("快递到哪了")
    stub = _StubClassifier({"买大了想退": ["尺码", "退换货"], "快递到哪了": ["物流"]})
    _patch_classifier(monkeypatch, stub)

    resp = _client().post("/api/topics/classify-batch")
    assert resp.status_code == 200
    assert resp.json() == {"classified": 2}
    with SessionLocal() as session:
        rows = session.query(TopicClassification).all()
    got = sorted(tuple(sorted(r.labels)) for r in rows)
    assert got == sorted([("尺码", "退换货"), ("物流",)])


def test_classify_batch_idempotent(monkeypatch):
    """重复触发 → 已全归类,classified=0,不重复写。"""
    _make_lcq("买大了想退")
    stub = _StubClassifier({"买大了想退": ["尺码", "退换货"]})
    _patch_classifier(monkeypatch, stub)
    client = _client()
    assert client.post("/api/topics/classify-batch").json() == {"classified": 1}
    assert client.post("/api/topics/classify-batch").json() == {"classified": 0}
    from sqlalchemy import func
    from app.db.models import TopicClassification
    from app.db.session import SessionLocal
    with SessionLocal() as session:
        assert session.query(func.count(TopicClassification.id)).scalar() == 1


def test_classify_batch_empty_pool(monkeypatch):
    """问题池无未归类行 → {"classified": 0},不报错。"""
    stub = _StubClassifier({})
    _patch_classifier(monkeypatch, stub)
    resp = _client().post("/api/topics/classify-batch")
    assert resp.status_code == 200
    assert resp.json() == {"classified": 0}
    assert stub.calls == []  # 无数据不推理


def test_classify_batch_filters_out_of_range(monkeypatch):
    """Review Focus 1: 桩返回越界标签 → 仅术语表内标签入库(全越界兜底["其他"])。"""
    from app.db.models import TopicClassification
    from app.db.session import SessionLocal
    _make_lcq("怎么退")
    _make_lcq("随便问问")
    stub = _StubClassifier({
        "怎么退": ["退换货", "乱编的类"],   # 越界"乱编的类"应被过滤
        "随便问问": ["乱编的类", "另一个乱类"],  # 全越界 → 兜底 ["其他"]
    })
    _patch_classifier(monkeypatch, stub)
    resp = _client().post("/api/topics/classify-batch")
    assert resp.status_code == 200
    with SessionLocal() as session:
        rows = {r.question_id: r.labels for r in session.query(TopicClassification).all()}
    # 部分越界 → 只留术语表内
    assert rows[_make_lcq_id("怎么退")] == ["退换货"]
    # 全越界 → 兜底 ["其他"]
    assert rows[_make_lcq_id("随便问问")] == ["其他"]


def _make_lcq_id(question: str) -> int:
    from app.db.models import LowConfidenceQuestion
    from app.db.session import SessionLocal
    with SessionLocal() as session:
        row = session.query(LowConfidenceQuestion).filter_by(raw_question=question).first()
        return row.id


def test_classify_batch_classifier_missing_503(monkeypatch):
    """分类器未训练(load 返回 None)→ 503,不裸栈。"""
    import app.api.topics_api as topics_api
    monkeypatch.setattr(topics_api, "get_classifier", lambda *a, **k: None)
    resp = _client().post("/api/topics/classify-batch")
    assert resp.status_code == 503
    assert "分类器" in resp.json()["detail"]


# ── service:load/get ──────────────────────────────────────────

def test_load_classifier_missing_dir_returns_none(tmp_path):
    from app.topics.service import load_classifier
    assert load_classifier(str(tmp_path / "nope")) is None


def test_get_classifier_caches(monkeypatch):
    import app.topics.service as service
    service.reset_classifier()
    calls = {"n": 0}

    def fake_load(model_dir):
        calls["n"] += 1
        return object()

    monkeypatch.setattr(service, "load_classifier", fake_load)
    service.get_classifier("x")
    service.get_classifier("x")
    assert calls["n"] == 1  # 单例,只加载一次


def test_get_classifier_failure_not_cached(monkeypatch):
    """加载失败 → None 不缓存,还原后下一请求自动重试成功(503 不残留)。"""
    import app.topics.service as service
    service.reset_classifier()
    calls = {"n": 0}
    stub = object()

    def fake_load(model_dir):
        calls["n"] += 1
        return None if calls["n"] == 1 else stub

    monkeypatch.setattr(service, "load_classifier", fake_load)
    assert service.get_classifier("x") is None  # 首次失败
    assert service._loaded is False  # 不缓存,可重试
    assert service.get_classifier("x") is stub  # 还原后自动恢复
    assert calls["n"] == 2


# ── stats ─────────────────────────────────────────────────────

def test_stats_zero_count_kept(monkeypatch):
    """零计数类也返回,且按 LABELS 顺序。"""
    from app.db.models import TopicClassification
    from app.db.session import SessionLocal
    from app.topics.taxonomy import LABELS
    _make_lcq("怎么退")
    with SessionLocal() as session:
        session.add(TopicClassification(question_id=1, labels=["退换货", "运费"]))
        session.commit()
    resp = _client().get("/api/topics/stats")
    assert resp.status_code == 200
    data = resp.json()
    assert [d["label"] for d in data] == LABELS  # 全 17 类,顺序一致
    by = {d["label"]: d["count"] for d in data}
    assert by["退换货"] == 1 and by["运费"] == 1
    assert by["保修维修"] == 0  # 零计数保留


# ── questions ─────────────────────────────────────────────────

def test_questions_label_filter(monkeypatch):
    from app.db.models import TopicClassification
    from app.db.session import SessionLocal
    qid = _make_lcq("买大了想退")
    with SessionLocal() as session:
        session.add(TopicClassification(question_id=qid, labels=["尺码", "退换货"]))
        session.commit()
    client = _client()
    resp = client.get("/api/topics/questions", params={"label": "尺码"})
    assert resp.status_code == 200
    items = resp.json()
    assert len(items) == 1
    assert items[0]["question"] == "买大了想退"
    assert "尺码" in items[0]["labels"]
    # 换个不命中的类目 → 空
    assert client.get("/api/topics/questions", params={"label": "发票"}).json() == []


def test_questions_invalid_label_422():
    resp = _client().get("/api/topics/questions", params={"label": "乱编的类"})
    assert resp.status_code == 422
