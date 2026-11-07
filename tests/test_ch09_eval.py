# Ch09 T6: 评估流水线(落 eval_runs)+ trend 接口(验收 6)

import pytest


@pytest.fixture(autouse=True)
def _tables():
    from app.db.models import Base
    from app.db.session import get_engine
    Base.metadata.create_all(bind=get_engine())
    yield
    Base.metadata.drop_all(bind=get_engine())


def _stub_metrics() -> dict:
    return {"recall_at_k": 0.9, "mrr": 0.8, "faithfulness": 0.95}


def test_two_runs_persist(monkeypatch):
    """验收 6: 两轮 → eval_runs 2 行,metrics 键齐。"""
    import evals.run_ch09_eval as ev
    monkeypatch.setattr(ev, "_retrieval_metrics", _stub_metrics)
    monkeypatch.setattr(ev, "_generation_metrics", lambda: {"faithfulness": 0.95})
    monkeypatch.setattr(ev, "_dataset_size", lambda: 48)
    r1 = ev.run_eval(triggered_by="手动")
    r2 = ev.run_eval(triggered_by="定时")
    assert r1["triggered_by"] == "手动" and r2["triggered_by"] == "定时"
    from sqlalchemy import func
    from app.db.models import EvalRun
    from app.db.session import SessionLocal
    with SessionLocal() as session:
        assert session.query(func.count(EvalRun.id)).scalar() == 2
        row = session.query(EvalRun).order_by(EvalRun.id).first()
        assert set(row.metrics.keys()) == {"recall_at_k", "mrr", "faithfulness"}


def test_trend_endpoint_order_and_shape(monkeypatch):
    import evals.run_ch09_eval as ev
    monkeypatch.setattr(ev, "_retrieval_metrics", _stub_metrics)
    monkeypatch.setattr(ev, "_generation_metrics", lambda: {"faithfulness": 0.95})
    monkeypatch.setattr(ev, "_dataset_size", lambda: 48)
    ev.run_eval(triggered_by="手动")
    ev.run_eval(triggered_by="定时")
    from fastapi.testclient import TestClient
    from app.main import app
    resp = TestClient(app).get("/api/eval/trend")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data) == 2
    assert data[0]["created_at"] <= data[1]["created_at"]  # 按时间升序
    assert "metrics" in data[0] and "triggered_by" in data[0]


def test_trend_tolerates_malformed_metrics():
    """Review Focus 5: 畸形 metrics 行(非 dict)容错跳过,不崩。"""
    from app.db.models import EvalRun
    from app.db.session import SessionLocal
    with SessionLocal() as session:
        session.add(EvalRun(triggered_by="手动", dataset_size=1,
                            metrics={"recall_at_k": 0.9}))          # 正常行
        session.add(EvalRun(triggered_by="定时", dataset_size=1,
                            metrics=None))                           # 畸形行
        session.commit()
    from fastapi.testclient import TestClient
    from app.main import app
    data = TestClient(app).get("/api/eval/trend").json()
    assert len(data) == 1  # 畸形行跳过
