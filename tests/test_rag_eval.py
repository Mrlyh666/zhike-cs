# /rag-eval 后台三端点桩测试(不触真实评估/LLM;REPORT_DIR 指到 tmp 隔离)

import json
import time

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(tmp_path, monkeypatch):
    """REPORT_DIR 指到 tmp(产物写盘隔离)+ 惰性建 TestClient(main import 链重)。"""
    import app.api.rag_eval_api as mod

    monkeypatch.setattr(mod, "REPORT_DIR", tmp_path)
    from app.main import app
    return TestClient(app)


def test_report_missing_available_false(client):
    """从未跑过评估 → available:false + 引导文案,不报错。"""
    r = client.get("/api/rag-eval/report")
    assert r.status_code == 200
    d = r.json()
    assert d["available"] is False
    assert "重跑评估" in d["detail"]


def test_report_includes_model_roles(client):
    """report 无论有无产物都带 models 三角色(裁判/重排/嵌入),值与 Settings 一致。"""
    from app.core.config import Settings

    s = Settings()
    d = client.get("/api/rag-eval/report").json()
    assert d["models"] == {
        "judge": s.model_name,
        "rerank": s.rerank_model,
        "embed": s.embed_model,
    }


def test_report_reads_latest_json(client, tmp_path):
    """手写一份产物 JSON → report 读到且透出 available:true/dataset_size。"""
    (tmp_path / "ch04_20261101.json").write_text(json.dumps(
        {"dataset_size": 48, "created_at": "2026-11-01T10:00:00",
         "retrieval": {}, "faith_total": 48, "faithful": 39, "hallucination": 9,
         "faith_rows": []}, ensure_ascii=False), encoding="utf-8")
    r = client.get("/api/rag-eval/report")
    assert r.status_code == 200
    d = r.json()
    assert d["available"] is True
    assert d["dataset_size"] == 48
    assert d["report_file"] == "ch04_20261101.json"


def test_run_and_poll_done(client, monkeypatch):
    """run 起后台作业(patch 桩)→ 轮询到 done → result 带 dataset_size。"""
    import app.api.rag_eval_api as mod

    monkeypatch.setattr(mod, "_run_rag_eval",
                        lambda: {"dataset_size": 48, "created_at": "x"})
    r = client.post("/api/rag-eval/run")
    assert r.status_code == 200
    job_id = r.json()["job_id"]
    for _ in range(50):
        st = client.get(f"/api/rag-eval/job/{job_id}").json()
        if st["status"] == "done":
            break
        time.sleep(0.05)
    assert st["status"] == "done"
    assert st["result"]["dataset_size"] == 48


def test_run_conflict_409(client, monkeypatch):
    """同名作业在跑 → 第二次 run 409 防双击。"""
    import app.api.rag_eval_api as mod

    def _slow():
        time.sleep(1.5)
    monkeypatch.setattr(mod, "_run_rag_eval", _slow)
    first = client.post("/api/rag-eval/run")
    assert first.status_code == 200
    second = client.post("/api/rag-eval/run")
    assert second.status_code == 409


def test_job_unknown_404(client):
    """未知 job_id → 404(注册表淘汰后轮询不死循环)。"""
    r = client.get("/api/rag-eval/job/nonexistent")
    assert r.status_code == 404


def test_faith_summary_counts():
    """_faith_summary:faithful/hallucination/no_evidence 计数 + 分桶。"""
    from app.api.rag_eval_api import _faith_summary

    rows = [
        {"bucket": "A_policy", "faith": "faithful"},
        {"bucket": "A_policy", "faith": "hallucination"},
        {"bucket": "B_model", "faith": "faithful"},
        {"bucket": "B_model", "faith": "no_evidence"},
    ]
    s = _faith_summary(rows)
    assert s["total"] == 4
    assert s["faithful"] == 2
    assert s["hallucination"] == 1
    assert s["no_evidence"] == 1
    assert s["by_bucket"]["A_policy"] == {"total": 2, "faithful": 1}
    assert s["by_bucket"]["B_model"] == {"total": 2, "faithful": 1}
