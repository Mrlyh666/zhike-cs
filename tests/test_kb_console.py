"""/kb 运维台 API 层测试:读侧 + 材料保存 + 检索自测(作业端点 T6 补)。

sqlite + 假 MilvusKB/_embed 注入,不出网、不装 pymilvus;
monkeypatch 缝:kb._milvus/_embed/_llm 与 KB_DOCS_DIR/KB_CONV_DIR(spec §8)。
T6 前 router 未挂进 app.main,make_client() 自建最小 app(T6 改挂 app.main)。
"""
import threading  # noqa: E402
import time  # noqa: E402

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.api import kb  # noqa: E402
from app.db.models import Base, Conversation, Faq, Message  # noqa: E402
from app.db.session import SessionLocal, get_engine  # noqa: E402
from app.knowledge.models import KnowledgeChunk, QaExtractionStaging  # noqa: E402
from app.knowledge.retriever import RetrievalUnavailable  # noqa: E402

_FAKE_EMBED = lambda text: [0.1, 0.2, 0.3, 0.4]  # noqa: E731


def setup_function():
    Base.metadata.drop_all(get_engine())
    Base.metadata.create_all(get_engine())


def make_client() -> TestClient:
    from app.main import app as main_app  # T6 起挂主 app(含 /kb 路由与 ops 端点)

    return TestClient(main_app)


@pytest.fixture()
def client() -> TestClient:
    return make_client()


@pytest.fixture()
def kb_dir(tmp_path, monkeypatch):
    d = tmp_path / "kb_docs"
    d.mkdir()
    monkeypatch.setattr(kb, "KB_DOCS_DIR", d)
    return d


class _FakeMilvusKB:
    """假 MilvusKB:row_count/search 行为可注入,upsert/ensure/drop 记数。"""

    def __init__(self, row_count=0, row_count_raises=False, search_raises=False, ensure_raises=False):
        self._row_count = row_count
        self._row_count_raises = row_count_raises
        self._search_raises = search_raises  # False | True(RuntimeError) | 异常类(如 RetrievalUnavailable)
        self._ensure_raises = ensure_raises
        self.upsert_calls = 0
        self.dropped = False

    def ensure_collection(self, dim):
        if self._ensure_raises:
            raise RuntimeError("ensure collection down")

    def upsert(self, ids, vectors, rows):
        self.upsert_calls += len(ids)

    def search(self, query_vec, top_k):
        if self._search_raises:
            exc = RuntimeError if self._search_raises is True else self._search_raises
            raise exc("milvus search down")
        return []

    def row_count(self):
        if self._row_count_raises:
            raise ConnectionError("connect ECONNREFUSED 127.0.0.1:19530")
        return self._row_count

    def drop_collection(self):
        self.dropped = True


def _patch_kb_env(monkeypatch, fake_milvus, embed=_FAKE_EMBED):
    monkeypatch.setattr(kb, "_milvus", lambda: fake_milvus)
    monkeypatch.setattr(kb, "_embed", lambda: embed)


def test_inventory_degrades_when_milvus_down(client, monkeypatch, kb_dir):
    _patch_kb_env(monkeypatch, _FakeMilvusKB(row_count_raises=True))
    r = client.get("/api/kb/inventory")
    assert r.status_code == 200
    b = r.json()
    assert b["milvus_count"] is None
    assert b["dual_write"]["ok"] is None
    assert "Milvus 不可用" in b["dual_write"]["note"]


def test_inventory_counts_and_dual_write_ok(client, monkeypatch, kb_dir):
    _patch_kb_env(monkeypatch, _FakeMilvusKB(row_count=2))
    with SessionLocal() as s:
        s.add_all(
            [
                KnowledgeChunk(category="c", questions="q1", answer="a1", content_type="faq", vectorize_status="done", is_key_clause=True),
                KnowledgeChunk(category="c", questions="q2", answer="a2", content_type="faq", vectorize_status="done"),
                KnowledgeChunk(category="c", questions="q3", answer="a3", content_type="policy", vectorize_status="pending"),
                QaExtractionStaging(batch_no="b1", source_ref="r1", question="q", answer="a", status="kept"),
            ]
        )
        s.commit()
    b = client.get("/api/kb/inventory").json()
    assert (b["chunks_total"], b["done"], b["pending"]) == (3, 2, 1)
    assert b["key_clauses"] == 1
    assert b["milvus_count"] == 2 and b["dual_write"]["ok"] is True
    assert b["staging"] == {"extracted": 0, "kept": 1, "discarded": 0, "batches": 1}


def test_materials_lists_with_features(client, kb_dir):
    (kb_dir / "faq_测试.md").write_text(
        "# 运费\n\n## 快递\n\n**问:** 邮费是多少?\n\n满 99 免邮。\n", encoding="utf-8"
    )
    b = client.get("/api/kb/materials").json()
    assert len(b) == 1
    m = b[0]
    assert m["name"] == "faq_测试.md" and m["content_type"] == "faq"
    assert m["chunks"] >= 2
    assert "标题切节" in m["features"]
    assert m["bytes"] > 0


def test_materials_chunks_404(client, kb_dir):
    assert client.get("/api/kb/materials/nope.md/chunks").status_code == 404


def test_preview_zero_write(client, kb_dir):
    r = client.post("/api/kb/preview", json={"name": "faq_t.md", "content": "## 节\n内容一句话。\n"})
    assert r.status_code == 200
    body = r.json()
    assert isinstance(body, list) and body
    assert {"category", "questions", "answer", "section_path", "is_key_clause", "source_id"} <= set(body[0])
    assert not (kb_dir / "faq_t.md").exists()  # dry-run 零写盘


def test_save_rejects_traversal_and_non_md(client, kb_dir):
    for bad in ("../x", "a/b.md", ".hidden"):
        assert (
            client.post("/api/kb/materials", json={"name": bad, "content": "内容。"}).status_code == 400
        )
    assert list(kb_dir.glob("*")) == []  # 400 未写任何文件
    ok = client.post("/api/kb/materials", json={"name": "faq_ok", "content": "## 节\n内容。"})
    assert ok.status_code == 200 and ok.json() == {"name": "faq_ok.md", "overwrote": False}
    assert (kb_dir / "faq_ok.md").exists()
    again = client.post("/api/kb/materials", json={"name": "faq_ok.md", "content": "## 节\n改过的内容。"})
    assert again.json() == {"name": "faq_ok.md", "overwrote": True}


def test_search_two_routes_independent(client, monkeypatch, kb_dir):
    _patch_kb_env(monkeypatch, _FakeMilvusKB(search_raises=True))
    with SessionLocal() as s:
        s.add(Faq(question="怎么退货?", answer="7 天无理由。", category="售后"))
        s.commit()
    b = client.post("/api/kb/search", json={"query": "退货"}).json()
    assert "error" in b["dense"]  # dense 降级,不 500
    assert isinstance(b["like"], list) and b["like"][0]["question"] == "怎么退货?"


def test_search_empty_query_400(client, kb_dir):
    assert client.post("/api/kb/search", json={"query": "  "}).status_code == 400


def test_staging_and_recent_lists(client, kb_dir):
    with SessionLocal() as s:
        s.add(QaExtractionStaging(batch_no="b1", source_ref="r1", question="q1", answer="a1", status="extracted"))
        s.add(KnowledgeChunk(category="c", questions="q1\nq2", answer="a1", content_type="faq", vectorize_status="done"))
        s.commit()
    st = client.get("/api/kb/staging").json()
    assert st and st[0]["status"] == "extracted" and st[0]["source_ref"] == "r1"
    rc = client.get("/api/kb/chunks/recent").json()
    assert rc and rc[0]["vectorize_status"] == "done" and rc[0]["question_head"] == "q1"


# ---------- T6: ops 作业端点 ----------


def _wait(client, job_id: str, timeout: float = 15.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = client.get(f"/api/kb/jobs/{job_id}")
        assert r.status_code == 200
        st = r.json()
        if st["status"] != "running":
            return st
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} 未在 {timeout}s 内结束")


def _seed_db(n_chunks: int, n_staging: int, pending: bool = True):
    with SessionLocal() as s:
        for i in range(n_chunks):
            s.add(
                KnowledgeChunk(
                    category=f"c{i}",
                    questions=f"q{i}",
                    answer=f"a{i}",
                    content_type="faq",
                    vectorize_status="pending" if pending else "done",
                )
            )
        for i in range(n_staging):
            s.add(
                QaExtractionStaging(
                    batch_no="b0", source_ref=f"r{i}", question=f"q{i}", answer=f"a{i}", status="extracted"
                )
            )
        s.commit()


def test_ops_seed_conv(client, monkeypatch, tmp_path):
    conv_dir = tmp_path / "convs"
    conv_dir.mkdir()
    (conv_dir / "demo_x.md").write_text("user: 邮费多少?\nassistant: 满 99 免邮。\n", encoding="utf-8")
    monkeypatch.setattr(kb, "KB_CONV_DIR", conv_dir)
    r = client.post("/api/kb/ops/seed-conv")
    assert r.status_code == 200 and r.json() == {"seeded": 1, "skipped": 0}
    assert client.post("/api/kb/ops/seed-conv").json() == {"seeded": 0, "skipped": 1}  # 幂等
    with SessionLocal() as s:
        assert s.query(Conversation).filter_by(session_id="demo_x").count() == 1
        assert s.query(Message).count() == 2


def test_ops_build_202_then_done(client, monkeypatch, kb_dir):
    (kb_dir / "faq_x.md").write_text("# T\n\n## S\n\n内容一句话。\n", encoding="utf-8")
    fake = _FakeMilvusKB()
    _patch_kb_env(monkeypatch, fake)
    r = client.post("/api/kb/ops/kb-build", json={"vectorize": True})
    assert r.status_code == 202 and "job_id" in r.json()
    st = _wait(client, r.json()["job_id"])
    assert st["status"] == "done" and st["op"] == "kb-build"
    assert st["result"]["inserted"] == 1
    assert fake.upsert_calls == 1  # vectorize=true 真调 upsert
    inv = client.get("/api/kb/inventory").json()
    assert inv["chunks_total"] == 1 and inv["done"] == 1 and inv["pending"] == 0


def test_ops_build_concurrent_409(client, monkeypatch, kb_dir):
    gate = threading.Event()

    def gate_fn(*a, **k):
        gate.wait(5)
        return {"inserted": 0, "vectorized": 0, "skipped": 0}

    monkeypatch.setattr(kb, "build_from_dir", gate_fn)
    jid = client.post("/api/kb/ops/kb-build").json()["job_id"]
    try:
        assert client.post("/api/kb/ops/kb-build").status_code == 409  # 同 op 在跑 → 409
    finally:
        gate.set()
    assert _wait(client, jid)["status"] == "done"


def test_ops_build_milvus_down_pending_survives(client, monkeypatch, kb_dir):
    (kb_dir / "faq_y.md").write_text("# T\n\n## S\n\n内容。\n", encoding="utf-8")
    fake = _FakeMilvusKB(ensure_raises=True)
    _patch_kb_env(monkeypatch, fake)
    jid = client.post("/api/kb/ops/kb-build").json()["job_id"]
    st = _wait(client, jid)
    assert st["status"] == "failed" and "ensure" in st["error"]
    assert client.get("/api/kb/inventory").json()["pending"] == 1  # pending 行保留,可重跑


def test_ops_reset_idempotent(client, monkeypatch, kb_dir):
    _seed_db(3, 2)
    fake = _FakeMilvusKB()
    _patch_kb_env(monkeypatch, fake)
    b1 = client.post("/api/kb/ops/kb-reset").json()
    assert b1 == {"milvus_dropped": True, "staging_cleared": 2, "chunks_cleared": 3}
    assert fake.dropped is True
    assert client.get("/api/kb/inventory").json()["chunks_total"] == 0
    b2 = client.post("/api/kb/ops/kb-reset").json()  # 重按收敛
    assert b2 == {"milvus_dropped": True, "staging_cleared": 0, "chunks_cleared": 0}


def test_ops_reset_partial_failure_second_call_converges(client, monkeypatch, kb_dir):
    _seed_db(2, 1)
    fake = _FakeMilvusKB()
    _patch_kb_env(monkeypatch, fake)

    class _BoomSession:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, *a, **k):
            raise RuntimeError("db down")

        def commit(self):
            pass

    class _BoomFactory:
        def __call__(self):
            return _BoomSession()

    monkeypatch.setattr(kb, "SessionLocal", _BoomFactory())
    assert client.post("/api/kb/ops/kb-reset").status_code == 500  # drop 成功后 DB 阶段炸
    monkeypatch.setattr(kb, "SessionLocal", SessionLocal)  # 恢复
    assert fake.dropped is True  # Milvus 已清
    assert client.get("/api/kb/inventory").json()["chunks_total"] == 2  # DB 残留可见
    b = client.post("/api/kb/ops/kb-reset").json()  # 重按收敛
    assert b == {"milvus_dropped": True, "staging_cleared": 1, "chunks_cleared": 2}


def test_ops_mine_job(client, monkeypatch, kb_dir, tmp_path):
    conv_dir = tmp_path / "convs"
    conv_dir.mkdir()
    (conv_dir / "demo_m.md").write_text("user: 邮费多少?\nassistant: 满 99 免邮。\n", encoding="utf-8")
    monkeypatch.setattr(kb, "KB_CONV_DIR", conv_dir)
    fake = _FakeMilvusKB()
    _patch_kb_env(monkeypatch, fake)
    fake_llm = lambda prompt: '[{"question": "邮费多少?", "answer": "满 99 免邮。"}]'
    monkeypatch.setattr(kb, "_llm", lambda: fake_llm)
    assert client.post("/api/kb/ops/kb-mine").status_code == 400  # 对话库为空 → 400
    # pipeline:⑥ 把 demo 对话灌进对话库 → ③ 从库挖(brief 钉的源)
    assert client.post("/api/kb/ops/seed-conv").json() == {"seeded": 1, "skipped": 0}
    jid = client.post("/api/kb/ops/kb-mine").json()["job_id"]
    st = _wait(client, jid)
    assert st["status"] == "done"
    assert st["result"] == {"sessions": 1, "extracted": 1, "kept": 1, "discarded": 0}
    inv = client.get("/api/kb/inventory").json()
    assert inv["chunks_total"] == 1 and inv["done"] == 1
    assert inv["staging"]["kept"] == 1
    assert fake.upsert_calls == 1  # kept 经同一双写链路向量化


def test_ops_vectorize_job(client, monkeypatch, kb_dir):
    _seed_db(1, 0)
    fake = _FakeMilvusKB()
    _patch_kb_env(monkeypatch, fake)
    jid = client.post("/api/kb/ops/kb-vectorize").json()["job_id"]
    st = _wait(client, jid)
    assert st["status"] == "done" and st["result"] == {"vectorized": 1}
    assert fake.upsert_calls == 1


def test_jobs_404(client):
    assert client.get("/api/kb/jobs/nope").status_code == 404


def test_kb_route_registered():
    from app.main import app as main_app

    assert any(getattr(r, "path", None) == "/kb" for r in main_app.routes)


def test_search_dense_retrieval_unavailable(client, monkeypatch, kb_dir):
    """T5 评审 Minor#1:RetrievalUnavailable 分支(非 RuntimeError)单独钉住。"""
    _patch_kb_env(monkeypatch, _FakeMilvusKB(search_raises=RetrievalUnavailable))
    b = client.post("/api/kb/search", json={"query": "退货"}).json()
    assert "error" in b["dense"]
