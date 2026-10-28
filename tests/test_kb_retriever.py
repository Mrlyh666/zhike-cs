"""retriever.py + query_faq 语义化改造 + registry 超时覆盖(嵌入/Milvus 全桩,不出网)。

- semantic_search:命中回 MySQL 取原文 / 无命中空列表 / 低分过滤 / id 缺失跳过 / 嵌入或 Milvus 异常抛 RetrievalUnavailable;
- query_faq:语义命中 found=true、语义无命中 found=false、检索不可用降级 LIKE(Ch02 用例覆盖同一路径);
- registry:query_faq 超时覆盖 15s,其余工具默认 5s。
"""
import json  # noqa: E402

import pytest  # noqa: E402
from sqlalchemy import event  # noqa: E402

from app.db.models import Base  # noqa: E402
from app.db.seed import seed  # noqa: E402
from app.db.session import SessionLocal, get_engine  # noqa: E402
from app.knowledge.models import KnowledgeChunk  # noqa: E402
from app.knowledge.retriever import RetrievalUnavailable, semantic_search  # noqa: E402
from app.tools.ecommerce import query_order  # noqa: E402
from app.tools.faq import query_faq  # noqa: E402


@event.listens_for(get_engine(), "connect")
def _fk_pragma_on(dbapi_conn, _record):
    cursor = dbapi_conn.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


def setup_function():
    Base.metadata.drop_all(get_engine())
    Base.metadata.create_all(get_engine())
    seed()


class FakeMilvusKB:
    def __init__(self, hits=None, raise_exc=None):
        self._hits = hits or []
        self._raise = raise_exc

    def ensure_collection(self, dim):
        pass

    def upsert(self, ids, vectors, rows):
        pass

    def search(self, query_vec, top_k):
        if self._raise is not None:
            raise self._raise
        return self._hits[:top_k]


def _fake_embed(text: str):
    return [0.5, 0.5, 0.5, 0.5]


def _add_done_chunk(id, category, questions, answer, section_path=None, content_type="faq"):
    with SessionLocal() as s:
        c = KnowledgeChunk(
            id=id, category=category, questions=questions, answer=answer,
            section_path=section_path, content_type=content_type,
            vectorize_status="done", vector_id=str(id),
        )
        s.add(c)
        s.commit()


def test_semantic_search_hit_returns_mysql_text():
    _add_done_chunk(1, "运费", "邮费是多少?", "满 99 免邮。", section_path="运费")
    milvus = FakeMilvusKB(hits=[{"id": 1, "score": 0.9}])
    results = semantic_search("邮费", milvus=milvus, embed=_fake_embed)
    assert len(results) == 1
    r = results[0]
    assert r["answer"] == "满 99 免邮。"
    assert r["question"] == "邮费是多少?"
    assert r["category"] == "运费"
    assert r["score"] == 0.9


def test_semantic_search_no_hit_returns_empty():
    assert semantic_search("不存在", milvus=FakeMilvusKB(hits=[]), embed=_fake_embed) == []


def test_semantic_search_filters_low_score():
    _add_done_chunk(1, "C", "q", "a")
    milvus = FakeMilvusKB(hits=[{"id": 1, "score": 0.1}])  # < kb_min_score(0.55)
    assert semantic_search("x", milvus=milvus, embed=_fake_embed) == []


def test_semantic_search_skips_missing_mysql_id():
    milvus = FakeMilvusKB(hits=[{"id": 424242, "score": 0.9}])  # MySQL 无此 id
    assert semantic_search("x", milvus=milvus, embed=_fake_embed) == []


def test_semantic_search_embed_unavailable_raises():
    def boom(text):
        raise RuntimeError("嵌入服务未配置")

    with pytest.raises(RetrievalUnavailable):
        semantic_search("x", milvus=FakeMilvusKB(), embed=boom)


def test_semantic_search_milvus_error_raises():
    milvus = FakeMilvusKB(raise_exc=ConnectionError("milvus down"))
    with pytest.raises(RetrievalUnavailable):
        semantic_search("x", milvus=milvus, embed=_fake_embed)


def test_query_faq_semantic_hit(monkeypatch):
    import app.tools.faq as faq_mod

    monkeypatch.setattr(
        faq_mod,
        "semantic_search",
        lambda q, top_k=None: [
            {"question": "邮费是多少?", "answer": "满 99 免邮。", "category": "运费", "score": 0.9}
        ],
    )
    data = json.loads(query_faq.invoke({"keyword": "邮费"}))
    assert data["found"] is True
    assert data["faqs"][0]["answer"] == "满 99 免邮。"
    assert data["faqs"][0]["category"] == "运费"


def test_query_faq_semantic_no_hit(monkeypatch):
    import app.tools.faq as faq_mod

    monkeypatch.setattr(faq_mod, "semantic_search", lambda q, top_k=None: [])
    data = json.loads(query_faq.invoke({"keyword": "不存在的问法"}))
    assert data == {"found": False}


def test_query_faq_fallback_to_like_when_semantic_down(monkeypatch):
    import app.tools.faq as faq_mod

    def down(q, top_k=None):
        raise RetrievalUnavailable("kb 不可用")

    monkeypatch.setattr(faq_mod, "semantic_search", down)
    data = json.loads(query_faq.invoke({"keyword": "退货"}))  # seed() 含退货 faq
    assert data["found"] is True
    assert all("退货" in f["question"] for f in data["faqs"])


def test_registry_timeout_override_for_query_faq():
    from app.tools.registry import _timeout_for

    assert _timeout_for(query_faq) == 15.0
    assert _timeout_for(query_order) == 5.0
