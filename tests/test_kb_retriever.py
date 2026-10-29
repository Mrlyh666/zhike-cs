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
from app.knowledge.retriever import RetrievalUnavailable, hybrid_search, semantic_search  # noqa: E402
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
    def __init__(self, hits=None, raise_exc=None, hybrid_hits=None, hybrid_raise=None):
        self._hits = hits or []
        self._raise = raise_exc
        self._hybrid_hits = hybrid_hits  # [[{id,distance,entity},...]] (MilvusClient.hybrid_search 返回形)
        self._hybrid_raise = hybrid_raise
        self.hybrid_calls: list[dict] = []  # 记录 (reqs, ranker, limit, output_fields)

    def ensure_collection(self, dim):
        pass

    def upsert(self, ids, vectors, rows):
        pass

    def search(self, query_vec, top_k):
        if self._raise is not None:
            raise self._raise
        return self._hits[:top_k]

    def hybrid_search(self, reqs, ranker, limit, output_fields=None):
        self.hybrid_calls.append(
            {"reqs": reqs, "ranker": ranker, "limit": limit, "output_fields": output_fields}
        )
        if self._hybrid_raise is not None:
            raise self._hybrid_raise
        return [list(self._hybrid_hits or [])]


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

    # T6 接线迁移:semantic_search → hybrid_search(patch 点与桩形状随之,断言不变)
    monkeypatch.setattr(
        faq_mod,
        "hybrid_search",
        lambda q, top_k=None, **k: [
            {"chunk_id": 1, "id": 1, "score": 0.9, "question": "邮费是多少?",
             "answer": "满 99 免邮。", "category": "运费", "content_type": "faq", "section_path": "运费"}
        ],
    )
    data = json.loads(query_faq.invoke({"keyword": "邮费"}))
    assert data["found"] is True
    assert data["faqs"][0]["answer"] == "满 99 免邮。"
    assert data["faqs"][0]["category"] == "运费"


def test_query_faq_semantic_no_hit(monkeypatch):
    import app.tools.faq as faq_mod

    # T6 接线迁移:semantic_search → hybrid_search
    monkeypatch.setattr(faq_mod, "hybrid_search", lambda q, top_k=None, **k: [])
    data = json.loads(query_faq.invoke({"keyword": "不存在的问法"}))
    assert data == {"found": False}


def test_query_faq_fallback_to_like_when_semantic_down(monkeypatch):
    import app.tools.faq as faq_mod

    def down(q, top_k=None, **k):
        raise RetrievalUnavailable("kb 不可用")

    # T6 接线迁移:检索从 semantic_search 换为 hybrid_search,patch 点随之(断言语义不变)
    monkeypatch.setattr(faq_mod, "hybrid_search", down)
    data = json.loads(query_faq.invoke({"keyword": "退货"}))  # seed() 含退货 faq
    assert data["found"] is True
    assert all("退货" in f["question"] for f in data["faqs"])


def test_registry_timeout_override_for_query_faq():
    from app.tools.registry import _timeout_for

    # Ch04:query_faq 管线含 LLM 改写(实测 ~36s),超时 15→45s
    assert _timeout_for(query_faq) == 45.0
    assert _timeout_for(query_order) == 5.0


# ---------- Ch04 T5: hybrid_search(dense + BM25 → RRF → rerank) ----------


def _hy_hit(cid, dist, question="q", answer="a", category="c", content_type="faq", section_path="sp"):
    return {
        "id": cid,
        "distance": dist,
        "entity": {
            "question": question,
            "answer": answer,
            "category": category,
            "content_type": content_type,
            "section_path": section_path,
        },
    }


def test_hybrid_fuses_two_requests_with_rrf():
    milvus = FakeMilvusKB(
        hybrid_hits=[_hy_hit(1, 0.03), _hy_hit(2, 0.02, question="q2")]
    )
    out = hybrid_search("邮费", milvus=milvus, embed=_fake_embed)
    call = milvus.hybrid_calls[0]
    assert len(call["reqs"]) == 2  # dense + sparse 两路
    assert {r.anns_field for r in call["reqs"]} == {"vector", "sparse"}
    assert all(r.limit == 50 for r in call["reqs"])  # 各召回 Top-50
    from pymilvus import RRFRanker

    assert isinstance(call["ranker"], RRFRanker)
    assert "question" in call["output_fields"] and "section_path" in call["output_fields"]
    assert [r["chunk_id"] for r in out] == [1, 2]
    assert out[0]["question"] == "q" and out[0]["section_path"] == "sp"


def test_hybrid_applies_rerank_and_top_k():
    milvus = FakeMilvusKB(
        hybrid_hits=[_hy_hit(1, 0.03), _hy_hit(2, 0.02), _hy_hit(3, 0.01)]
    )
    rerank_fn = lambda q, docs, top_n: [{"index": 2, "score": 0.9}, {"index": 0, "score": 0.1}]
    out = hybrid_search("邮费", top_k=2, milvus=milvus, embed=_fake_embed, rerank_fn=rerank_fn)
    assert [r["chunk_id"] for r in out] == [3, 1]  # rerank 序
    assert out[0]["score"] == 0.9  # score 取 rerank 分
    assert len(out) == 2


def test_hybrid_degrades_to_rrf_when_rerank_fails():
    milvus = FakeMilvusKB(hybrid_hits=[_hy_hit(1, 0.03), _hy_hit(2, 0.02)])

    def boom(q, docs, top_n):
        raise RuntimeError("重排接口 502")

    out = hybrid_search("邮费", milvus=milvus, embed=_fake_embed, rerank_fn=boom)
    assert [r["chunk_id"] for r in out] == [1, 2]  # RRF 原序降级,不抛
    assert all(r["score_is_rrf"] for r in out)  # T6 评审:降级必须打标记,防 RRF 分误撞阈值


def test_hybrid_rerank_success_has_no_rrf_marker():
    milvus = FakeMilvusKB(hybrid_hits=[_hy_hit(1, 0.03)])
    out = hybrid_search("邮费", milvus=milvus, embed=_fake_embed,
                        rerank_fn=lambda q, docs, top_n: [{"index": 0, "score": 0.88}])
    assert out[0]["score"] == 0.88 and "score_is_rrf" not in out[0]


def test_hybrid_degrades_to_dense_when_sparse_errors():
    milvus = FakeMilvusKB(hybrid_raise=RuntimeError("sparse 纯符号拒收"), hits=[{"id": 7, "score": 0.8}])
    out = hybrid_search("!!!", milvus=milvus, embed=_fake_embed)
    assert [r["chunk_id"] for r in out] == [7]  # dense 单路兜底,不抛


def test_hybrid_passes_filter_expr_to_both_requests():
    milvus = FakeMilvusKB(hybrid_hits=[])
    hybrid_search("邮费", milvus=milvus, embed=_fake_embed, filter_expr="category == '运费'")
    reqs = milvus.hybrid_calls[0]["reqs"]
    assert all(r.expr == "category == '运费'" for r in reqs)


# ---------- T9: 四策略参数化 ----------


def test_strategy_pure_dense_single_dense_request():
    milvus = FakeMilvusKB(hybrid_hits=[_hy_hit(1, 0.03)])
    hybrid_search("邮费", milvus=milvus, embed=_fake_embed, strategy="pure_dense")
    reqs = milvus.hybrid_calls[0]["reqs"]
    assert len(reqs) == 1 and reqs[0].anns_field == "vector"


def test_strategy_pure_bm25_skips_embed():
    milvus = FakeMilvusKB(hybrid_hits=[_hy_hit(1, 0.03)])

    def boom(text):
        raise RuntimeError("不应被调用")

    out = hybrid_search("邮费", milvus=milvus, embed=boom, strategy="pure_bm25")
    assert [r["chunk_id"] for r in out] == [1]  # 纯 BM25 不依赖嵌入
    assert milvus.hybrid_calls[0]["reqs"][0].anns_field == "sparse"


def test_strategy_hybrid_ignores_rerank_fn():
    milvus = FakeMilvusKB(hybrid_hits=[_hy_hit(1, 0.03), _hy_hit(2, 0.02)])

    def rerank_fn(q, docs, top_n):
        raise AssertionError("hybrid 策略不应调 rerank")

    out = hybrid_search("邮费", milvus=milvus, embed=_fake_embed, rerank_fn=rerank_fn, strategy="hybrid")
    assert [r["chunk_id"] for r in out] == [1, 2]  # RRF 原序,score 未被 rerank 覆盖


def test_strategy_default_is_hybrid_rerank():
    milvus = FakeMilvusKB(hybrid_hits=[_hy_hit(1, 0.03), _hy_hit(2, 0.02)])
    calls = []

    def rerank_fn(q, docs, top_n):
        calls.append(top_n)
        return [{"index": 1, "score": 0.9}]

    out = hybrid_search("邮费", milvus=milvus, embed=_fake_embed, rerank_fn=rerank_fn)
    assert calls and out[0]["chunk_id"] == 2  # 默认策略走 rerank


def test_hybrid_embed_failure_raises_unavailable():
    def boom(text):
        raise RuntimeError("嵌入服务未配置")

    with pytest.raises(RetrievalUnavailable):
        hybrid_search("邮费", milvus=FakeMilvusKB(hybrid_hits=[]), embed=boom)
