"""builder.py 双写幂等测试:sqlite + 内存 Milvus 桩,不出网、不装 pymilvus。

断言:首跑 pending→upsert→done 全链;中断后 rebuild_pending 补漏且每 id 仅一次 upsert;
同目录重跑按内容身份幂等跳过;migrate_faq 幂等且 content_type=faq;embed 降级抛错且留 pending。
幂等身份=(content_type, section_path, answer),应用层判重(DDL 无唯一键、无 source_id 列)。
"""
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402
from sqlalchemy import event  # noqa: E402

from app.db.models import Base, Faq  # noqa: E402
from app.db.session import SessionLocal, get_engine  # noqa: E402
from app.knowledge.builder import (  # noqa: E402
    MilvusKB,
    _build_schema,
    build_from_dir,
    migrate_faq,
    rebuild_pending,
)
from app.knowledge.embedding import EmbeddingUnavailable  # noqa: E402
from app.knowledge.models import KnowledgeChunk  # noqa: E402


@event.listens_for(get_engine(), "connect")
def _fk_pragma_on(dbapi_conn, _record):
    cursor = dbapi_conn.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


def setup_function():
    Base.metadata.drop_all(get_engine())
    Base.metadata.create_all(get_engine())


class FakeMilvus:
    """内存 Milvus 桩:记录 ensure_collection / upsert 调用,供幂等断言。"""

    def __init__(self):
        self.ensured_dims: list[int] = []
        self.upserted_ids: list[int] = []  # 保留重复,便于断言"每 id 仅一次 upsert"
        self.upsert_count = 0
        self.upserted_rows: list[dict] = []  # T2:记录完整 data 行(text 等字段断言用)

    def ensure_collection(self, dim):
        self.ensured_dims.append(dim)

    def upsert(self, ids, vectors, rows):
        assert len(ids) == len(vectors) == len(rows)
        self.upserted_ids.extend(ids)
        self.upsert_count += len(ids)
        self.upserted_rows.extend(rows)

    def search(self, query_vec, top_k):
        return []


def _fake_embed(text: str) -> list[float]:
    h = sum(ord(c) for c in text) % 97
    return [(h + i) / 100.0 for i in range(4)]  # 固定 4 维,随文本变化


def _write_kb_docs(docs_dir: Path) -> None:
    (docs_dir / "faq_商品.md").write_text(
        "# 运费说明\n**问:** 邮费是多少？\n满 99 元免邮，不满 99 元收 8 元运费。\n",
        encoding="utf-8",
    )


def test_build_first_run_full_chain(tmp_path):
    _write_kb_docs(tmp_path)
    milvus = FakeMilvus()
    stats = build_from_dir(tmp_path, milvus, _fake_embed)
    assert stats == {"inserted": 1, "vectorized": 1, "skipped": 0}
    assert milvus.upsert_count == 1
    assert len(milvus.ensured_dims) >= 1  # 建集合被调用
    with SessionLocal() as s:
        chunk = s.query(KnowledgeChunk).one()
        assert chunk.vectorize_status == "done"
        assert chunk.vector_id == str(chunk.id)
        assert chunk.content_type == "faq"
        assert chunk.questions == "邮费是多少？"
        assert chunk.category == "运费说明"


def test_interrupt_then_rebuild_completes_and_upserts_once(tmp_path):
    _write_kb_docs(tmp_path)
    milvus = FakeMilvus()

    def boom(text):
        raise EmbeddingUnavailable("嵌入服务未配置")

    with pytest.raises(EmbeddingUnavailable):
        build_from_dir(tmp_path, milvus, boom)
    # 中断后:MySQL 有 pending,Milvus 零 upsert
    assert milvus.upsert_count == 0
    with SessionLocal() as s:
        assert s.query(KnowledgeChunk).one().vectorize_status == "pending"
    # rebuild 补漏:done + 每 id 仅一次 upsert
    stats = rebuild_pending(milvus, _fake_embed)
    assert stats["vectorized"] == 1
    assert milvus.upsert_count == 1
    with SessionLocal() as s:
        chunk = s.query(KnowledgeChunk).one()
        assert chunk.vectorize_status == "done"
        assert chunk.vector_id == str(chunk.id)
        assert milvus.upserted_ids.count(chunk.id) == 1


def test_build_rerun_skips_existing(tmp_path):
    _write_kb_docs(tmp_path)
    build_from_dir(tmp_path, FakeMilvus(), _fake_embed)
    milvus2 = FakeMilvus()
    stats = build_from_dir(tmp_path, milvus2, _fake_embed)
    assert stats == {"inserted": 0, "vectorized": 0, "skipped": 1}
    assert milvus2.upsert_count == 0
    with SessionLocal() as s:
        assert s.query(KnowledgeChunk).count() == 1


def test_embed_unavailable_leaves_pending_and_raises(tmp_path):
    _write_kb_docs(tmp_path)
    milvus = FakeMilvus()

    def boom(text):
        raise EmbeddingUnavailable("嵌入服务未配置")

    with pytest.raises(EmbeddingUnavailable, match="嵌入服务未配置"):
        build_from_dir(tmp_path, milvus, boom)
    assert milvus.upsert_count == 0
    with SessionLocal() as s:
        assert s.query(KnowledgeChunk).one().vectorize_status == "pending"


def test_migrate_faq_idempotent_and_content_type(tmp_path):
    with SessionLocal() as s:
        s.add_all(
            [
                Faq(id=1, question="运费多少?", answer="满 99 免邮。", category="物流"),
                Faq(id=2, question="怎么退货?", answer="7 天无理由。", category="售后"),
            ]
        )
        s.commit()
    stats = migrate_faq()
    assert stats == {"migrated": 2, "skipped": 0}
    with SessionLocal() as s:
        faq_rows = s.query(KnowledgeChunk).filter_by(content_type="faq").all()
        assert len(faq_rows) == 2
        assert all(r.vectorize_status == "pending" for r in faq_rows)
    stats2 = migrate_faq()
    assert stats2 == {"migrated": 0, "skipped": 2}
    with SessionLocal() as s:
        assert s.query(KnowledgeChunk).filter_by(content_type="faq").count() == 2


def test_migrated_faq_go_through_rebuild(tmp_path):
    with SessionLocal() as s:
        s.add(Faq(id=1, question="运费多少?", answer="满 99 免邮。", category="物流"))
        s.commit()
    migrate_faq()
    milvus = FakeMilvus()
    stats = rebuild_pending(milvus, _fake_embed)
    assert stats["vectorized"] == 1
    with SessionLocal() as s:
        row = s.query(KnowledgeChunk).one()
        assert row.vectorize_status == "done"
        assert row.content_type == "faq"


class _FakeMilvusClient:
    """client 级桩:提供 MilvusKB.row_count/drop_collection/hybrid_search 用到的方法并记录调用。

    drop_collection 会把 has_collection_flag 翻 False,模拟真实 MilvusClient 行为。
    """

    def __init__(self, has_collection: bool = True, row_count: str = "0"):
        self.has_collection_flag = has_collection
        self._row_count = row_count
        self.drop_calls = 0
        self.hybrid_calls: list[dict] = []

    def has_collection(self, name):
        assert name == MilvusKB.COLLECTION
        return self.has_collection_flag

    def get_collection_stats(self, name):
        assert name == MilvusKB.COLLECTION
        return {"row_count": self._row_count}

    def drop_collection(self, name):
        assert name == MilvusKB.COLLECTION
        self.drop_calls += 1
        self.has_collection_flag = False

    def hybrid_search(self, name, reqs, ranker, limit, output_fields=None):
        self.hybrid_calls.append(
            {"name": name, "reqs": reqs, "ranker": ranker, "limit": limit, "output_fields": output_fields}
        )
        return [
            [{"id": 1, "distance": 0.03, "entity": {"question": "q", "answer": "a"}}],
            [{"id": 2, "distance": 0.02, "entity": None}],
        ]


def test_build_from_dir_vectorize_false(tmp_path):
    _write_kb_docs(tmp_path)
    milvus = FakeMilvus()
    stats = build_from_dir(tmp_path, milvus, _fake_embed, vectorize=False)
    assert stats == {"inserted": 1, "vectorized": 0, "skipped": 0}
    assert len(milvus.ensured_dims) == 0  # 未向量化时不建集合
    assert milvus.upsert_count == 0
    with SessionLocal() as s:
        assert all(c.vectorize_status == "pending" for c in s.query(KnowledgeChunk))


def test_milvus_row_count_missing_collection():
    kb = MilvusKB(uri="http://127.0.0.1:1")
    kb._client = _FakeMilvusClient(has_collection=False)
    assert kb.row_count() == 0


def test_milvus_row_count_value_and_drop_idempotent():
    kb = MilvusKB(uri="http://127.0.0.1:1")
    fake = _FakeMilvusClient(has_collection=True, row_count="26")
    kb._client = fake
    assert kb.row_count() == 26
    kb.drop_collection()  # 有集合 → drop 被调
    assert fake.drop_calls == 1
    kb.drop_collection()  # 集合已不存在 → 静默,不抛
    assert fake.drop_calls == 1


# ---------- Ch04 T2:schema 带 BM25 function + upsert 行带 text ----------


def test_upsert_rows_carry_text(tmp_path):
    """向量化时 upsert 的 data 行必须带 text(=三格拼接),且不含 sparse(服务端 BM25 生成)。"""
    _write_kb_docs(tmp_path)
    milvus = FakeMilvus()
    build_from_dir(tmp_path, milvus, _fake_embed)
    row = milvus.upserted_rows[0]
    # faq 块的 answer 含 **问:** 原文行(Ch03 切分行为,text 随之)
    assert row["text"] == (
        "运费说明\n邮费是多少？\n**问:** 邮费是多少？\n满 99 元免邮，不满 99 元收 8 元运费。"
    )
    assert "sparse" not in row  # sparse 由服务端 BM25 function 自动生成
    assert row["question"] == "邮费是多少？"
    assert row["answer"].startswith("**问:** 邮费是多少？")
    assert row["section_path"]


def test_build_schema_has_bm25_function_and_metadata():
    """真实 schema 构造:含 text/sparse 字段、BM25 function(jieba)、元数据字段与 dense 索引。"""
    schema = _build_schema(dim=4)
    field_names = {f.name for f in schema.fields}
    assert {
        "id", "vector", "text", "sparse", "category", "content_type",
        "question", "answer", "section_path",
    } <= field_names
    text_field = next(f for f in schema.fields if f.name == "text")
    analyzer = text_field.params["analyzer_params"]
    analyzer = json.loads(analyzer) if isinstance(analyzer, str) else analyzer
    assert analyzer == {"tokenizer": "jieba"}
    (bm25,) = schema.functions
    from pymilvus import FunctionType

    assert bm25.type == FunctionType.BM25
    assert bm25.input_field_names == ["text"]
    assert bm25.output_field_names == ["sparse"]


def test_vectorize_clips_oversized_fields(tmp_path):
    """超长元数据(如 dig 挖掘的 QA)入库侧截断,防 Milvus 拒收整行导致 chunk 死循环 pending。"""
    with SessionLocal() as s:
        s.add(
            KnowledgeChunk(
                category="c" * 300,
                questions="q" * 2000,
                answer="a" * 5000,
                section_path="p" * 600,
                content_type="faq",
                vectorize_status="pending",
            )
        )
        s.commit()
    milvus = FakeMilvus()
    assert rebuild_pending(milvus, _fake_embed) == {"vectorized": 1}
    row = milvus.upserted_rows[0]
    assert len(row["answer"]) == 4096
    assert len(row["question"]) == 1024
    assert len(row["section_path"]) == 512
    assert len(row["category"]) == 255
    assert len(row["text"]) == 4096  # 截断退化场景:BM25 与 answer 不再逐字同步,可接受


def test_milvus_kb_hybrid_search_wrapper_normalizes_hits():
    """生产包装层:MilvusKB.hybrid_search 必须存在并把 client hit 归一成 {id,distance,entity}。

    (T5 评审 Critical:retriever 调 kb.hybrid_search,包装层缺失会让真实环境静默降级 dense。)
    """
    kb = MilvusKB(uri="http://127.0.0.1:1")
    fake = _FakeMilvusClient()
    kb._client = fake
    reqs = [object(), object()]  # 透传,不校验内部形状
    groups = kb.hybrid_search(reqs, ranker=object(), limit=50, output_fields=["question"])
    assert groups[0][0] == {"id": 1, "distance": 0.03, "entity": {"question": "q", "answer": "a"}}
    assert groups[1][0]["entity"] == {}  # entity None → {}(归一化兜底)
    call = fake.hybrid_calls[0]
    assert call["name"] == MilvusKB.COLLECTION
    assert call["limit"] == 50 and call["output_fields"] == ["question"]
