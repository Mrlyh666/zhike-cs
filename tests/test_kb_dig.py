"""dig.py 对话挖知识测试:LLM/嵌入全桩,不出网。

覆盖:抽取→staging(extracted);解析失败单会话跳过不中断;去重——与库内 faq 超阈值 discarded、
批内互重留首条、policy 永不作靶子;kept 入 knowledge_chunks 双写;重跑同 source_ref 跳过(拍板 8)。
run_dig 直接注入 sessions(不依赖 messages 表);collect_file_sessions 单独测。
"""
from sqlalchemy import event  # noqa: E402

from app.db.models import Base  # noqa: E402
from app.db.session import SessionLocal, get_engine  # noqa: E402
from app.knowledge.dig import (  # noqa: E402
    collect_file_sessions,
    extract_qa,
    run_dig,
)
from app.knowledge.models import KnowledgeChunk, QaExtractionStaging  # noqa: E402


@event.listens_for(get_engine(), "connect")
def _fk_pragma_on(dbapi_conn, _record):
    cursor = dbapi_conn.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


def setup_function():
    Base.metadata.drop_all(get_engine())
    Base.metadata.create_all(get_engine())


class FakeMilvus:
    def __init__(self):
        self.upserted_ids: list[int] = []
        self.upsert_count = 0

    def ensure_collection(self, dim):
        pass

    def upsert(self, ids, vectors, rows):
        self.upserted_ids.extend(ids)
        self.upsert_count += len(ids)

    def search(self, query_vec, top_k):
        return []


def _embed(text: str):
    """关键词→固定向量:相似文本高余弦、不同文本零余弦。"""
    if "退货" in text:
        return [1.0, 0.0, 0.0]
    if "邮费" in text:
        return [0.0, 1.0, 0.0]
    return [0.0, 0.0, 1.0]


def _llm_return(payload: str):
    return lambda prompt: payload


def _count_staging(status=None):
    with SessionLocal() as s:
        q = s.query(QaExtractionStaging)
        if status:
            q = q.filter_by(status=status)
        return q.count()


def _count_chunks(content_type=None):
    with SessionLocal() as s:
        q = s.query(KnowledgeChunk)
        if content_type:
            q = q.filter_by(content_type=content_type)
        return q.count()


def test_extract_parse_fail_returns_empty():
    assert extract_qa("user: x\nassistant: y", _llm_return("这不是 JSON")) == []
    assert extract_qa("user: x\nassistant: y", _llm_return("")) == []


def test_extract_valid_returns_pairs():
    llm = _llm_return('[{"question":"怎么退货?","answer":"7 天。"},{"question":"q2","answer":"a2"}]')
    pairs = extract_qa("user: 退货\nassistant: 7 天", llm)
    assert pairs == [{"question": "怎么退货?", "answer": "7 天。"}, {"question": "q2", "answer": "a2"}]


def test_run_dig_first_batch_staging_and_keep():
    milvus = FakeMilvus()
    llm = _llm_return('[{"question":"怎么退货?","answer":"退货 7 天。"}]')
    stats = run_dig([("s1", "user: 退货\nassistant: 7 天")], milvus, _embed, llm)
    assert stats["extracted"] == 1
    assert stats["kept"] == 1
    assert stats["discarded"] == 0
    assert _count_staging(status="kept") == 1


def test_run_dig_parse_fail_session_skipped_not_abort():
    def llm(prompt):
        if "退货" in prompt:
            return '[{"question":"怎么退货?","answer":"退货 7 天。"}]'
        return "not json"

    milvus = FakeMilvus()
    stats = run_dig(
        [("s1", "user: 退货\nassistant: 7 天"), ("s2", "user: 邮费\nassistant: 8 元")],
        milvus, _embed, llm,
    )
    assert stats["sessions"] == 2  # 两个会话都被处理
    assert stats["extracted"] == 1  # 只有 s1 抽出
    assert _count_staging() == 1
    with SessionLocal() as s:
        assert s.query(QaExtractionStaging).one().source_ref == "s1"


def test_run_dig_dedup_vs_existing_faq_discarded():
    with SessionLocal() as s:
        s.add(KnowledgeChunk(category="退货政策", questions="怎么退货?",
                             answer="7 天无理由退货。", section_path="退货政策",
                             content_type="faq", vectorize_status="done", vector_id="1"))
        s.commit()
    milvus = FakeMilvus()
    llm = _llm_return('[{"question":"怎么退货?","answer":"退货 7 天。"}]')
    stats = run_dig([("s1", "user: 退货\nassistant: 7 天")], milvus, _embed, llm)
    assert stats["extracted"] == 1
    assert stats["discarded"] == 1
    assert stats["kept"] == 0
    assert _count_chunks(content_type="qa") == 0  # 未入知识库


def test_run_dig_intra_batch_dedup_keeps_first():
    milvus = FakeMilvus()
    llm = _llm_return(
        '[{"question":"退货多久?","answer":"退货 7 天。"},{"question":"怎么退货?","answer":"退货 7 天。"}]'
    )
    stats = run_dig([("s1", "user: 退货\nassistant: 7 天")], milvus, _embed, llm)
    assert stats["extracted"] == 2
    assert stats["kept"] == 1
    assert stats["discarded"] == 1
    assert _count_chunks(content_type="qa") == 1


def test_run_dig_policy_never_target():
    with SessionLocal() as s:
        s.add(KnowledgeChunk(category="退货政策", questions="退货须知",
                             answer="退货流程说明。", section_path="退货政策",
                             content_type="policy", vectorize_status="done", vector_id="1"))
        s.commit()
    # 库内只有 policy(高相似),不作靶子 → 挖出的退货 QA 应 kept
    milvus = FakeMilvus()
    llm = _llm_return('[{"question":"怎么退货?","answer":"退货 7 天。"}]')
    stats = run_dig([("s1", "user: 退货\nassistant: 7 天")], milvus, _embed, llm)
    assert stats["kept"] == 1
    assert _count_chunks(content_type="qa") == 1


def test_run_dig_kept_dual_written_to_chunks():
    milvus = FakeMilvus()
    llm = _llm_return('[{"question":"邮费多少?","answer":"满 99 免邮,邮费 8 元。"}]')
    run_dig([("s1", "user: 邮费\nassistant: 8 元")], milvus, _embed, llm)
    assert _count_chunks(content_type="qa") == 1
    assert milvus.upsert_count >= 1
    with SessionLocal() as s:
        chunk = s.query(KnowledgeChunk).filter_by(content_type="qa").one()
        assert chunk.vectorize_status == "done"
        assert chunk.vector_id is not None


def test_run_dig_rerun_same_source_ref_skipped():
    milvus = FakeMilvus()
    llm = _llm_return('[{"question":"怎么退货?","answer":"退货 7 天。"}]')
    sessions = [("s1", "user: 退货\nassistant: 7 天")]
    first = run_dig(sessions, milvus, _embed, llm)
    assert first["extracted"] == 1
    second = run_dig(sessions, milvus, _embed, llm)
    assert second["sessions"] == 0  # source_ref s1 已有 staging 行,跳过
    assert second["extracted"] == 0
    assert _count_staging() == 1  # 未新增


def test_run_dig_batches_get_distinct_batch_no():
    """拍板 4:分批跑,每批一个 batch_no 供追溯——3 会话 batch_size=2 → 2 个批次号。"""
    milvus = FakeMilvus()
    llm = _llm_return('[{"question":"q","answer":"a"}]')
    sessions = [(f"s{i}", f"user: x{i}\nassistant: y{i}") for i in range(3)]
    run_dig(sessions, milvus, _embed, llm, batch_size=2)
    with SessionLocal() as s:
        batch_nos = {r.batch_no for r in s.query(QaExtractionStaging).all()}
    assert len(batch_nos) == 2


def test_run_dig_truncates_long_session_keeps_tail():
    """拍板 9:会话超长按末尾截断保最近对话——头部内容不进 LLM prompt,尾部保留。"""
    milvus = FakeMilvus()
    seen: dict = {}

    def llm(prompt):
        seen["prompt"] = prompt
        return "[]"

    text = (
        "user: 最早的问题\nassistant: 最早的答案\n"
        + "user: 填充\nassistant: 填充\n" * 500
        + "user: 最近的问题\nassistant: 最近的答案\n"
    )
    assert len(text) > 3000
    run_dig([("s1", text)], milvus, _embed, llm)
    assert "最近的问题" in seen["prompt"]
    assert "最早的问题" not in seen["prompt"]


def test_collect_file_sessions(tmp_path):
    (tmp_path / "demo_退货.md").write_text(
        "user: 怎么退货?\nassistant: 7 天\n\nuser: 好的\nassistant: 请寄回。\n", encoding="utf-8"
    )
    sessions = collect_file_sessions(tmp_path)
    assert len(sessions) == 1
    source_ref, text = sessions[0]
    assert source_ref == "demo_退货.md"
    assert "怎么退货?" in text


def test_collect_file_sessions_missing_dir(tmp_path):
    assert collect_file_sessions(tmp_path / "nope") == []
