"""Ch04 T7 生成质量控制单测:证据组装(交错+引用)、自评(fail-open)、低置信落池、负面知识清单。

纯单测:桩 llm + sqlite;SSE 集成路径由 T11 验收覆盖。
"""
import pytest  # noqa: E402
from sqlalchemy import event  # noqa: E402

from app.db.models import Base, LowConfidenceQuestion  # noqa: E402
from app.db.pool import add_low_confidence_question  # noqa: E402
from app.db.session import SessionLocal, get_engine  # noqa: E402
from app.api.chat import build_evidence_block, judge_usefulness  # noqa: E402


@event.listens_for(get_engine(), "connect")
def _fk_pragma_on(dbapi_conn, _record):
    cursor = dbapi_conn.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


def setup_function():
    Base.metadata.drop_all(get_engine())
    Base.metadata.create_all(get_engine())


_FAQS = [
    {"chunk_id": 1, "section_path": "售后>运费", "question": "q1", "answer": "a1", "score": 0.9},
    {"chunk_id": 2, "section_path": "售后>退款", "question": "q2", "answer": "a2", "score": 0.8},
    {"chunk_id": 3, "section_path": "政策>退货", "question": "q3", "answer": "a3", "score": 0.7},
]


def test_build_evidence_block_interleaves_and_captures_citations():
    block, items = build_evidence_block(_FAQS)
    # 交错序:3 条 → [1,3,2](最优在首尾);块内出现顺序按交错,编号保持原序号
    pos = [block.index("[1]"), block.index("[3]"), block.index("[2]")]
    assert pos == sorted(pos)  # 块中 [1] 先于 [3] 先于 [2] 出现 → 1,3,2
    assert "(售后>运费)" in block and "(政策>退货)" in block
    # citations:n 与 faqs 原序一一对应,字段为拍板 8 口径(无 source_id)
    assert [it["n"] for it in items] == [1, 2, 3]
    assert items[1] == {"n": 2, "chunk_id": 2, "section_path": "售后>退款", "question": "q2", "answer": "a2"}


def test_citations_self_consistent_with_block():
    """Review Focus 3(后端侧):items 的每个 n 都能在证据块中找到对应角标——不自洽即前端必越界。"""
    block, items = build_evidence_block(_FAQS)
    assert all(f"[{it['n']}]" in block for it in items)


def test_build_evidence_block_single_and_ten():
    one_block, one_items = build_evidence_block(_FAQS[:1])
    assert one_block.index("[1]") >= 0 and [it["n"] for it in one_items] == [1]
    ten = [dict(f, chunk_id=i + 1, section_path=f"p{i}") for i, f in enumerate((_FAQS * 4)[:10])]
    ten_block, ten_items = build_evidence_block(ten)
    # 10 条交错序 = 1,3,5,7,9,10,8,6,4,2
    pos = [ten_block.index(f"[{n}]") for n in (1, 3, 5, 7, 9, 10, 8, 6, 4, 2)]
    assert pos == sorted(pos)
    assert [it["n"] for it in ten_items] == list(range(1, 11))


def test_judge_usefulness_false_when_insufficient():
    from app.schemas.self_check import SelfCheck

    class _Stub:
        def invoke(self, msgs):
            return SelfCheck(useful=False, reason="证据中没有到账时间")

    ok, reason = judge_usefulness("退款多久到账?", "24小时内到账。", "证据块", llm=_Stub())
    assert ok is False and reason == "证据中没有到账时间"


def test_judge_usefulness_defaults_true_on_error():
    class _Boom:
        def invoke(self, msgs):
            raise RuntimeError("llm down")

    ok, reason = judge_usefulness("q", "a", "ev", llm=_Boom())
    assert ok is True and reason == ""  # 宁漏不误,不落池不拒答


def test_refuse_path_persists_low_confidence_row():
    add_low_confidence_question("你们公司注册地址在哪", "证据不足", conversation_id=None)
    with SessionLocal() as s:
        row = s.query(LowConfidenceQuestion).one()
        assert row.raw_question == "你们公司注册地址在哪"
        assert row.source == "self_check"
        assert row.reason == "证据不足"


def test_pool_entry_survives_db_error(monkeypatch):
    """落池失败(DB 故障)不抛——对话链路不因落池失败而断。"""

    def boom(*a, **k):
        raise RuntimeError("db down")

    import app.db.pool as pool

    monkeypatch.setattr(pool, "SessionLocal", boom)
    add_low_confidence_question("q", "r")  # 不抛即过


def test_system_prompt_has_negative_knowledge():
    """System Prompt 列明禁止承诺的负面知识(spec 需求 5)。"""
    from app.prompts.system import get_system_message

    content = get_system_message().content
    assert "到账时间" in content
    assert "不承诺" in content or "不得承诺" in content
