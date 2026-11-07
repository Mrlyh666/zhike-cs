# Ch09 T2: 落池函数改造(source+快照) + 置信度闸升级(evidence_confidence)

import pytest


@pytest.fixture(autouse=True)
def _tables():
    from app.db.models import Base
    from app.db.session import get_engine
    Base.metadata.create_all(bind=get_engine())
    yield
    Base.metadata.drop_all(bind=get_engine())


def _lcq_rows():
    from sqlalchemy import select
    from app.db.models import LowConfidenceQuestion
    from app.db.session import SessionLocal
    with SessionLocal() as session:
        return list(session.scalars(select(LowConfidenceQuestion)).all())


# ── 落池函数改造 ─────────────────────────────────────────────

def test_pool_source_and_snapshot_persisted():
    """source 由调用方给;快照 dict 列表落 JSON 列。"""
    from app.db.pool import add_low_confidence_question

    add_low_confidence_question(
        "为什么我的猫不吃东西", "证据不足", conversation_id=None,
        source="retrieval_low_conf",
        retrieved_chunks=[{"chunk_id": "kb-1", "score": 0.42, "content": "猫粮说明"}],
    )
    rows = _lcq_rows()
    assert len(rows) == 1
    assert rows[0].source == "retrieval_low_conf"
    assert rows[0].retrieved_chunks[0]["chunk_id"] == "kb-1"


def test_pool_snapshot_truncation():
    """Review Focus 3: 快照截断 Top5 条、每条原文 200 字。"""
    from app.db.pool import add_low_confidence_question

    chunks = [
        {"chunk_id": f"kb-{i}", "score": 0.5, "content": "长" * 500}
        for i in range(8)
    ]
    add_low_confidence_question("问题", "证据不足", source="retrieval_low_conf",
                                retrieved_chunks=chunks)
    row = _lcq_rows()[0]
    assert len(row.retrieved_chunks) == 5            # Top 5 条
    assert all(len(c["content"]) <= 200 for c in row.retrieved_chunks)


def test_pool_default_source_unchanged():
    """默认 source 仍是 self_check(ch04 契约不破)。"""
    from app.db.pool import add_low_confidence_question
    add_low_confidence_question("问题", "自评不足")
    assert _lcq_rows()[0].source == "self_check"
    assert _lcq_rows()[0].retrieved_chunks is None


# ── evidence_confidence 三信号合成 ──────────────────────────

def _ev(*scores):
    return [{"score": s, "content": "c", "chunk_id": f"kb-{s}"} for s in scores]


def test_confidence_higher_with_better_top1():
    from app.agent.nodes import compute_evidence_confidence
    assert compute_evidence_confidence(_ev(0.9, 0.8)) > compute_evidence_confidence(_ev(0.6, 0.5))


def test_confidence_higher_with_more_valid_hits():
    from app.agent.nodes import compute_evidence_confidence
    assert compute_evidence_confidence(_ev(0.9, 0.8)) > compute_evidence_confidence(_ev(0.9))


def test_confidence_gap_signal():
    """Top1-Top2 分差大 → 更确信(头部分明)。"""
    from app.agent.nodes import compute_evidence_confidence
    assert compute_evidence_confidence(_ev(0.9, 0.2)) > compute_evidence_confidence(_ev(0.9, 0.85))


def test_confidence_empty_evidence_zero():
    from app.agent.nodes import compute_evidence_confidence
    assert compute_evidence_confidence([]) == 0.0


# ── gate 拦截路径快照 ────────────────────────────────────────

def test_gate_writes_snapshot_on_block():
    """拦截 → 落池行带召回快照(尽力回捞);兜底照旧。"""
    from langgraph.checkpoint.memory import InMemorySaver

    from app.agent.workflow import build_workflow
    import app.core.llm as llm_mod
    import app.agent.nodes as nodes_mod

    class _Stub:
        def bind_tools(self, tools):
            return self

        async def ainvoke(self, messages):
            """intent_node 判定:返商品咨询走 knowledge 路由(coref 解析失败会降级透传)。"""
            import json
            from langchain_core.messages import AIMessage
            return AIMessage(content=json.dumps(
                {"intent": "商品咨询", "confidence": 0.95}))

        async def astream(self, messages):
            from langchain_core.messages import AIMessageChunk
            yield AIMessageChunk(content="")

    g = build_workflow(checkpointer=InMemorySaver())
    orig = llm_mod.get_llm
    llm_mod.get_llm = lambda: _Stub()
    nodes_mod.get_llm = lambda: _Stub()
    import json as _json

    class _GateStub(_Stub):
        async def astream(self, messages, **kw):
            from langchain_core.messages import AIMessageChunk
            self._n = getattr(self, "_n", 0) + 1
            if self._n == 1:
                yield AIMessageChunk(content=_json.dumps(
                    {"intent": "商品咨询", "confidence": 0.95}))
            else:
                yield AIMessageChunk(content="")

    try:
        import asyncio

        async def _run():
            cfg = {"configurable": {"thread_id": "t2-gate"}}
            await g.ainvoke(
                {"raw_message": "这款猫粮的成分是什么?是否有添加剂?",
                 "conversation_id": None}, cfg)

        asyncio.run(_run())
    finally:
        llm_mod.get_llm = orig

    rows = _lcq_rows()
    assert rows, "闸拦截应落池"
    assert rows[0].source == "retrieval_low_conf"
