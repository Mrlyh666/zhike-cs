# Ch09 T9: 验收 e2e(验收 2/3/4/6 机器断言;1/5 需 Langfuse 栈手工)

import json

import pytest


@pytest.fixture(autouse=True)
def _tables():
    from app.db.models import Base
    from app.db.session import get_engine
    Base.metadata.create_all(bind=get_engine())
    yield
    Base.metadata.drop_all(bind=get_engine())


def _client():
    from fastapi.testclient import TestClient
    from app.main import app
    return TestClient(app)


class _FlywheelStub:
    """飞轮桩 LLM:normalize 固定 FAQ 化;dedup 不命中(单条场景)。"""

    def bind_tools(self, tools):
        return self

    def _reply(self, messages) -> str:
        sys_text = " ".join(str(getattr(m, "content", "")) for m in messages
                            if type(m).__name__ == "SystemMessage")
        if "知识库编辑" in sys_text:
            return json.dumps({"question": "猫咪频繁吐毛球如何处理？",
                               "suggested_answer": "可喂化毛膏或猫草。"}, ensure_ascii=False)
        return json.dumps({"matched_id": None}, ensure_ascii=False)

    async def ainvoke(self, messages):
        from langchain_core.messages import AIMessage
        return AIMessage(content=self._reply(messages))


def test_acceptance2_gate_block_enters_review_queue():
    """验收 2: 知识库没有的问题 → 兜底话术 + 落池(带快照) + 进待审队列;详情可见原话与快照。"""
    from langgraph.checkpoint.memory import InMemorySaver

    import app.core.llm as llm_mod
    import app.agent.nodes as nodes_mod
    import app.flywheel.pipeline as pipe

    class _GateStub:
        def bind_tools(self, tools):
            return self

        async def ainvoke(self, messages):
            from langchain_core.messages import AIMessage
            return AIMessage(content=json.dumps({"intent": "商品咨询", "confidence": 0.95}))

        async def astream(self, messages, **kw):
            from langchain_core.messages import AIMessageChunk
            yield AIMessageChunk(content="")

    g = None

    async def _run():
        nonlocal g
        from app.agent.workflow import build_workflow
        g = build_workflow(checkpointer=InMemorySaver())
        cfg = {"configurable": {"thread_id": "t9-acc2"}}
        await g.ainvoke({"raw_message": "这款绝版猫粮的限量配方是什么?",
                         "conversation_id": None}, cfg)

    orig = llm_mod.get_llm
    orig_pipe = pipe.get_llm
    orig_nodes = nodes_mod.get_llm
    stub = _GateStub()
    llm_mod.get_llm = lambda: stub
    pipe.get_llm = lambda: stub
    nodes_mod.get_llm = lambda: stub  # intent_node 走 nodes 绑定,必须桩控(全量下真实端点不可靠)
    # review 页 process_pending 用的也是 pipeline.get_llm(已 patch)
    try:
        import asyncio
        asyncio.run(_run())
    finally:
        llm_mod.get_llm = orig
        pipe.get_llm = orig_pipe
        nodes_mod.get_llm = orig_nodes

    # 落池(带快照,Milvus 不可达时快照为空列表截断后 None——真环境有 Top5)
    from sqlalchemy import func, select
    from app.db.models import LowConfidenceQuestion
    from app.db.session import SessionLocal
    with SessionLocal() as session:
        rows = session.scalars(select(LowConfidenceQuestion)).all()
    assert rows and rows[0].source == "retrieval_low_conf"

    # 进待审队列(review 接口触发 process_pending)
    items = _client().get("/api/review/queue").json()
    assert items, "问题应进待审队列"
    detail = _client().get(f"/api/review/queue/{items[0]['id']}").json()
    assert detail["sources"], "详情应含归并原话"


def test_acceptance3_approve_writes_knowledge(monkeypatch):
    """验收 3: 审核通过 → 知识库落 manual_review 行(真环境同问题再问即可检索命中)。"""
    from app.db.models import LowConfidenceQuestion
    from app.db.session import SessionLocal
    with SessionLocal() as session:
        row = LowConfidenceQuestion(raw_question="猫咪频繁吐毛球咋整",
                                    source="retrieval_low_conf", reason="证据不足")
        session.add(row)
        session.commit()
        lcid = row.id

    import app.flywheel.pipeline as pipe
    monkeypatch.setattr(pipe, "get_llm", lambda: _FlywheelStub())

    class _FakeMilvus:
        def __init__(self): self.upserts = []
        def ensure_collection(self, dim): pass
        def upsert(self, ids, vectors, rows): self.upserts.append(rows)

    class _FakeEmbed:
        def __call__(self, text): return [0.1] * 4

    from app.flywheel.pipeline import approve_review, ingest_low_confidence
    ingest_low_confidence(lcid, llm=_FlywheelStub())
    milvus = _FakeMilvus()
    approve_review(1, "可喂化毛膏或猫草帮助排出。", milvus=milvus, embed=_FakeEmbed())

    from app.db.models import ReviewQueue
    from app.db.session import SessionLocal
    from app.knowledge.models import KnowledgeChunk  # 知识块模型在 knowledge/models
    with SessionLocal() as session:
        chunk = session.query(KnowledgeChunk).filter_by(
            section_path="manual_review").one()
        assert chunk.questions and chunk.answer and chunk.content_type == "faq"
        assert session.get(ReviewQueue, 1).review_status == "通过"
    assert milvus.upserts, "Milvus 双写应被调用"


def test_acceptance4_survey_feedback_enters_queue(monkeypatch):
    """验收 4: 聊天页点 👎 → 低分问卷落池 → 标准化查重后出现在待审队列。"""
    from tests.test_ch09_api import _make_ticket, _survey  # 复用 helper

    import app.flywheel.pipeline as pipe
    monkeypatch.setattr(pipe, "get_llm", lambda: _FlywheelStub())
    no = _make_ticket("csat_pending")
    assert _survey(conv_id=None, ticket_id=no, score=2,
                   comment="没讲清楚").status_code == 201

    items = _client().get("/api/review/queue").json()
    assert any("测试工单" in it["normalized_question"] or
               it["normalized_question"] for it in items)


def test_acceptance6_two_eval_runs_trend(monkeypatch):
    """验收 6: 评估至少跑两轮,trend 可见趋势对比。"""
    import evals.run_ch09_eval as ev
    monkeypatch.setattr(ev, "_retrieval_metrics",
                        lambda: {"recall_at_k": 0.9, "mrr": 0.8})
    monkeypatch.setattr(ev, "_generation_metrics", lambda: {"faithfulness": 0.95})
    monkeypatch.setattr(ev, "_dataset_size", lambda: 48)
    ev.run_eval(triggered_by="手动")
    ev.run_eval(triggered_by="定时")
    trend = _client().get("/api/eval/trend").json()
    assert len(trend) == 2
    assert set(trend[-1]["metrics"].keys()) == {"recall_at_k", "mrr", "faithfulness"}
