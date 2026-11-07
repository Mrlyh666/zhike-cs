"""Ch05 T4:知识检索 + 置信度闸(knowledge 出口)。"""
import pytest
from langchain_core.messages import AIMessage, AIMessageChunk
from langgraph.checkpoint.memory import InMemorySaver

from app.agent.nodes import gate_passes


def test_gate_empty_evidence_fails():
    assert gate_passes([], None, 0.55) is False


def test_gate_below_threshold_fails():
    assert gate_passes([{"score": 0.40}], 0.40, 0.55) is False


def test_gate_at_threshold_passes():
    assert gate_passes([{"score": 0.55}], 0.55, 0.55) is True


def test_gate_above_threshold_passes():
    assert gate_passes([{"score": 0.91}], 0.91, 0.55) is True


class _StubLLM:
    """intent 节点 ainvoke + T5 后 agent 节点 astream 双兼容(Ruling T4)。"""

    def __init__(self, intent_json):
        self._intent = intent_json

    async def ainvoke(self, messages, **kw):
        return AIMessage(content=self._intent)

    def bind_tools(self, tools, **kw):
        return self

    async def astream(self, messages, **kw):
        yield AIMessageChunk(content="根据证据回答")


@pytest.mark.asyncio
async def test_weak_evidence_fallback_no_citations_with_handoff(monkeypatch):
    """Review Focus 4:弱证据 → 兜底话术+handoff、不发 citations、问题入池。"""
    import app.agent.nodes as nodes
    monkeypatch.setattr(nodes, "get_llm",
                        lambda: _StubLLM('{"intent": "商品咨询", "confidence": 0.9}'))
    monkeypatch.setattr(nodes, "hybrid_search", lambda q, **k: [
        {"chunk_id": 1, "id": 1, "score": 0.40, "question": "q", "answer": "a",
         "category": "c", "content_type": "faq", "section_path": "s"}])
    pooled = []
    monkeypatch.setattr(nodes, "add_low_confidence_question",
                        lambda q, r, *a, **kw: pooled.append((q, r)))
    from app.agent.workflow import build_workflow
    g = build_workflow(checkpointer=InMemorySaver())
    frames = []
    async for part in g.astream({"raw_message": "政策问题", "conversation_id": 7,
                                 "resolved_query": "政策问题"},
                                {"configurable": {"thread_id": "g1"}},
                                stream_mode="custom"):
        frames.append(part)
    assert any(f.get("type") == "citations" for f in frames) is False
    hf = [f for f in frames if f.get("type") == "handoff"]
    assert hf and hf[0]["options"] == ["human"]
    assert pooled == [("政策问题", "证据不足")]  # 弱证据入池
    final = [f for f in frames if f.get("type") == "content" and "转人工" in f["text"]]
    assert final  # 兜底话术走 content 帧(帧协议无 done 帧,[DONE] 是 SSE 收尾)


@pytest.mark.asyncio
async def test_strong_evidence_passes_with_citations(monkeypatch):
    """过闸路径:citations 帧由 gate 节点在判定通过后发出(C13 裁决)。"""
    import app.agent.nodes as nodes
    monkeypatch.setattr(nodes, "get_llm",
                        lambda: _StubLLM('{"intent": "商品咨询", "confidence": 0.9}'))
    monkeypatch.setattr(nodes, "hybrid_search", lambda q, **k: [
        {"chunk_id": 11, "id": 11, "score": 0.91, "question": "退货政策?",
         "answer": "7 天无理由。", "category": "售后",
         "content_type": "faq", "section_path": "售后>退货"}])
    from app.agent.workflow import build_workflow
    g = build_workflow(checkpointer=InMemorySaver())
    frames = []
    async for part in g.astream({"raw_message": "退货政策", "conversation_id": None},
                                {"configurable": {"thread_id": "g2"}},
                                stream_mode="custom"):
        frames.append(part)
    cites = [f for f in frames if f.get("type") == "citations"]
    assert cites and cites[0]["items"][0]["chunk_id"] == 11
    assert not any(f.get("type") == "handoff" for f in frames)


@pytest.mark.asyncio
async def test_rrf_degraded_score_not_used_for_gate(monkeypatch):
    """I3 修复复现:rerank 降级返 RRF 分(人为拉高 0.9)→ 按检索不可用处理,
    不拿 RRF 分撞 kb_min_score 过闸(当前实现直接 max 撞阈值 → RED)。"""
    import app.agent.nodes as nodes
    monkeypatch.setattr(nodes, "get_llm",
                        lambda: _StubLLM('{"intent": "商品咨询", "confidence": 0.9}'))
    monkeypatch.setattr(nodes, "hybrid_search", lambda q, **k: [
        {"chunk_id": 1, "id": 1, "score": 0.9, "score_is_rrf": True,
         "question": "q", "answer": "a", "category": "c",
         "content_type": "faq", "section_path": "s"}])
    pooled = []
    monkeypatch.setattr(nodes, "add_low_confidence_question",
                        lambda q, r, *a, **kw: pooled.append((q, r)))
    from app.agent.workflow import build_workflow
    g = build_workflow(checkpointer=InMemorySaver())
    frames = []
    async for part in g.astream({"raw_message": "退货政策", "conversation_id": None},
                                {"configurable": {"thread_id": "g3"}},
                                stream_mode="custom"):
        frames.append(part)
    assert not any(f.get("type") == "citations" for f in frames)
    assert pooled == [("退货政策", "证据不足")]  # RRF 降级按弱证据走兜底+入池
