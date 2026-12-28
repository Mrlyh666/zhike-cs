# T4: order_inject 节点(订单获取 + 正则提取 + 选择器)

import json

from app.agent.nodes import extract_order_id


def test_extract_order_id_plain():
    assert extract_order_id("冻干鸡肉粒 1001 能退吗") == "1001"
    assert extract_order_id("订单 SO20261001001 退款") == "SO20261001001"


def test_extract_order_id_not_price_year_quantity():
    # 撞价格/年份/数量语境不得提取
    assert extract_order_id("59元能退吗") is None
    assert extract_order_id("2025年买的能退吗") is None
    assert extract_order_id("买了2包能退吗") is None
    assert extract_order_id("这个能退吗") is None


def test_query_recent_orders_returns_three_with_1001():
    from app.tools.ecommerce import query_recent_orders
    orders = query_recent_orders()
    assert len(orders) == 3
    assert orders[0]["order_id"] == "1001"
    assert all("order_id" in o and "product" in o for o in orders)


# ── T4 Step 5: order_inject_node 节点级 ────────────────────────────────
import pytest
from langchain_core.messages import AIMessage, HumanMessage


@pytest.mark.asyncio
async def test_order_inject_resume_with_order_node_level():
    from app.agent.nodes import order_inject_node
    out = await order_inject_node({
        "raw_message": "已选择订单 1001",
        "resume_intent": "refund", "resume_order": "1001",
        "resume_query": "冻干鸡肉粒 1001 能不能退",
    })
    assert out["route"] == "refund"
    assert out["intent"] == "退款退货"
    assert out["resolved_query"] == "冻干鸡肉粒 1001 能不能退"
    assert out["refund_order"]["order_id"] == "1001"
    assert out["needs_order_select"] is False
    assert out["trace"][0]["payload"]["mode"] == "resume"


@pytest.mark.asyncio
async def test_order_inject_extract_from_query_node_level():
    from app.agent.nodes import order_inject_node
    out = await order_inject_node({
        "raw_message": "冻干鸡肉粒 1001 能退吗",
        "resolved_query": "冻干鸡肉粒 1001 能退吗",
    })
    assert out["refund_order"]["order_id"] == "1001"
    assert out["needs_order_select"] is False
    assert out["trace"][0]["payload"]["mode"] == "extracted"


@pytest.mark.asyncio
async def test_order_inject_missing_order_emits_selector():
    """缺订单号:needs_order_select + 引导话术 + response_messages(节点级)。
    帧内容断言在 T6 接线后的 astream 用例。"""
    from app.agent.nodes import order_inject_node
    out = await order_inject_node({
        "raw_message": "这个能退吗",
        "resolved_query": "这个能退吗",
    })
    assert out["needs_order_select"] is True
    assert out["refund_order"] is None
    assert out["agent_text"] == "请选择要退款的订单"
    assert [m.content for m in out["response_messages"]] == ["这个能退吗", "请选择要退款的订单"]
    assert out["trace"][0]["payload"]["mode"] == "selector"


# ── T5: policy_search(扩写 + 多查询检索 + 去重合并)────────────────────
from app.agent.nodes import merge_hits, parse_expand_response


def test_merge_hits_dedup_by_chunk_id_preserves_order():
    a = [{"chunk_id": 1, "id": 1, "score": 0.9}, {"chunk_id": 2, "id": 2, "score": 0.8}]
    b = [{"chunk_id": 1, "id": 1, "score": 0.85}, {"chunk_id": 3, "id": 3, "score": 0.7}]
    merged = merge_hits([a, b])
    assert [h["chunk_id"] for h in merged] == [1, 2, 3]  # 重复保首次位置


def test_merge_hits_fallback_id_when_no_chunk_id():
    a = [{"id": 10, "score": 0.5}]
    b = [{"id": 10, "score": 0.6}, {"id": 11, "score": 0.4}]
    merged = merge_hits([a, b])
    assert [h["id"] for h in merged] == [10, 11]


def test_parse_expand_response():
    assert parse_expand_response('{"queries": ["a", "b"]}') == ["a", "b"]
    assert parse_expand_response('```json\n{"queries": ["a"]}\n```') == ["a"]
    assert parse_expand_response("不是JSON") is None
    assert parse_expand_response('{"queries": []}') is None
    assert len(parse_expand_response('{"queries": ["a","b","c","d"]}')) == 3  # 截断


@pytest.mark.asyncio
async def test_policy_search_expand_and_merge(monkeypatch):
    from app.agent import nodes
    from langchain_core.messages import AIMessage

    class _ExpandLLM:
        async def ainvoke(self, messages, **kw):
            return AIMessage(content='{"queries": ["订单1001退款政策", "订单1001退款条件 时效"]}')

    def _fake_search(q, **k):
        if q == "订单1001退款政策":
            return [{"chunk_id": 11, "id": 11, "score": 0.9, "question": "q1", "answer": "a1"}]
        return [{"chunk_id": 11, "id": 11, "score": 0.85, "question": "q1", "answer": "a1"},
                {"chunk_id": 22, "id": 22, "score": 0.8, "question": "q2", "answer": "a2"}]

    monkeypatch.setattr(nodes, "get_llm", lambda: _ExpandLLM())
    monkeypatch.setattr(nodes, "hybrid_search", _fake_search)

    from app.agent.nodes import policy_search_node
    out = await policy_search_node({
        "resolved_query": "订单 1001 能不能退", "intent": "退款退货",
    })
    assert [h["chunk_id"] for h in out["refund_policy"]] == [11, 22]
    assert out["expansion_queries"] == ["订单1001退款政策", "订单1001退款条件 时效"]
    assert out["trace"][0]["payload"]["merged"] == 2


@pytest.mark.asyncio
async def test_policy_search_llm_failure_single_query(monkeypatch):
    from app.agent import nodes
    from app.agent.nodes import policy_search_node

    class _BrokenLLM:
        async def ainvoke(self, messages, **kw):
            raise RuntimeError("扩写端点炸")

    monkeypatch.setattr(nodes, "get_llm", lambda: _BrokenLLM())
    monkeypatch.setattr(nodes, "hybrid_search", lambda q, **k: [])

    out = await policy_search_node({
        "resolved_query": "订单 1001 能不能退", "intent": "退款退货",
    })
    # 单查询降级 + 空结果原样继续(不抛)
    assert out["refund_policy"] == []
    assert out["expansion_queries"] == ["订单 1001 能不能退"]


# ── T6: agent_refund + 图接线 + /chat resume ─────────────────────────


def test_route_next_refund_exits():
    from app.agent.workflow import route_next
    assert route_next({"route": "refund"}) == "order_inject"
    assert route_next({"route": "after_sales"}) == "order_inject"


@pytest.mark.asyncio
async def test_refund_full_chain_with_history_completion(monkeypatch):
    """验收 3:这个能退吗 → coref 补全指代 → 退款子流程拿订单和政策 → agent 判断。"""
    from app.agent import nodes
    from langchain_core.messages import AIMessage, AIMessageChunk
    from langgraph.checkpoint.memory import InMemorySaver
    from app.agent.workflow import build_workflow

    class _DualLLM:
        """双兼容桩:coref/Intent 走 ainvoke(按 system 分支),agent 走 astream。"""
        def bind_tools(self, tools, **kw):
            return self

        async def astream(self, messages, **kw):
            yield AIMessageChunk(content="这一单已发货,根据政策可以申请退货,我已为您生成退货指引。")

        async def ainvoke(self, messages, **kw):
            sys_text = str(messages[0]) if messages else ""
            if "扩写" in sys_text:
                return AIMessage(content='{"queries": ["订单1001退款政策"]}')
            if "指代" in sys_text:
                return AIMessage(content='{"resolved_query": "冻干鸡肉粒订单1001能不能退", "rewritten_query": "订单1001退款条件"}')
            return AIMessage(content='{"intent": "退款退货", "confidence": 0.95}')

    monkeypatch.setattr(nodes, "get_llm", lambda: _DualLLM())
    monkeypatch.setattr(nodes, "hybrid_search", lambda q, **k: [
        {"chunk_id": 31, "id": 31, "score": 0.88, "question": "退货政策", "answer": "已发货订单可申请退货"}])

    g = build_workflow(checkpointer=InMemorySaver())
    out = await g.ainvoke({"raw_message": "这个能退吗", "conversation_id": 100},
                          {"configurable": {"thread_id": "f1"}})
    node_names = [t["node"] for t in out["trace"]]
    assert node_names == ["coref", "intent", "route", "order_inject",
                          "policy_search", "agent_refund", "logging"]
    assert out["refund_order"]["order_id"] == "1001"
    assert out["refund_policy"] and out["refund_policy"][0]["chunk_id"] == 31
    assert "退货" in out["agent_text"]


@pytest.mark.asyncio
async def test_resume_goes_directly_to_refund_path(monkeypatch):
    """验收 4 恢复段:resume 请求直达 order_inject,不重跑 coref/intent。"""
    from app.agent import nodes
    from langchain_core.messages import AIMessageChunk
    from langgraph.checkpoint.memory import InMemorySaver
    from app.agent.workflow import build_workflow

    class _RefundAgentLLM:
        def bind_tools(self, tools, **kw):
            return self

        async def astream(self, messages, **kw):
            yield AIMessageChunk(content="可以退,已为您生成退货单。")

    monkeypatch.setattr(nodes, "get_llm", lambda: _RefundAgentLLM())
    monkeypatch.setattr(nodes, "hybrid_search", lambda q, **k: [
        {"chunk_id": 41, "id": 41, "score": 0.9, "question": "q", "answer": "a"}])

    g = build_workflow(checkpointer=InMemorySaver())
    out = await g.ainvoke({
        "raw_message": "已选择订单 1001", "conversation_id": 101,
        "resume_intent": "refund", "resume_order": "1001",
        "resume_query": "冻干鸡肉粒 1001 能不能退",
    }, {"configurable": {"thread_id": "f2"}})
    node_names = [t["node"] for t in out["trace"]]
    assert "coref" not in node_names and "intent" not in node_names
    assert node_names[0] == "order_inject"
    assert "agent_refund" in node_names
    assert out["refund_order"]["order_id"] == "1001"


@pytest.mark.asyncio
async def test_chat_order_select_frame_then_resume(monkeypatch):
    """验收 4 端到端(TestClient):缺订单号 → order_select 帧 → resume 走完子流程。"""
    from fastapi.testclient import TestClient
    from langchain_core.messages import AIMessage, AIMessageChunk

    from app.main import app

    class _DualLLM:
        def bind_tools(self, tools, **kw):
            return self

        async def astream(self, messages, **kw):
            yield AIMessageChunk(content="可以退,已为您生成退货单。")

        async def ainvoke(self, messages, **kw):
            sys_text = str(messages[0]) if messages else ""
            if "扩写" in sys_text:
                return AIMessage(content='{"queries": ["订单1001退款政策"]}')
            if "指代" in sys_text:
                return AIMessage(content='{"resolved_query": "这个能退吗", "rewritten_query": "这个能退吗"}')
            if "分类器" in sys_text:
                return AIMessage(content='{"intent": "退款退货", "confidence": 0.9}')
            raise RuntimeError("未知 ainvoke")

    monkeypatch.setattr("app.agent.nodes.get_llm", lambda: _DualLLM())
    monkeypatch.setattr("app.agent.nodes.hybrid_search", lambda q, **k: [
        {"chunk_id": 51, "id": 51, "score": 0.9, "question": "q", "answer": "a"}])

    with TestClient(app) as cl:
        r1 = cl.post("/chat", json={"session_id": "sel1", "message": "这个能退吗"})
        frames = [json.loads(l[6:]) for l in r1.text.splitlines()
                  if l.startswith("data: ") and "[DONE]" not in l]
        os_frames = [f for f in frames if f.get("type") == "order_select"]
        assert os_frames, "缺订单号必须发 order_select 帧"
        assert len(os_frames[0]["orders"]) == 3
        assert os_frames[0]["orders"][0]["order_id"] == "1001"
        r2 = cl.post("/chat", json={
            "session_id": "sel1", "message": "已选择订单 1001",
            "resume_intent": "refund", "resume_order": "1001",
            "resume_query": "这个能退吗"})
        frames2 = [json.loads(l[6:]) for l in r2.text.splitlines()
                   if l.startswith("data: ") and "[DONE]" not in l]
        assert any(f.get("type") == "content" for f in frames2)


@pytest.mark.asyncio
async def test_refund_path_emits_citations_frame(monkeypatch):
    """退款路径:agent_refund 用 refund_policy 当证据,模型照标 [n],必须发 citations 帧
    (此前只有 Agent 自调 query_faq 才发,退款答案的 [n] 在前端不可点)。"""
    from fastapi.testclient import TestClient
    from langchain_core.messages import AIMessageChunk

    from app.main import app

    class _RefundAgentLLM:
        def bind_tools(self, tools, **kw):
            return self

        async def astream(self, messages, **kw):
            yield AIMessageChunk(content="可以退,依据 [1] 已发货订单可申请退货。")

        async def ainvoke(self, messages, **kw):
            sys_text = str(messages[0]) if messages else ""
            if "扩写" in sys_text:
                return AIMessage(content='{"queries": ["订单1001退款政策"]}')
            if "指代" in sys_text:
                return AIMessage(content='{"resolved_query": "这个能退吗", "rewritten_query": "这个能退吗"}')
            if "分类器" in sys_text:
                return AIMessage(content='{"intent": "退款退货", "confidence": 0.9}')
            raise RuntimeError("未知 ainvoke")

    monkeypatch.setattr("app.agent.nodes.get_llm", lambda: _RefundAgentLLM())
    monkeypatch.setattr("app.agent.nodes.hybrid_search", lambda q, **k: [
        {"chunk_id": 61, "id": 61, "score": 0.9, "question": "退货政策", "answer": "已发货可退"}])

    with TestClient(app) as cl:
        r = cl.post("/chat", json={
            "session_id": "cite1", "message": "已选择订单 1001",
            "resume_intent": "refund", "resume_order": "1001",
            "resume_query": "冻干鸡肉粒 1001 能不能退"})
        frames = [json.loads(l[6:]) for l in r.text.splitlines()
                  if l.startswith("data: ") and "[DONE]" not in l]
    cite_frames = [f for f in frames if f.get("type") == "citations"]
    assert cite_frames, "退款路径必须发 citations 帧,否则答案里的 [n] 前端不可点"
    items = cite_frames[0]["items"]
    assert items and items[0]["chunk_id"] == 61
    assert items[0]["n"] == 1 and items[0]["section_path"] is not None
    # 帧必须先于 content(前端靠 citeItems 在流式结束后渲染角标)
    first_content = next(i for i, f in enumerate(frames) if f.get("type") == "content")
    first_cite = next(i for i, f in enumerate(frames) if f.get("type") == "citations")
    assert first_cite < first_content
