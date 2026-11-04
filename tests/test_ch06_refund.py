# T4: order_inject 节点(订单获取 + 正则提取 + 选择器)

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
