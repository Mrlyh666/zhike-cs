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
