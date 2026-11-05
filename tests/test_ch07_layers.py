# Ch07 T1: 建表 DDL + State 字段 + ConversationSummary 模型
# Ch07 T2: 预算降级判定(层1超预算挪锚点,层2超预算触发摘要)

import pytest


def test_message_has_summary_column():
    from app.db.models import Message
    cols = {c.name for c in Message.__table__.columns}
    assert "summary" in cols, "messages 表缺少 summary 列"


def test_conversation_summary_table_exists():
    from app.db.models import ConversationSummary
    assert ConversationSummary.__tablename__ == "conversation_summaries"
    cols = {c.name for c in ConversationSummary.__table__.columns}
    assert {"id", "conversation_id", "layer1_from_msg_id",
            "summary_upto_msg_id", "summary", "created_at", "seq"} <= cols


def test_state_has_context_fields():
    from app.agent.state import AgentState
    annotations = AgentState.__annotations__
    assert "summary" in annotations
    assert "summary_upto" in annotations
    assert "layer1_from" in annotations


def test_compute_layer_trim_under_budget():
    """层1 没超预算 → 不需要挪锚点。"""
    from app.context.budget_trim import compute_layer_trim
    assert compute_layer_trim(1000, 2000) == 0


def test_compute_layer_trim_over_budget():
    """层1 超预算 → 返回需挪锚点的 token 量。"""
    from app.context.budget_trim import compute_layer_trim
    assert compute_layer_trim(3000, 2000) == 1000


def test_trim_layer1_moves_anchor_not_data():
    """挪锚点:layer1_from 前移,不搬数据、不动 summary_upto。"""
    from app.context.budget_trim import trim_layer1

    state = {
        "layer1_from": 100,
        "summary_upto": 50,
        "messages": [
            {"id": 101, "role": "user", "content": "x"},
            {"id": 102, "role": "assistant", "content": "y"},
        ],
    }
    # 层1 两条各 500 token,预算 1000 → 超 500,挪 1 条
    trimmed = trim_layer1(state, 500, lambda m: 500)
    assert trimmed["layer1_from"] == 101  # 锚点前移到 101,层1 只剩 1 条
    assert trimmed["summary_upto"] == 50  # 摘要边界不动
    # 消息数据本身没被改动(降级只挪 id、不搬数据)
    assert state["messages"][0]["id"] == 101


def test_trim_layer1_no_change_when_zero():
    """trim_tokens=0 → 原样返回。"""
    from app.context.budget_trim import trim_layer1

    state = {"layer1_from": 100, "summary_upto": 50, "messages": []}
    assert trim_layer1(state, 0, lambda m: 1) == state


def test_layer2_trigger_summary_over_budget():
    """层2 超预算 → 触发摘要判定返回 True。"""
    from app.context.budget_trim import should_trigger_summary
    assert should_trigger_summary(2000, 1500) is True
    assert should_trigger_summary(1000, 1500) is False
