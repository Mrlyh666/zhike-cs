# Ch07 T1: 建表 DDL + State 字段 + ConversationSummary 模型

import pytest


def test_message_has_summary_column():
    from app.db.models import Message, Base
    # Message 表加 summary 列
    cols = {c.name for c in Message.__table__.columns}
    assert "summary" in cols, "messages 表缺少 summary 列"


def test_conversation_summary_table_exists():
    from app.db.models import ConversationSummary, Base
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
