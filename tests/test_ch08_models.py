# Ch08 T0: ToolAuditLog 模型 + DDL + State 字段

import pytest


def test_tool_audit_log_table_exists():
    from app.db.models import ToolAuditLog
    assert ToolAuditLog.__tablename__ == "tool_audit_logs"
    cols = {c.name for c in ToolAuditLog.__table__.columns}
    assert {"id", "conversation_id", "turn", "tool_name",
            "status", "reason", "payload", "created_at"} <= cols


def test_state_has_guardrail_fields():
    from app.agent.state import AgentState
    annotations = AgentState.__annotations__
    assert "resume_ticket" in annotations   # 建单确认流恢复锚
    assert "ticket_preview" in annotations  # 建单预览(卡片挂载)
