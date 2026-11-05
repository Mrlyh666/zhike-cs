# Ch08 T2: jsonschema 参数校验(拦截包成回灌 JSON)

import pytest

from app.tools.validate import validate_tool_args, schema_of

from pydantic import BaseModel, Field


class _QueryOrderArgs(BaseModel):
    """测试桩工具的入参模型(order_id 必填字符串)。"""

    order_id: str = Field(..., description="订单号")


def _tool() -> object:
    from langchain_core.tools import StructuredTool

    return StructuredTool.from_function(
        func=lambda **kw: "ok", name="query_order", description="订单查询工具",
        args_schema=_QueryOrderArgs,
    )


def test_valid_args_returns_none():
    assert validate_tool_args(_tool(), {"order_id": "2026102888"}) is None


def test_missing_required_returns_error_json():
    out = validate_tool_args(_tool(), {})
    assert out is not None and "tool_error" in out and "order_id" in out


def test_wrong_type_returns_error_json():
    out = validate_tool_args(_tool(), {"order_id": 12345})
    assert out is not None and "tool_error" in out


def test_schema_of_extracts_json_schema():
    s = schema_of(_tool())
    assert "order_id" in s.get("properties", {})
