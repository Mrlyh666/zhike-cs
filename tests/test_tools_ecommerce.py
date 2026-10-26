"""Task 3: 随机数据工具(query_order / query_product / query_logistics)。"""

import json

from app.tools.ecommerce import query_logistics, query_order, query_product


def test_query_order_invoke_returns_json_str():
    out = query_order.invoke({"order_id": "2001"})
    assert isinstance(out, str)
    data = json.loads(out)
    assert "order_id" in data
    assert "status" in data


def test_query_order_fixed_demo_order():
    out = query_order.invoke({"order_id": "1001"})
    data = json.loads(out)
    assert data["order_id"] == "1001"
    assert data["status"] == "已发货"


def test_query_product_invoke_returns_json_str():
    out = query_product.invoke({"keyword": "猫粮"})
    assert isinstance(out, str)
    data = json.loads(out)
    assert isinstance(data.get("products"), list)
    assert len(data["products"]) > 0


def test_query_logistics_invoke_returns_json_str():
    out = query_logistics.invoke({"order_id": "3001"})
    assert isinstance(out, str)
    data = json.loads(out)
    assert "company" in data
    traces = data.get("traces")
    assert isinstance(traces, list)
    assert len(traces) == 2


def test_tool_names():
    assert query_order.name == "query_order"
    assert query_product.name == "query_product"
    assert query_logistics.name == "query_logistics"


def test_args_schema_required_fields():
    assert "order_id" in query_order.args_schema.model_fields
    assert query_order.args_schema.model_fields["order_id"].is_required()
    assert "keyword" in query_product.args_schema.model_fields
    assert query_product.args_schema.model_fields["keyword"].is_required()
    assert "order_id" in query_logistics.args_schema.model_fields
    assert query_logistics.args_schema.model_fields["order_id"].is_required()
