"""Task 5: 售后结构化输出(AfterSales + /extract,验收 3,Review Focus 4)。"""
from fastapi.testclient import TestClient

from app.schemas.after_sales import AfterSales, RequestType


class FakeStructured:
    def __init__(self, result: AfterSales):
        self._result = result

    def invoke(self, text):
        return self._result


class FakeLLM:
    def __init__(self, result: AfterSales):
        self._result = result

    def with_structured_output(self, schema):
        assert schema is AfterSales  # 端点必须用我们的 schema
        return FakeStructured(self._result)


def _client(monkeypatch, result: AfterSales):
    monkeypatch.setattr("app.api.chat.get_llm", lambda: FakeLLM(result))
    from app.main import app

    return TestClient(app)


def test_after_sales_model():
    m = AfterSales(order_id=None, request_type=RequestType.OTHER, expected_solution=None)
    assert m.order_id is None and m.request_type == "其他"


def test_extract_endpoint(monkeypatch):
    result = AfterSales(order_id="DD1", request_type=RequestType.QUALITY, expected_solution="退款")
    body = _client(monkeypatch, result).post(
        "/extract", json={"text": "订单DD1 屏幕碎了 想退款"}
    ).json()
    assert body == {"order_id": "DD1", "request_type": "质量问题", "expected_solution": "退款"}


def test_extract_no_order_id(monkeypatch):  # Review Focus 4:无订单号 → null,不编造
    result = AfterSales(order_id=None, request_type=RequestType.OTHER, expected_solution="转人工")
    body = _client(monkeypatch, result).post(
        "/extract", json={"text": "东西坏了没人理"}
    ).json()
    assert body["order_id"] is None
