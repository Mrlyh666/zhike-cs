"""rerank 客户端测试:httpx.MockTransport 桩,不出网。约定与 embedding 一致(瞬时失败重试 1 次)。"""
import httpx  # noqa: E402
import pytest  # noqa: E402

import app.knowledge.reranker as rr  # noqa: E402
from app.knowledge.reranker import RerankUnavailable, rerank  # noqa: E402


def _stub_client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler), timeout=5)


def test_rerank_orders_and_maps_index(monkeypatch):
    monkeypatch.setenv("SILICONFLOW_API_KEY", "k-test")

    def handler(request: httpx.Request) -> httpx.Response:
        payload = request.read()
        assert b"BAAI/bge-reranker-v2-m3" in payload
        return httpx.Response(
            200,
            json={
                "results": [
                    {"index": 2, "relevance_score": 0.91},
                    {"index": 0, "relevance_score": 0.30},
                    {"index": 1, "relevance_score": 0.05},
                ]
            },
        )

    out = rerank(
        "邮费是多少",
        ["无关甲", "无关乙", "满 99 免邮"],
        top_n=3,
        client=_stub_client(handler),
    )
    assert out == [
        {"index": 2, "score": 0.91},
        {"index": 0, "score": 0.30},
        {"index": 1, "score": 0.05},
    ]


def test_rerank_respects_top_n(monkeypatch):
    monkeypatch.setenv("SILICONFLOW_API_KEY", "k-test")

    def handler(request: httpx.Request) -> httpx.Response:
        assert b'"top_n":1' in request.read()
        return httpx.Response(200, json={"results": [{"index": 1, "relevance_score": 0.8}]})

    out = rerank("q", ["a", "b"], top_n=1, client=_stub_client(handler))
    assert out == [{"index": 1, "score": 0.8}]


def test_rerank_unavailable_when_no_key(monkeypatch):
    monkeypatch.setenv("SILICONFLOW_API_KEY", "")
    with pytest.raises(RerankUnavailable, match="嵌入服务未配置|未配置"):
        rerank("q", ["a"], top_n=1)


def test_rerank_retries_once_on_5xx_then_raises(monkeypatch):
    monkeypatch.setenv("SILICONFLOW_API_KEY", "k-test")
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(502, text="bad gateway")

    with pytest.raises(Exception, match="502"):
        rerank("q", ["a"], top_n=1, client=_stub_client(handler))
    assert calls["n"] == 2  # 瞬时失败重试 1 次,共 2 次请求


def test_rerank_4xx_raises_immediately(monkeypatch):
    monkeypatch.setenv("SILICONFLOW_API_KEY", "k-test")
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(401, text="unauthorized")

    with pytest.raises(Exception, match="401"):
        rerank("q", ["a"], top_n=1, client=_stub_client(handler))
    assert calls["n"] == 1  # 不可重试,立即抛


def test_module_uses_settings_rerank_model(monkeypatch):
    """model 名读 Settings().rerank_model,可被 .env 覆盖(唯一新增配置项)。"""
    from app.core.config import Settings

    assert Settings().rerank_model == "BAAI/bge-reranker-v2-m3"
    assert hasattr(rr, "RERANK_URL")
