"""Task 2: SiliconFlow BGE-M3 嵌入客户端——批量/单条、key 校验、重试与错误路径。

全部用 httpx.MockTransport 桩,不出网;配置经环境变量注入(Settings 每次现读)。
"""
import json

import httpx
import pytest

from app.knowledge.embedding import (
    EMBEDDINGS_URL,
    EmbeddingUnavailable,
    embed_query,
    embed_texts,
)

DIM = 1024


def _vector(dim: int, seed: int) -> list[float]:
    """构造可区分的确定性向量:第 seed 条向量的值带 seed 偏移。"""
    return [(seed * 1000 + i) * 0.001 for i in range(dim)]


def _ok_payload(n: int, dim: int = DIM) -> dict:
    """OpenAI 兼容 embeddings 成功响应。"""
    return {
        "object": "list",
        "data": [{"object": "embedding", "index": i, "embedding": _vector(dim, seed=i + 1)} for i in range(n)],
        "model": "BAAI/bge-m3",
        "usage": {"prompt_tokens": 0, "total_tokens": 0},
    }


def _client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    """显式注入嵌入配置,隔离 .env 影响。"""
    monkeypatch.setenv("SILICONFLOW_API_KEY", "sk-test-key")
    monkeypatch.setenv("EMBED_MODEL", "BAAI/bge-m3")
    monkeypatch.setenv("EMBED_DIM", "1024")


def test_embed_texts_batch(monkeypatch):
    """正常批量:请求体/鉴权正确,返回与输入同序、维度一致。"""
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["payload"] = json.loads(request.content)
        return httpx.Response(200, json=_ok_payload(2))

    vectors = embed_texts(["你好", "world"], client=_client(handler))

    assert captured["url"] == EMBEDDINGS_URL
    assert captured["auth"] == "Bearer sk-test-key"
    assert captured["payload"] == {"model": "BAAI/bge-m3", "input": ["你好", "world"], "encoding_format": "float"}
    assert len(vectors) == 2
    assert all(len(v) == DIM for v in vectors)
    assert vectors[0][0] == 1.0  # seed=1 → (1*1000+0)*0.001
    assert vectors[1][0] == 2.0  # 顺序与输入一致
    assert vectors[0] != vectors[1]


def test_embed_texts_reorders_by_index(monkeypatch):
    """data 乱序时按 index 排回输入顺序。"""

    def handler(request: httpx.Request) -> httpx.Response:
        payload = _ok_payload(2)
        payload["data"] = [payload["data"][1], payload["data"][0]]
        payload["data"][0]["index"] = 1
        payload["data"][1]["index"] = 0
        return httpx.Response(200, json=payload)

    vectors = embed_texts(["a", "b"], client=_client(handler))
    assert vectors[0][0] == 1.0
    assert vectors[1][0] == 2.0


def test_embed_texts_empty_raises(monkeypatch):
    """空输入直接 ValueError,不发请求。"""

    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("不应发请求")

    with pytest.raises(ValueError):
        embed_texts([], client=_client(handler))


def test_no_key_raises_unavailable(monkeypatch):
    """key 未配置 → EmbeddingUnavailable("嵌入服务未配置"),且报错不含 key。"""
    monkeypatch.setenv("SILICONFLOW_API_KEY", "")
    with pytest.raises(EmbeddingUnavailable, match="嵌入服务未配置"):
        embed_texts(["x"], client=_client(lambda r: httpx.Response(200, json=_ok_payload(1))))


def test_5xx_retry_then_success(monkeypatch):
    """首次 500 → 重试一次成功,共请求 2 次。"""
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(500, text="internal error")
        return httpx.Response(200, json=_ok_payload(1))

    vectors = embed_texts(["x"], client=_client(handler))
    assert len(calls) == 2
    assert len(vectors) == 1 and len(vectors[0]) == DIM


def test_persistent_5xx_raises(monkeypatch):
    """持续 5xx → 重试 1 次后(共 2 次)抛错。"""
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(503, text="unavailable")

    with pytest.raises(RuntimeError):
        embed_texts(["x"], client=_client(handler))
    assert len(calls) == 2


def test_network_error_retry(monkeypatch):
    """网络瞬时故障(连接失败)同样重试 1 次后成功。"""
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) == 1:
            raise httpx.ConnectError("connection refused")
        return httpx.Response(200, json=_ok_payload(1))

    vectors = embed_texts(["x"], client=_client(handler))
    assert len(calls) == 2
    assert len(vectors[0]) == DIM


def test_4xx_raises_immediately(monkeypatch):
    """4xx(鉴权/坏请求)不可重试,首次即抛,共请求 1 次。"""
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(401, text="invalid api key")

    with pytest.raises(RuntimeError, match="401"):
        embed_texts(["x"], client=_client(handler))
    assert len(calls) == 1


def test_429_retry_then_success(monkeypatch):
    """429(限流)属瞬时失败:首次 429 → 重试一次成功,共请求 2 次。"""
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(429, text="rate limited")
        return httpx.Response(200, json=_ok_payload(1))

    vectors = embed_texts(["x"], client=_client(handler))
    assert len(calls) == 2
    assert len(vectors) == 1 and len(vectors[0]) == DIM


def test_persistent_429_raises(monkeypatch):
    """持续 429 → 重试 1 次后(共 2 次)抛错。"""
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(429, text="rate limited")

    with pytest.raises(RuntimeError, match="429"):
        embed_texts(["x"], client=_client(handler))
    assert len(calls) == 2


def test_dimension_mismatch_raises(monkeypatch):
    """返回维度 != embed_dim → ValueError,报错不含 key。"""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_ok_payload(1, dim=768))

    with pytest.raises(ValueError, match="维度"):
        embed_texts(["x"], client=_client(handler))


def test_embed_query_single(monkeypatch):
    """单条便捷封装:以单元素列表发请求,返回单向量。"""
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["payload"] = json.loads(request.content)
        return httpx.Response(200, json=_ok_payload(1))

    vec = embed_query("邮费是多少", client=_client(handler))
    assert captured["payload"]["input"] == ["邮费是多少"]
    assert len(vec) == DIM
    assert vec[0] == 1.0
