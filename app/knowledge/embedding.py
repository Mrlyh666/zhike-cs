"""嵌入客户端:SiliconFlow OpenAI 兼容接口的 BGE-M3(1024 维,spec 拍板 2)。

- 未配置 SILICONFLOW_API_KEY → 抛 EmbeddingUnavailable("嵌入服务未配置"),调用方转错误路径;
- 输入先清洗(去控制字符/零宽字符),清洗后为空抛 EmbeddingUnavailable;
- 批量调用,返回与输入同序的向量,逐条校验维度 == embed_dim;
- 瞬时失败(429 限流 / 5xx / 网络错误)重试 1 次后仍失败则抛;其余 4xx(401/400 等)立即抛错(不可重试);
- 错误信息只含状态码与响应体摘要,永不包含 API key。
"""
import re

import httpx

from app.core.config import Settings

EMBEDDINGS_URL = "https://api.siliconflow.cn/v1/embeddings"
_TIMEOUT_SECONDS = 30.0
# LLM 改写输出可能携带控制字符/零宽字符,原样送嵌入接口会被 400 拒收(code 20015,
# 2026-12-24 排障实测);\t\n\r 之外的控制字符与零宽字符一律剔除(\t\n\r 文档正文合法保留)
_BAD_EMBED_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f­-⁯​-‏  ﻿]")


class EmbeddingUnavailable(RuntimeError):
    """嵌入服务未配置(API key 缺失),调用方按降级契约转错误路径。"""


def embed_texts(texts: list[str], *, client: httpx.Client | None = None) -> list[list[float]]:
    """批量嵌入:POST SiliconFlow /v1/embeddings,返回与输入同序的向量列表。

    入参非空校验;未配置 key 抛 EmbeddingUnavailable;
    瞬时失败(429/5xx/网络)重试 1 次、其余 4xx 立即抛;返回条数或维度不符抛 ValueError。
    client 可注入(测试用 httpx.MockTransport 桩,不出网)。
    """
    if not texts:
        raise ValueError("texts 不能为空")
    s = Settings()
    if not s.siliconflow_api_key:
        raise EmbeddingUnavailable("嵌入服务未配置")

    cleaned = [_sanitize(t) for t in texts]
    if any(not t for t in cleaned):
        raise EmbeddingUnavailable("嵌入输入清洗后为空")
    payload = {"model": s.embed_model, "input": cleaned, "encoding_format": "float"}
    headers = {"Authorization": f"Bearer {s.siliconflow_api_key}"}
    own_client = client is None
    http = client or httpx.Client(timeout=_TIMEOUT_SECONDS)
    try:
        response = _post_with_retry(http, headers, payload)
    finally:
        if own_client:
            http.close()
    return _parse(response, expected=len(texts), expected_dim=s.embed_dim)


def embed_query(text: str, *, client: httpx.Client | None = None) -> list[float]:
    """单条嵌入:embed_texts 的便捷封装。BGE-M3 无 query/document 前缀区分,统一按 document 编码。"""
    return embed_texts([text], client=client)[0]


def _sanitize(text: str) -> str:
    """剔除嵌入接口拒收的不可见字符;清洗后为空由 embed_texts 抛 EmbeddingUnavailable 走降级。"""
    return _BAD_EMBED_CHARS.sub("", text or "").strip()


def _post_with_retry(http: httpx.Client, headers: dict, payload: dict) -> httpx.Response:
    """最多 2 次请求:429/5xx/网络错误重试 1 次,其余 4xx 立即抛出,成功直接返回。"""
    last_error: Exception | None = None
    for _ in range(2):
        try:
            response = http.post(EMBEDDINGS_URL, headers=headers, json=payload)
        except httpx.TransportError as exc:
            last_error = exc
            continue
        # 429(限流)与 5xx 同属瞬时失败,重试 1 次;其余 4xx(401/400 等)不可重试,立即抛
        if response.status_code >= 500 or response.status_code == 429:
            last_error = RuntimeError(f"嵌入接口 {response.status_code}: {response.text[:200]}")
            continue
        if response.status_code >= 400:
            raise RuntimeError(f"嵌入接口 {response.status_code}: {response.text[:200]}")
        return response
    raise RuntimeError(f"嵌入接口重试后仍失败: {last_error}")


def _parse(response: httpx.Response, expected: int, expected_dim: int) -> list[list[float]]:
    """解析 OpenAI 兼容响应:按 index 排回输入顺序,校验条数与维度。"""
    data = response.json().get("data") or []
    if len(data) != expected:
        raise ValueError(f"嵌入返回条数 {len(data)} 与入参 {expected} 不一致")
    vectors = [item["embedding"] for item in sorted(data, key=lambda x: x.get("index", 0))]
    for vec in vectors:
        if len(vec) != expected_dim:
            raise ValueError(f"嵌入维度 {len(vec)} 与期望 {expected_dim} 不一致")
    return vectors
