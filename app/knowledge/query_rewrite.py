"""Query 改写归一(spec 拍板 4):口语模糊问法 → 标准问法 + 同义词扩展,只在检索侧做。

fail-open 契约:LLM 超时/异常/空串/拒绝回复/多行垃圾 一律回退返回原 query,绝不向上抛——
改写是检索质量的增益项,不能成为对话链路的新故障点。
输出契约:单行文本(去首尾空白与包裹引号);输入 strip 后为空直接原样返回(不调 LLM)。
"""
from __future__ import annotations

from app.core.llm import get_llm

_REWRITE_PROMPT = (
    "你是电商客服的检索查询改写器。把用户的口语化、模糊的问题改写归一成标准问法，"
    "并附上 1-3 个同义关键词（空格分隔），用于知识库检索。\n"
    "规则：\n"
    "- 只输出改写后的一行文本，不要解释、不要引号、不要分点；\n"
    "- 无法改写时只输出原问题；\n"
    "- 保留用户问题里的关键实体（型号、订单号等原样保留）。\n"
    "用户问题：{query}"
)


def rewrite_query(query: str, *, llm=None) -> str:
    """改写查询;任何失败回退原 query(fail-open)。llm 可注入(单测桩:callable(prompt)->str)。"""
    cleaned = (query or "").strip()
    if not cleaned:
        return query
    try:
        llm = llm or _default_llm()
        raw = str(llm(_REWRITE_PROMPT.format(query=cleaned)) or "").strip()
    except Exception:
        return query
    return _clean_output(raw) or query


def _default_llm():
    def _call(prompt: str) -> str:
        return get_llm().invoke(prompt).content

    return _call


def _clean_output(raw: str) -> str:
    """清洗 LLM 输出:去首尾空白与成对包裹引号;多行/明显拒答视为无效返回空串。"""
    text = raw.strip().strip("\"'“”‘’").strip()
    if not text or "\n" in text:
        return ""
    if text.startswith(("抱歉", "无法", "我不能")):
        return ""
    return text
