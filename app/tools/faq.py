"""FAQ 工具:query_faq——语义检索优先,KB 未就绪/检索不可用时降级 LIKE 查旧 faq 表。

契约保持(Ch02):入参 keyword,返回 JSON。命中 {"found":true,"faqs":[...]}(≤3);
无命中 {"found":false};DB 故障 {"found":false,"error":...}。语义命中/语义无命中/降级三条路径同契约。
"""
import json
from typing import Any

from sqlalchemy.orm import Session
from langchain_core.tools import tool

from app.db.models import Faq
from app.db.session import SessionLocal
from app.knowledge.retriever import RetrievalUnavailable, semantic_search


def _to_json(data: dict[str, Any]) -> str:
    return json.dumps(data, ensure_ascii=False)


def like_faq_rows(keyword: str, limit: int = 3) -> list[dict]:
    """LIKE 查旧 faq 表,行级结果(不 JSON 化):/kb ⑤ A/B 与 _like_fallback 共用这一条查询路径。"""
    with SessionLocal() as session:  # type: Session
        like = f"%{keyword}%"
        return [
            {"question": f.question, "answer": f.answer, "category": f.category}
            for f in session.query(Faq).filter(Faq.question.like(like)).limit(limit).all()
        ]


def _like_fallback(keyword: str) -> str:
    """降级:Ch02 的 LIKE 查旧 faq 表(语义 KB 未就绪或检索不可用时保底,契约不变)。"""
    try:
        faqs = like_faq_rows(keyword)
        if not faqs:
            return _to_json({"found": False})
        return _to_json({"found": True, "faqs": faqs})
    except Exception:
        # DB 故障与"无命中"必须可区分,否则模型会把宕机当成"没有相关 FAQ"
        return _to_json({"found": False, "error": "faq 查询失败"})


@tool
def query_faq(keyword: str) -> str:
    """根据关键词检索常见问题(FAQ),返回最相关的若干条问答。"""
    try:
        try:
            hits = semantic_search(keyword)
        except RetrievalUnavailable:
            # 语义检索不可用(嵌入未配置 / Milvus 宕机):降级 LIKE,KB 未就绪时契约不变
            return _like_fallback(keyword)
        if not hits:
            return _to_json({"found": False})
        faqs = [
            {"question": h["question"], "answer": h["answer"], "category": h["category"]}
            for h in hits
        ]
        return _to_json({"found": True, "faqs": faqs})
    except Exception:
        # 兜底:未预期异常与"无命中"区分,不抛穿
        return _to_json({"found": False, "error": "faq 查询失败"})
