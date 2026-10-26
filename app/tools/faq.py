"""FAQ 工具:query_faq——SQL LIKE 查 faq 表,前 3 条 JSON;未命中返回 found=false。"""
import json
from typing import Any

from sqlalchemy.orm import Session
from langchain_core.tools import tool

from app.db.models import Faq
from app.db.session import SessionLocal


def _to_json(data: dict[str, Any]) -> str:
    return json.dumps(data, ensure_ascii=False)


@tool
def query_faq(keyword: str) -> str:
    """根据关键词检索常见问题(FAQ),返回最相关的若干条问答。"""
    try:
        with SessionLocal() as session:  # type: Session
            like = f"%{keyword}%"
            hits = (
                session.query(Faq)
                .filter(Faq.question.like(like))
                .limit(3)
                .all()
            )
            if not hits:
                return _to_json({"found": False})
            faqs = [
                {"question": f.question, "answer": f.answer, "category": f.category}
                for f in hits
            ]
            return _to_json({"found": True, "faqs": faqs})
    except Exception:
        # DB 故障与"无命中"必须可区分,否则模型会把宕机当成"没有相关 FAQ"
        return _to_json({"found": False, "error": "faq 查询失败"})
