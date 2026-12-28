"""FAQ 工具:query_faq——Ch04 混合检索管线(改写→hybrid+rerank→阈值过滤),不可用时降级 LIKE。

契约保持(Ch02):入参 keyword,返回 JSON。命中 {"found":true,"faqs":[...]}(faqs 项 Ch04 扩展
score/chunk_id/section_path);无命中 {"found":false};DB 故障 {"found":false,"error":...}。
拒答口径:全部命中分低于 kb_min_score(作用于 rerank 后分,spec 拍板 7)→ found=false,不入池。
改写版检索不可用(嵌入接口拒收改写输出等)时先用原 query 重试一次,仍失败才降级 LIKE。
"""
import json
from typing import Any

from sqlalchemy.orm import Session
from langchain_core.tools import tool

from app.core.config import Settings
from app.db.models import Faq
from app.db.session import SessionLocal
from app.knowledge.query_rewrite import rewrite_query
from app.knowledge.reranker import rerank
from app.knowledge.retriever import RetrievalUnavailable, hybrid_search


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


def _hybrid_or_raise(query: str) -> list[dict]:
    """hybrid+rerank 一把抓;RRF 降级分不可撞阈值,按检索不可用向上抛(调用方统一降级)。"""
    hits = hybrid_search(query, rerank_fn=rerank)
    if any(h.get("score_is_rrf") for h in hits):
        raise RetrievalUnavailable("rerank 降级,RRF 分不可用阈值过滤")
    return hits


@tool
def query_faq(keyword: str) -> str:
    """根据关键词检索常见问题(FAQ),返回最相关的若干条问答。"""
    try:
        rewritten = rewrite_query(keyword)  # fail-open:失败回退原 query
        try:
            try:
                hits = _hybrid_or_raise(rewritten)
            except RetrievalUnavailable:
                if rewritten == keyword:
                    raise
                # 改写输出可能携带嵌入接口拒收的怪字符(实测 400 code 20015),
                # 原 query 通常可嵌入:重试一次,仍失败才降级 LIKE
                hits = _hybrid_or_raise(keyword)
        except RetrievalUnavailable:
            # 混合检索不可用(嵌入未配置 / Milvus 宕机 / rerank 降级):降级 LIKE,契约不变
            return _like_fallback(keyword)
        min_score = Settings().kb_min_score
        hits = [h for h in hits if float(h.get("score") or 0.0) >= min_score]
        if not hits:
            return _to_json({"found": False})
        faqs = [
            {
                "question": h["question"],
                "answer": h["answer"],
                "category": h["category"],
                "score": h["score"],
                "chunk_id": h["chunk_id"],
                "section_path": h["section_path"],
            }
            for h in hits
        ]
        return _to_json({"found": True, "faqs": faqs})
    except Exception:
        # 兜底:未预期异常与"无命中"区分,不抛穿
        return _to_json({"found": False, "error": "faq 查询失败"})
