"""在线语义检索:问题向量化 → Milvus Top-K → 回 MySQL 取原文 → 过滤低分(spec G5)。

- semantic_search:嵌入/Milvus 异常抛 RetrievalUnavailable(调用方降级);真无命中返回 []。
  milvus/embed 可注入(测试桩),默认用 MilvusKB + embed_query。
- 命中的 question/answer/category 一律回 MySQL 按 id 取原文(Milvus 只当向量索引,不存正文)。
"""
from __future__ import annotations

import logging

from sqlalchemy import select

from app.core.config import Settings
from app.db.session import SessionLocal
from app.knowledge.builder import MilvusKB
from app.knowledge.embedding import embed_query
from app.knowledge.models import KnowledgeChunk

logger = logging.getLogger(__name__)


class RetrievalUnavailable(RuntimeError):
    """语义检索不可用(嵌入未配置 / Milvus 异常),调用方按降级契约处理。"""


def semantic_search(query: str, top_k: int | None = None, *, milvus=None, embed=None) -> list[dict]:
    """返回 [{"question","answer","category","score"}, ...](Milvus 相似度降序)。

    嵌入或 Milvus 异常 → 抛 RetrievalUnavailable;真无命中 / 全低于 kb_min_score → 返回 []。
    """
    s = Settings()
    k = top_k or s.kb_top_k
    if embed is None:
        embed = embed_query

    try:
        query_vec = embed(query)
        kb = milvus if milvus is not None else MilvusKB()  # 延迟构造:embed 失败时不连 Milvus
        raw_hits = kb.search(query_vec, k)
    except Exception as exc:  # EmbeddingUnavailable / Milvus 网络或异常
        logger.warning("semantic_search 不可用,降级: %s", exc)
        raise RetrievalUnavailable(str(exc)) from exc

    ids = [h["id"] for h in raw_hits if h.get("id") is not None]
    if not ids:
        return []
    with SessionLocal() as db:
        chunks = db.execute(
            select(KnowledgeChunk).where(KnowledgeChunk.id.in_(ids))
        ).scalars().all()
    by_id = {c.id: c for c in chunks}

    results: list[dict] = []
    for h in raw_hits:
        chunk = by_id.get(h.get("id"))
        if chunk is None:
            continue
        score = float(h.get("score") or 0.0)
        if score < s.kb_min_score:
            continue
        questions = [q for q in chunk.questions.split("\n") if q.strip()] if chunk.questions else []
        results.append(
            {
                "question": questions[0] if questions else (chunk.section_path or chunk.category),
                "answer": chunk.answer,
                "category": chunk.category,
                "score": score,
            }
        )
    return results
