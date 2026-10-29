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


_HYBRID_TOP_N = 50  # dense/BM25 各召回 Top-50(spec 拍板 1)
_RRF_K = 60  # RRFRanker 融合参数(spec 拍板 1;T9 评估调参改这里)


def hybrid_search(
    query: str,
    top_k: int | None = None,
    *,
    milvus=None,
    embed=None,
    rerank_fn=None,
    filter_expr: str | None = None,
    strategy: str = "hybrid_rerank",
) -> list[dict]:
    """混合检索(spec 拍板 1/3):dense + BM25(各 Top-50) → RRFRanker(k=60) → 可选精排。

    strategy(T9 四策略参数化):
    - "pure_dense":仅 dense 单路;embed 异常 → RetrievalUnavailable;
    - "pure_bm25":仅 sparse 单路(不调 embed);
    - "hybrid":双路 RRF,不 rerank;
    - "hybrid_rerank"(线上默认):双路 RRF + rerank_fn(rerank_fn 未传等价 hybrid)。

    - 命中项 [{"chunk_id","id","score","question","answer","category","content_type","section_path"}]
      (元数据直接取自 Milvus,T2 schema 已存;score 为 rerank 分或 RRF 分);
    - rerank_fn(query, documents, top_k) 失败 → 降级返回 RRF 原序前 top_k(不抛),
      且每行带 score_is_rrf=True 标记(RRF 分与 kb_min_score 不同尺度,调用方勿直接撞阈值);
    - hybrid 调用失败(含 sparse 纯符号拒收) → 降级 dense 单路(不抛);dense 也失败 → RetrievalUnavailable;
    - embed 异常(仅 dense 参与) → RetrievalUnavailable(调用方降级)。
    """
    s = Settings()
    k = top_k or s.kb_top_k
    if embed is None:
        embed = embed_query
    kb = milvus if milvus is not None else MilvusKB()

    need_dense = strategy in ("pure_dense", "hybrid", "hybrid_rerank")
    need_sparse = strategy in ("pure_bm25", "hybrid", "hybrid_rerank")
    query_vec: list[float] | None = None
    if need_dense:
        try:
            query_vec = embed(query)
        except Exception as exc:
            logger.warning("hybrid_search 嵌入不可用,降级: %s", exc)
            raise RetrievalUnavailable(str(exc)) from exc

    from pymilvus import AnnSearchRequest, RRFRanker

    reqs: list = []
    if need_dense:
        reqs.append(
            AnnSearchRequest(
                data=[query_vec],
                anns_field="vector",
                param={"metric_type": "COSINE"},
                limit=_HYBRID_TOP_N,
                expr=filter_expr,
            )
        )
    if need_sparse:
        reqs.append(
            AnnSearchRequest(
                data=[query],  # sparse 路:BM25 服务端把原文转稀疏向量
                anns_field="sparse",
                param={"metric_type": "BM25"},
                limit=_HYBRID_TOP_N,
                expr=filter_expr,
            )
        )
    output_fields = ["id", "category", "content_type", "question", "answer", "section_path"]
    try:
        res = kb.hybrid_search(reqs, RRFRanker(k=_RRF_K), _HYBRID_TOP_N, output_fields=output_fields)
        raw_hits = list(res[0])
    except Exception as exc:
        if strategy == "pure_bm25":
            # 纯 BM25 无 dense 可退:按检索不可用向上(调用方降级)
            logger.warning("pure_bm25 检索失败: %s", exc)
            raise RetrievalUnavailable(str(exc)) from exc
        logger.warning("hybrid_search 失败,降级 dense 单路: %s", exc)
        try:
            raw_hits = [
                {"id": h["id"], "distance": h.get("score"), "entity": {}}
                for h in kb.search(query_vec, _HYBRID_TOP_N)
            ]
        except Exception as exc2:
            logger.warning("hybrid_search dense 兜底也失败: %s", exc2)
            raise RetrievalUnavailable(str(exc2)) from exc2

    rows: list[dict] = []
    for h in raw_hits:
        ent = h.get("entity") or {}
        cid = h.get("id")
        if cid is None:
            continue
        rows.append(
            {
                "chunk_id": cid,
                "id": cid,
                "score": float(h.get("distance") or 0.0),
                "question": ent.get("question") or "",
                "answer": ent.get("answer") or "",
                "category": ent.get("category") or "",
                "content_type": ent.get("content_type") or "",
                "section_path": ent.get("section_path") or "",
            }
        )

    if strategy == "hybrid_rerank" and rerank_fn is not None:
        try:
            documents = [f"{r['question']}\n{r['answer']}" for r in rows]
            ranked = rerank_fn(query, documents, k)
            rows = [
                {**rows[item["index"]], "score": float(item["score"])}
                for item in ranked
                if 0 <= int(item["index"]) < len(rows)
            ]
        except Exception as exc:
            # 降级 RRF 原序并打标记:RRF 分与 kb_min_score 不同尺度,线上调用方
            # (query_faq)见到标记应按"检索不可用"降级,勿拿 RRF 分撞阈值误判"无命中"。
            logger.warning("rerank 失败,降级 RRF 原序: %s", exc)
            for r in rows:
                r["score_is_rrf"] = True
    return rows[:k]
