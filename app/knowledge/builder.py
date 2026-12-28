"""知识库双写 builder:MySQL 权威源 + Milvus 向量,按内容身份幂等,中断可重跑。

- build_from_dir:读 docs_dir/*.md → chunk → MySQL pending(幂等)→ embed → Milvus upsert → 回填 done;
- rebuild_pending:只捞 vectorize_status=pending 补 Milvus + 回填 done(验收 2 的中断重跑入口);
- migrate_faq:旧 faq 表 → knowledge_chunks(content_type=faq, pending),幂等,随后走同一 rebuild 双写。

幂等身份 = (content_type, section_path, answer),应用层判重。DDL 无唯一键、无 source_id 列,
且 DDL 为权威源(T1 已在远程 MySQL 按原文建表),故不加列、改由应用层判重实现"按主键幂等、挂了能重跑"。
降级契约:embed 异常时 MySQL pending 已提交即停,Milvus 不写,错误向上抛(信息含"嵌入服务未配置")。
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

from sqlalchemy import select

from app.core.config import Settings
from app.db.models import Faq
from app.db.session import SessionLocal
from app.knowledge.chunking import chunk_markdown
from app.knowledge.models import KnowledgeChunk

Embed = Callable[[str], list[float]]

# Milvus VARCHAR 超限会拒收整行 upsert(chunk 永久 pending、重跑同样失败):入库侧统一截断。
# text 截断会造成 BM25 与 answer 不同步,但仅发生在超长退化场景,截断好于死循环。
_MILVUS_FIELD_LIMITS = {
    "category": 255,
    "content_type": 32,
    "text": 4096,
    "question": 1024,
    "answer": 4096,
    "section_path": 512,
}


def _clip_milvus_row(row: dict) -> dict:
    """按 Milvus VARCHAR 限值截断 upsert 行字段(超长来源:dig 挖掘的 QA 不受 chunking 约束)。"""
    out = dict(row)
    for field, limit in _MILVUS_FIELD_LIMITS.items():
        if out.get(field) and len(out[field]) > limit:
            out[field] = out[field][:limit]
    return out


def _build_schema(dim: int):
    """Ch04 混合检索 schema:id 主键 + dense 向量 + BM25 text/sparse(jieba 中文分词)+ 元数据。

    元数据只存不进向量(Ch03 G3);sparse 由服务端 BM25 function 从 text 自动生成,insert 行不传。
    独立成纯函数便于单测钉住 schema 契约(真实链路在评估/验收阶段实装复核)。
    """
    from pymilvus import DataType, Function, FunctionType
    from pymilvus import MilvusClient

    s = MilvusClient.create_schema(auto_id=False)
    s.add_field("id", DataType.INT64, is_primary=True)
    s.add_field("vector", DataType.FLOAT_VECTOR, dim=dim)
    # BM25 全文检索:text 挂 BM25 function,中文分词用内置 jieba tokenizer(需求"chinese analyzer"的 2.5 API 名)
    s.add_field(
        "text",
        DataType.VARCHAR,
        max_length=4096,
        enable_analyzer=True,
        analyzer_params={"tokenizer": "jieba"},
    )
    s.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR, is_function_output=True)
    # 元数据(只存不进向量):dense/sparse 两路过滤与 citations 展示共用
    s.add_field("category", DataType.VARCHAR, max_length=255)
    s.add_field("content_type", DataType.VARCHAR, max_length=32)
    s.add_field("question", DataType.VARCHAR, max_length=1024)
    s.add_field("answer", DataType.VARCHAR, max_length=4096)
    s.add_field("section_path", DataType.VARCHAR, max_length=512)
    s.add_function(
        Function(
            name="bm25",
            function_type=FunctionType.BM25,
            input_field_names=["text"],
            output_field_names="sparse",
        )
    )
    return s


class MilvusKB:
    """Milvus 向量库(显式主键集合,主键对齐 MySQL id,只当索引)。默认实现连 pymilvus(惰性导入)。

    单测注入内存桩(同签名 ensure_collection / upsert / search),不触网、不装 pymilvus 也不报错。
    默认实现是外部集成代码,单测不覆盖(桩替代),真实链路在评估/验收阶段实装复核。
    """

    COLLECTION = "knowledge"

    def __init__(self, uri: str | None = None):
        self._uri = uri or Settings().milvus_uri
        self._client = None

    def _client_or_create(self):
        if self._client is None:
            # 惰性导入:注入桩路径(单测)不触发,未装 pymilvus 也不影响导入本模块
            from pymilvus import MilvusClient

            self._client = MilvusClient(uri=self._uri)
        return self._client

    def ensure_collection(self, dim: int) -> None:
        client = self._client_or_create()
        if not client.has_collection(self.COLLECTION):
            # pymilvus>=2.6:add_field 的 datatype 为必传位置参数(旧版 dtype= 关键字已失效);
            # 度量显式 COSINE,与 spec 的 kb_min_score=0.55 分数语义一致(pymilvus 自动索引默认 IP)。
            # Ch04:schema 含 text/sparse + BM25 function(jieba),sparse 路需 BM25 索引。
            from pymilvus import DataType

            schema = _build_schema(dim)
            index_params = client.prepare_index_params()
            index_params.add_index(
                field_name="vector",
                index_type="HNSW",
                metric_type="COSINE",
                params={"M": 16, "efConstruction": 200},
            )
            index_params.add_index(
                field_name="sparse",
                index_type="SPARSE_INVERTED_INDEX",
                metric_type="BM25",
            )
            client.create_collection(self.COLLECTION, schema=schema, index_params=index_params)

    def upsert(self, ids, vectors, rows) -> None:
        client = self._client_or_create()
        client.upsert(
            self.COLLECTION,
            data=[
                {
                    "id": int(i),
                    "vector": v,
                    "category": r.get("category", ""),
                    "content_type": r.get("content_type", ""),
                    "text": r.get("text", ""),
                    "question": r.get("question", ""),
                    "answer": r.get("answer", ""),
                    "section_path": r.get("section_path") or "",
                }
                for i, v, r in zip(ids, vectors, rows)
            ],
        )

    def search(self, query_vec, top_k) -> list[dict]:
        client = self._client_or_create()
        res = client.search(
            self.COLLECTION,
            data=[query_vec],
            anns_field="vector",  # Ch04 起集合有 vector+sparse 双向量字段,不指名 Milvus 直接拒收
            search_params={"metric_type": "COSINE"},
            limit=top_k,
            output_fields=["id", "category", "content_type"],
        )
        return [
            {"id": hit["id"], "score": hit.get("distance"), **hit.get("entity", {})}
            for hit in res[0]
        ]

    def hybrid_search(self, reqs, ranker, limit, output_fields=None) -> list[list[dict]]:
        """双路融合检索(Ch04 混合检索):reqs=[AnnSearchRequest,...],ranker=RRFRanker。

        返回 [[{"id","distance","entity"}, ...]](与 search 的 hit 归一形一致,reqs 每路一组)。
        """
        client = self._client_or_create()
        res = client.hybrid_search(
            self.COLLECTION, reqs, ranker, limit, output_fields=output_fields
        )
        return [
            [
                {
                    "id": hit["id"],
                    "distance": hit.get("distance"),
                    "entity": hit.get("entity") or {},
                }
                for hit in group
            ]
            for group in res
        ]

    def row_count(self) -> int:
        """集合当前条数(growing segment 统计可能滞后向下);集合不存在 → 0;连接异常向上抛(调用方降级)。"""
        client = self._client_or_create()
        if not client.has_collection(self.COLLECTION):
            return 0
        return int(client.get_collection_stats(self.COLLECTION)["row_count"])

    def drop_collection(self) -> None:
        """幂等删除集合:不存在则静默返回;连接异常向上抛。"""
        client = self._client_or_create()
        if client.has_collection(self.COLLECTION):
            client.drop_collection(self.COLLECTION)


def _vector_text(chunk: KnowledgeChunk) -> str:
    """category + questions + answer 三格拼成向量化文本(元数据只存不进向量,见 spec G3)。"""
    return f"{chunk.category}\n{chunk.questions}\n{chunk.answer}"


def _exists(session, content_type: str, section_path: str | None, answer: str) -> bool:
    if section_path is None:
        sp_cond = KnowledgeChunk.section_path.is_(None)
    else:
        sp_cond = KnowledgeChunk.section_path == section_path
    q = select(KnowledgeChunk).where(
        KnowledgeChunk.content_type == content_type,
        sp_cond,
        KnowledgeChunk.answer == answer,
    )
    return session.execute(q).first() is not None


def _vectorize_pending(db, milvus, embed: Embed) -> int:
    """把当前所有 pending 行 embed→upsert→回填 done。

    逐行提交:done 行落库后才处理下一行,保证中断后可续、每个 id 至多一次 upsert(rebuild 只捞 pending)。
    embed 抛异常直接向上,已 done 的行保留、未处理行仍 pending。
    """
    count = 0
    pending = db.execute(
        select(KnowledgeChunk).where(KnowledgeChunk.vectorize_status == "pending")
    ).scalars().all()
    for chunk in pending:
        vec = embed(_vector_text(chunk))
        milvus.upsert(
            [chunk.id],
            [vec],
            [
                _clip_milvus_row(
                    {
                        "category": chunk.category,
                        "content_type": chunk.content_type,
                        "text": _vector_text(chunk),
                        "question": chunk.questions or "",
                        "answer": chunk.answer or "",
                        "section_path": chunk.section_path,
                    }
                )
            ],
        )
        chunk.vector_id = str(chunk.id)
        chunk.vectorize_status = "done"
        db.commit()
        count += 1
    return count


def build_from_dir(docs_dir: Path, milvus, embed: Embed, vectorize: bool = True) -> dict:
    """读 docs_dir/*.md → chunk → MySQL pending(幂等)→ embed → Milvus upsert → 回填 done。

    返回 {inserted, vectorized, skipped}。vectorize=False 只落 pending 不向量化
    (/kb 手工录入"录入与向量化解耦"入口);embed 异常:pending 已提交,向上抛(降级契约)。
    """
    docs_dir = Path(docs_dir)
    stats = {"inserted": 0, "vectorized": 0, "skipped": 0}
    if not docs_dir.exists():
        return stats
    db = SessionLocal()
    try:
        for md_file in sorted(docs_dir.glob("*.md")):
            specs = chunk_markdown(md_file.read_text(encoding="utf-8"), md_file.name)
            for spec in specs:
                if _exists(db, spec.content_type, spec.section_path, spec.answer):
                    stats["skipped"] += 1
                    continue
                db.add(
                    KnowledgeChunk(
                        category=spec.category,
                        questions="\n".join(spec.questions),
                        answer=spec.answer,
                        section_path=spec.section_path,
                        content_type=spec.content_type,
                        is_key_clause=spec.is_key_clause,
                        vectorize_status="pending",
                    )
                )
                stats["inserted"] += 1
        db.commit()  # 先持久化 pending:即便随后 embed 中断,漏块也可由 rebuild_pending 补齐
        if vectorize:
            milvus.ensure_collection(Settings().embed_dim)
            stats["vectorized"] = _vectorize_pending(db, milvus, embed)
    finally:
        db.close()
    return stats


def rebuild_pending(milvus, embed: Embed) -> dict:
    """只捞 vectorize_status=pending 补 Milvus + 回填 done(验收 2 的中断重跑入口)。返回 {vectorized}。"""
    db = SessionLocal()
    try:
        milvus.ensure_collection(Settings().embed_dim)
        vectorized = _vectorize_pending(db, milvus, embed)
    finally:
        db.close()
    return {"vectorized": vectorized}


def migrate_faq() -> dict:
    """旧 faq 表 → knowledge_chunks(content_type=faq, section_path=NULL, pending),按内容身份幂等。

    迁移行随后走 rebuild_pending 同一双写。返回 {migrated, skipped}。
    """
    db = SessionLocal()
    stats = {"migrated": 0, "skipped": 0}
    try:
        faqs = db.execute(select(Faq)).scalars().all()
        for faq in faqs:
            if _exists(db, "faq", None, faq.answer):
                stats["skipped"] += 1
                continue
            db.add(
                KnowledgeChunk(
                    category=faq.category,
                    questions=faq.question,
                    answer=faq.answer,
                    section_path=None,
                    content_type="faq",
                    is_key_clause=False,
                    vectorize_status="pending",
                )
            )
            stats["migrated"] += 1
        db.commit()
    finally:
        db.close()
    return stats


def add_single_knowledge(question: str, answer: str, milvus, embed: Embed) -> dict:
    """Ch09 飞轮审核通过的单条知识入库:幂等(内容判重)→ pending → embed → Milvus → done。

    section_path 固定 'manual_review'(/review 审核入口专用,与文档切块区分);
    复用 build_from_dir 同一双向写链路,中断可由 rebuild_pending 补齐。
    """
    db = SessionLocal()
    try:
        if _exists(db, "faq", "manual_review", answer):
            return {"inserted": 0, "skipped": 1, "vectorized": 0}
        db.add(
            KnowledgeChunk(
                category="飞轮补充",
                questions=question,
                answer=answer,
                section_path="manual_review",
                content_type="faq",
                is_key_clause=False,
                vectorize_status="pending",
            )
        )
        db.commit()  # 先持久化 pending
        milvus.ensure_collection(Settings().embed_dim)
        vectorized = _vectorize_pending(db, milvus, embed)
        return {"inserted": 1, "skipped": 0, "vectorized": vectorized}
    finally:
        db.close()
