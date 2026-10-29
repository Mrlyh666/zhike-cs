"""/kb 知识库运维台 API:读侧端点 + 材料保存 + 检索自测(作业端点 T6 补)。

外部依赖全部经模块级工厂函数与常量(kb._milvus/_embed/_llm、KB_DOCS_DIR/KB_CONV_DIR),
测试 monkeypatch 用(spec §8)。DDL 不变;/chat /extract 链路不受影响。
"""
from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from sqlalchemy import delete, func

from app.core.jobs import JobAlreadyRunning, get as job_get, submit
from app.db.seed import seed_conversations
from app.db.session import SessionLocal
from app.knowledge.builder import MilvusKB, build_from_dir, rebuild_pending
from app.knowledge.chunking import ChunkSpec, chunk_features, chunk_markdown
from app.knowledge.dig import collect_db_sessions, run_dig
from app.knowledge.embedding import embed_query
from app.knowledge.models import KnowledgeChunk, QaExtractionStaging
from app.knowledge.retriever import RetrievalUnavailable, semantic_search
from app.tools.faq import like_faq_rows

router = APIRouter(prefix="/api/kb", tags=["kb"])

KB_DOCS_DIR = Path("data/knowledge")
KB_CONV_DIR = Path("data/conversations")


# ---------- 模块级工厂函数(测试 monkeypatch 缝,spec §8) ----------


def _milvus() -> MilvusKB:
    return MilvusKB()


def _embed():
    return embed_query


def _llm():
    from app.knowledge.dig import _default_llm

    return _default_llm()


# ---------- 内部助手 ----------


def _safe_name(name: str) -> str:
    """服务端文件名校验:strip;拒绝路径分隔符 / .. / 点开头;无 .md 后缀自动补。"""
    name = (name or "").strip()
    if (
        not name
        or "/" in name
        or "\\" in name
        or ".." in name
        or name.startswith(".")
        or "\x00" in name  # NUL 字节会让 write_text 抛 ValueError(500),提前按 400 拒绝
    ):
        raise HTTPException(status_code=400, detail=f"非法文件名: {name!r}")
    if not name.lower().endswith(".md"):
        name += ".md"
    return name


def _chunks_payload(specs: list[ChunkSpec]) -> list[dict]:
    return [
        {
            "category": s.category,
            "questions": s.questions,
            "answer": s.answer,
            "section_path": s.section_path,
            "is_key_clause": s.is_key_clause,
            "source_id": s.source_id,
        }
        for s in specs
    ]


class PreviewIn(BaseModel):
    name: str
    content: str


class SaveIn(BaseModel):
    name: str
    content: str


class SearchIn(BaseModel):
    query: str
    top_k: int = 3


class BuildIn(BaseModel):
    vectorize: bool = True


# ---------- 读侧端点 ----------


@router.get("/inventory")
def inventory() -> dict:
    """库存闸条:块数/待向量化/Milvus 条数/关键条款/双写一致/staging 三态。"""
    with SessionLocal() as session:
        total = session.query(func.count(KnowledgeChunk.id)).scalar() or 0
        pending = (
            session.query(func.count(KnowledgeChunk.id))
            .filter(KnowledgeChunk.vectorize_status == "pending")
            .scalar()
            or 0
        )
        done = (
            session.query(func.count(KnowledgeChunk.id))
            .filter(KnowledgeChunk.vectorize_status == "done")
            .scalar()
            or 0
        )
        key_clauses = (
            session.query(func.count(KnowledgeChunk.id))
            .filter(KnowledgeChunk.is_key_clause.is_(True))
            .scalar()
            or 0
        )
        staging_counts = {
            status: (
                session.query(func.count(QaExtractionStaging.id))
                .filter(QaExtractionStaging.status == status)
                .scalar()
                or 0
            )
            for status in ("extracted", "kept", "discarded")
        }
        batches = session.query(func.count(func.distinct(QaExtractionStaging.batch_no))).scalar() or 0
    try:
        milvus_count = _milvus().row_count()
        dual_ok = milvus_count >= done  # row_count 只滞后向下,不会向上
        dual = {
            "ok": dual_ok,
            "note": "一致" if dual_ok else f"Milvus 统计滞后 {done - milvus_count} 条",
        }
    except Exception as exc:  # Milvus 宕机:降级不 500(Review Focus #1)
        milvus_count = None
        dual = {"ok": None, "note": f"Milvus 不可用: {exc}"}
    return {
        "chunks_total": total,
        "pending": pending,
        "done": done,
        "key_clauses": key_clauses,
        "milvus_count": milvus_count,
        "dual_write": dual,
        "staging": {**staging_counts, "batches": batches},
    }


@router.get("/materials")
def materials() -> list[dict]:
    """建库材料清单:逐份实时切分统计(纯函数,毫秒级)。"""
    out: list[dict] = []
    if not KB_DOCS_DIR.exists():
        return out
    for md_file in sorted(KB_DOCS_DIR.glob("*.md")):
        try:
            specs = chunk_markdown(md_file.read_text(encoding="utf-8"), md_file.name)
        except Exception:
            continue  # 单份坏文件跳过,不炸整表
        out.append(
            {
                "name": md_file.name,
                "content_type": specs[0].content_type if specs else "other",
                "bytes": md_file.stat().st_size,
                "chunks": len(specs),
                "key_clause_chunks": sum(1 for s in specs if s.is_key_clause),
                "features": chunk_features(specs, md_file.name),
            }
        )
    return out


@router.get("/materials/{name}/chunks")
def material_chunks(name: str) -> list[dict]:
    """单份材料的切块明细(送预览区细看)。"""
    safe = _safe_name(name)
    path = KB_DOCS_DIR / safe
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"材料 {safe} 不存在")
    return _chunks_payload(chunk_markdown(path.read_text(encoding="utf-8"), path.name))


@router.get("/staging")
def staging(limit: int = 200) -> list[dict]:
    """挖掘暂存表(id 倒序):三态 + 批次,可展开逐条。"""
    with SessionLocal() as session:
        rows = (
            session.query(QaExtractionStaging)
            .order_by(QaExtractionStaging.id.desc())
            .limit(max(1, min(limit, 1000)))
            .all()
        )
        return [
            {
                "id": r.id,
                "batch_no": r.batch_no,
                "source_ref": r.source_ref,
                "question": r.question,
                "answer": r.answer,
                "status": r.status,
            }
            for r in rows
        ]


@router.get("/chunks/recent")
def chunks_recent(limit: int = 20) -> list[dict]:
    """最近入库(id 倒序):摘要 + 状态。"""
    with SessionLocal() as session:
        rows = (
            session.query(KnowledgeChunk)
            .order_by(KnowledgeChunk.id.desc())
            .limit(max(1, min(limit, 200)))
            .all()
        )
        return [
            {
                "id": r.id,
                "category": r.category,
                "question_head": (r.questions.splitlines()[0] if r.questions else "")[:50],
                "answer_head": (r.answer or "")[:50],
                "content_type": r.content_type,
                "vectorize_status": r.vectorize_status,
                "is_key_clause": r.is_key_clause,
                "created_at": str(r.created_at),
            }
            for r in rows
        ]


@router.post("/preview")
def preview(body: PreviewIn) -> list[dict]:
    """① dry-run 切块预览:纯计算,零写盘。"""
    _safe_name(body.name)
    if not body.content.strip():
        raise HTTPException(status_code=400, detail="content 不能为空")
    return _chunks_payload(chunk_markdown(body.content, _safe_name(body.name)))


@router.post("/materials")
def save_material(body: SaveIn) -> dict:
    """① 手工录入落盘(覆写同名);入库由 kb-build 作业完成。"""
    name = _safe_name(body.name)
    if not body.content.strip():
        raise HTTPException(status_code=400, detail="content 不能为空")
    KB_DOCS_DIR.mkdir(parents=True, exist_ok=True)
    path = KB_DOCS_DIR / name
    overwrote = path.exists()
    path.write_text(body.content, encoding="utf-8")
    return {"name": name, "overwrote": overwrote}


@router.post("/search")
def search(body: SearchIn) -> dict:
    """⑤ 检索自测 A/B:dense 语义(Milvus) vs like 旧表关键词,两路独立失败互不影响。"""
    query = body.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="query 不能为空")
    top_k = max(1, min(10, body.top_k))
    try:
        dense = semantic_search(query, top_k, milvus=_milvus(), embed=_embed())
    except RetrievalUnavailable as exc:
        dense = {"error": str(exc)}
    except Exception as exc:  # 其他故障同样按路降级
        dense = {"error": str(exc)}
    try:
        like = like_faq_rows(query, top_k)
    except Exception as exc:
        like = {"error": f"faq 查询失败: {exc}"}
    return {"dense": dense, "like": like}


# ---------- 作业端点(T6) ----------


@router.post("/ops/seed-conv")
def ops_seed_conv() -> dict:
    """⑥ 演示对话灌库(快操作,同步;session_id 判重幂等)。"""
    return seed_conversations(KB_CONV_DIR)


@router.post("/ops/kb-build", status_code=202)
def ops_kb_build(body: BuildIn | None = None) -> dict:
    """③ 建库:真 build_from_dir 双写 + (可选)向量化;慢操作,作业化(202 + job_id)。"""
    vectorize = body.vectorize if body is not None else True
    try:
        jid = submit("kb-build", build_from_dir, KB_DOCS_DIR, _milvus(), _embed(), vectorize=vectorize)
    except JobAlreadyRunning:
        raise HTTPException(status_code=409, detail="kb-build 作业已在运行")
    return {"job_id": jid, "vectorize": vectorize}


@router.post("/ops/kb-mine", status_code=202)
def ops_kb_mine() -> dict:
    """③ 对话挖掘:从对话库(messages 表)挖 —— 真 run_dig(抽取→staging→去重→kept 双写+向量化)。

    演示素材路径:先 ⑥ seed-conv 把 data/conversations/*.md 灌进对话库,再点本按钮。
    """
    sessions = collect_db_sessions()
    if not sessions:
        raise HTTPException(status_code=400, detail="对话库为空:先点 ⑥ 灌入演示对话,或先在聊天页聊几轮")
    try:
        jid = submit("kb-mine", run_dig, sessions, _milvus(), _embed(), _llm())
    except JobAlreadyRunning:
        raise HTTPException(status_code=409, detail="kb-mine 作业已在运行")
    return {"job_id": jid, "sessions": len(sessions)}


@router.post("/ops/kb-vectorize", status_code=202)
def ops_kb_vectorize() -> dict:
    """③ pending 重向量化(中断重跑 / Milvus 宕机恢复后补)。"""
    try:
        jid = submit("kb-vectorize", rebuild_pending, _milvus(), _embed())
    except JobAlreadyRunning:
        raise HTTPException(status_code=409, detail="kb-vectorize 作业已在运行")
    return {"job_id": jid}


@router.post("/ops/kb-reset")
def ops_kb_reset() -> dict:
    """整库重置:先 drop Milvus(失败→500,DB 未动),再清两张 DB 表;中途失败 500+detail,残留可见,重按收敛。"""
    try:
        _milvus().drop_collection()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Milvus drop 失败(DB 未动,重按即可收敛): {exc}")
    try:
        with SessionLocal() as session:
            staging_cleared = session.execute(delete(QaExtractionStaging)).rowcount
            chunks_cleared = session.execute(delete(KnowledgeChunk)).rowcount
            session.commit()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"DB 清空失败(Milvus 已清,重按可收敛): {exc}")
    return {"milvus_dropped": True, "staging_cleared": staging_cleared, "chunks_cleared": chunks_cleared}


@router.get("/jobs/{job_id}")
def job_state(job_id: str) -> dict:
    """作业状态(页面轮询用;未知 job_id → 404)。"""
    st = job_get(job_id)
    if st is None:
        raise HTTPException(status_code=404, detail="unknown job_id")
    return {
        "job_id": st.job_id,
        "op": st.op,
        "status": st.status,
        "result": st.result,
        "error": st.error,
        "started_at": st.started_at,
        "finished_at": st.finished_at,
    }
