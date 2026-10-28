"""对话挖知识 CLI:历史对话 → LLM 抽 QA → staging 暂存 → 向量去重 → kept 入 knowledge_chunks。

- extract_qa(session_text, llm):喂 LLM(严格 JSON 数组),解析失败返回 [](单会话失败不中断批);
- run_dig(sessions, milvus, embed, llm, batch_size):按 source_ref 是否已有 staging 行跳过未处理会话(拍板 8)
  → 分批(每批 N=batch_size、按批 batch_no 供追溯,拍板 4;会话超长末尾截断,拍板 9)抽取写 staging(extracted)
  → 全量 extracted 去重(embed 余弦
  ≥kb_dedupe_threshold vs 库内 faq/qa 类 + 批内;policy/manual 永不作靶子)→ kept 入 knowledge_chunks
  (双写同 builder)→ 返回 {sessions, extracted, kept, discarded};
- collect_db_sessions / collect_file_sessions:两种会话来源(messages 表 / data/conversations/*.md);
- CLI:python -m app.knowledge.dig [--dir <会话 md 目录>]。
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Callable

from sqlalchemy import select

from app.core.config import Settings
from app.db.models import Conversation, Message
from app.db.session import SessionLocal
from app.knowledge.builder import MilvusKB, _vector_text, _vectorize_pending
from app.knowledge.embedding import embed_query
from app.knowledge.models import KnowledgeChunk, QaExtractionStaging

logger = logging.getLogger(__name__)

# 去重靶子只含 faq/qa 类;policy/manual 永不作靶子(spec 拍板 10)
_DEDUPE_TARGET_TYPES = ("faq", "qa")
_MINED_CONTENT_TYPE = "qa"  # 挖出的 QA 内容类型(区别于旧 faq 表迁移的 'faq')
_MINED_CATEGORY = "挖掘问答"  # 挖出 QA 的 category 兜底
_MAX_PAIRS_PER_SESSION = 5  # 单会话最多 5 对
_MAX_SESSION_CHARS = 3000  # 拍板 9:超长会话末尾截断;3000 字符远小于 4096 上下文预算(留 prompt/输出开销)


def _truncate_session(text: str) -> str:
    """会话超长按末尾截断保最近对话(拍板 9),按行边界切避免半行残留。"""
    if len(text) <= _MAX_SESSION_CHARS:
        return text
    cut = text[-_MAX_SESSION_CHARS:]
    nl = cut.find("\n")
    return cut[nl + 1 :] if nl != -1 else cut

Llm = Callable[[str], str]  # (prompt) -> LLM 文本输出

# 抽取 Prompt(规格见 docs/kb/dig-prompt.md,落成常量)
_EXTRACT_PROMPT = (
    "你是客服知识抽取器。给定一段客服会话,抽取其中的真实问答对。\n"
    "规则:\n"
    "- 只抽取用户真实提问 + 客服给出的实质答案;\n"
    "- 忽略工具调用过程、寒暄、无实质信息的回合;\n"
    "- 答案要具体、可独立成 FAQ,不引用会话上下文;\n"
    "- 单会话最多 5 对;无有效问答时返回空数组。\n\n"
    "只输出严格 JSON 数组(无多余文本):\n"
    '[{"question": "用户问法", "answer": "客服答案"}]\n\n'
    "会话:\n{session_text}"
)


def _parse_json_array(raw: str):
    """从 LLM 输出解析 JSON 数组;失败返回 None。容忍 ```json 包裹与前后杂文。"""
    if not raw:
        return None
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`").strip()
        if text.lower().startswith("json"):
            text = text[4:].strip()
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        start, end = text.find("["), text.rfind("]")
        if start != -1 and end > start:
            try:
                data = json.loads(text[start : end + 1])
            except (json.JSONDecodeError, ValueError):
                return None
        else:
            return None
    return data if isinstance(data, list) else None


def extract_qa(session_text: str, llm: Llm) -> list[dict]:
    """喂 LLM 抽 QA;LLM 调用失败或 JSON 解析失败返回 [](单会话不中断批)。"""
    try:
        # 用 replace 而非 format:prompt 内 JSON 示例含字面 {},format 会当占位符解析而 KeyError
        raw = llm(_EXTRACT_PROMPT.replace("{session_text}", session_text))
    except Exception as exc:  # noqa: BLE001 —— 单会话失败不中断批
        logger.warning("extract_qa LLM 调用失败,跳过该会话: %s", exc)
        return []
    data = _parse_json_array(raw)
    if data is None:
        logger.warning("extract_qa JSON 解析失败,跳过该会话")
        return []
    pairs: list[dict] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        q = str(item.get("question", "")).strip()
        a = str(item.get("answer", "")).strip()
        if q and a:
            pairs.append({"question": q, "answer": a})
        if len(pairs) >= _MAX_PAIRS_PER_SESSION:
            break
    return pairs


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def run_dig(sessions, milvus, embed, llm: Llm, batch_size: int = 10) -> dict:
    """从给定会话挖知识入库。sessions: list[(source_ref, session_text)]。

    返回 {sessions, extracted, kept, discarded}。embed 异常向上抛(降级契约由调用方处理)。
    """
    s = Settings()
    base_batch_no = datetime.now().strftime("%Y%m%d%H%M%S")
    stats = {"sessions": 0, "extracted": 0, "kept": 0, "discarded": 0}
    db = SessionLocal()
    try:
        # 1. 取未处理会话:source_ref 已有 staging 行则跳过(拍板 8:重抽仅发生在中断批)
        new_sessions = []
        for source_ref, text in sessions:
            exists = db.execute(
                select(QaExtractionStaging.id)
                .where(QaExtractionStaging.source_ref == source_ref)
                .limit(1)
            ).first()
            if exists is None:
                new_sessions.append((source_ref, text))
        stats["sessions"] = len(new_sessions)

        # 2. 分批抽取 → staging(extracted):每批一个 batch_no 供追溯(拍板 4),批内 commit 落进度
        for bi in range(0, len(new_sessions), batch_size):
            batch_no = f"{base_batch_no}_{bi // batch_size}"
            for source_ref, text in new_sessions[bi : bi + batch_size]:
                for pair in extract_qa(_truncate_session(text), llm):
                    db.add(
                        QaExtractionStaging(
                            batch_no=batch_no,
                            source_ref=source_ref,
                            question=pair["question"],
                            answer=pair["answer"],
                            status="extracted",
                        )
                    )
                    stats["extracted"] += 1
            db.commit()

        # 3. 全量 extracted 去重(库内 faq/qa + 批内互重;policy/manual 不作靶子)
        extracted = db.execute(
            select(QaExtractionStaging)
            .where(QaExtractionStaging.status == "extracted")
            .order_by(QaExtractionStaging.id)
        ).scalars().all()
        targets = db.execute(
            select(KnowledgeChunk)
            .where(KnowledgeChunk.content_type.in_(_DEDUPE_TARGET_TYPES))
            .where(KnowledgeChunk.vectorize_status == "done")
        ).scalars().all()
        target_vecs = [embed(_vector_text(c)) for c in targets]
        kept_vecs: list[list[float]] = []
        for row in extracted:
            vec = embed(f"{row.question}\n{row.answer}")
            candidates = target_vecs + kept_vecs
            is_dup = (
                bool(candidates)
                and max(_cosine(vec, tv) for tv in candidates) >= s.kb_dedupe_threshold
            )
            if is_dup:
                row.status = "discarded"
                stats["discarded"] += 1
            else:
                row.status = "kept"
                kept_vecs.append(vec)
                stats["kept"] += 1
        db.commit()

        # 4. kept 入 knowledge_chunks(双写同 builder)
        kept_rows = [r for r in extracted if r.status == "kept"]
        if kept_rows:
            for row in kept_rows:
                db.add(
                    KnowledgeChunk(
                        category=_MINED_CATEGORY,
                        questions=row.question,
                        answer=row.answer,
                        section_path=None,
                        content_type=_MINED_CONTENT_TYPE,
                        is_key_clause=False,
                        vectorize_status="pending",
                    )
                )
            db.commit()
            milvus.ensure_collection(s.embed_dim)
            _vectorize_pending(db, milvus, embed)

    finally:
        db.close()
    return stats


def collect_db_sessions() -> list[tuple[str, str]]:
    """从 messages 表聚合会话:按 conversation.session_id,取 user/assistant 轮(忽略 tool 帧)。"""
    sessions: list[tuple[str, str]] = []
    with SessionLocal() as db:
        convs = db.execute(select(Conversation)).scalars().all()
        for conv in convs:
            msgs = db.execute(
                select(Message)
                .where(
                    Message.conversation_id == conv.id,
                    Message.role.in_(("user", "assistant")),
                )
                .order_by(Message.id)
            ).scalars().all()
            lines = [
                f"{'user' if m.role == 'user' else 'assistant'}: {m.content}" for m in msgs
            ]
            if lines:
                sessions.append((conv.session_id, "\n".join(lines)))
    return sessions


def collect_file_sessions(conversations_dir) -> list[tuple[str, str]]:
    """从 data/conversations/*.md 加载样例对话:整文件为 session_text,source_ref=文件名。"""
    conversations_dir = Path(conversations_dir)
    if not conversations_dir.exists():
        return []
    return [
        (md.name, md.read_text(encoding="utf-8")) for md in sorted(conversations_dir.glob("*.md"))
    ]


def _default_llm() -> Llm:
    from app.core.llm import get_llm

    def _call(prompt: str) -> str:
        return get_llm().invoke(prompt).content

    return _call


def main(argv=None):
    parser = argparse.ArgumentParser(description="从历史对话挖知识入知识库")
    parser.add_argument("--dir", help="从该目录的 *.md 加载会话;缺省读 messages 表")
    args = parser.parse_args(argv)
    sessions = collect_file_sessions(args.dir) if args.dir else collect_db_sessions()
    result = run_dig(sessions, MilvusKB(), embed_query, _default_llm())
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
