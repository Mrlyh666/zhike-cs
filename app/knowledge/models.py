"""知识库 SQLAlchemy 2.x 模型(逐字对齐 ch03-requirements DDL 原文)。

DDL ENUM → str + CheckConstraint(sqlite 兼容);
自关联 FK prev_chunk_id/next_chunk_id ON DELETE SET NULL;
created_at/updated_at server_default=func.now(),updated_at 加 onupdate。
"""
from datetime import datetime

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    String,
    Text,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.db.models import Base


class KnowledgeChunk(Base):
    """知识库 chunk 原文权威源(与 Milvus 集合 knowledge 主键对齐)。"""

    __tablename__ = "knowledge_chunks"
    __table_args__ = (
        # DDL: ENUM('pending','done')
        CheckConstraint(
            "vectorize_status IN ('pending', 'done')",
            name="ck_knowledge_chunks_vectorize_status",
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    # DDL: VARCHAR(255) NOT NULL
    category: Mapped[str] = mapped_column(String(255), index=True)
    # DDL: TEXT NOT NULL
    questions: Mapped[str] = mapped_column(Text)
    # DDL: TEXT NOT NULL
    answer: Mapped[str] = mapped_column(Text)
    # DDL: VARCHAR(512) NULL
    section_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    # DDL: VARCHAR(32) NULL
    content_type: Mapped[str | None] = mapped_column(String(32), nullable=True)
    # DDL: TINYINT(1) NOT NULL DEFAULT 0
    is_key_clause: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    # DDL: BIGINT UNSIGNED NULL, FK → knowledge_chunks.id ON DELETE SET NULL
    prev_chunk_id: Mapped[int | None] = mapped_column(
        ForeignKey("knowledge_chunks.id", ondelete="SET NULL"), nullable=True
    )
    # DDL: BIGINT UNSIGNED NULL, FK → knowledge_chunks.id ON DELETE SET NULL
    next_chunk_id: Mapped[int | None] = mapped_column(
        ForeignKey("knowledge_chunks.id", ondelete="SET NULL"), nullable=True
    )
    # DDL: VARCHAR(64) NULL
    vector_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    # DDL: ENUM('pending','done') NOT NULL DEFAULT 'pending'
    vectorize_status: Mapped[str] = mapped_column(String(16), nullable=False, default="pending", index=True)
    # DDL: DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, server_default=func.now())
    # DDL: DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, server_default=func.now(), onupdate=func.now()
    )


class QaExtractionStaging(Base):
    """历史对话抽 QA 离线中转暂存表:分批抽取、整体去重,保留项入 knowledge_chunks。"""

    __tablename__ = "qa_extraction_staging"
    __table_args__ = (
        # DDL: ENUM('extracted','kept','discarded')
        CheckConstraint(
            "status IN ('extracted', 'kept', 'discarded')",
            name="ck_qa_extraction_staging_status",
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    # DDL: VARCHAR(64) NOT NULL
    batch_no: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    # DDL: VARCHAR(255) NULL
    source_ref: Mapped[str | None] = mapped_column(String(255), nullable=True)
    # DDL: TEXT NOT NULL
    question: Mapped[str] = mapped_column(Text, nullable=False)
    # DDL: TEXT NOT NULL
    answer: Mapped[str] = mapped_column(Text, nullable=False)
    # DDL: ENUM('extracted','kept','discarded') NOT NULL DEFAULT 'extracted'
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="extracted", index=True)
    # DDL: DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, server_default=func.now())
