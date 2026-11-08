"""Ch04 两张新表模型:低置信度问题池 + 编造个案台账(照用户 DDL 逐列对齐,ch04-requirements 权威)。"""
from datetime import datetime

from sqlalchemy import (
    JSON,
    BigInteger,
    DateTime,
    Enum,
    ForeignKey,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

# MySQL 上 BIGINT(对齐用户 DDL),sqlite 测试库上用 INTEGER(其主键自增只认 INTEGER PRIMARY KEY)
_BIGINT = BigInteger().with_variant(Integer, "sqlite")


class Base(DeclarativeBase):
    pass


class Faq(Base):
    __tablename__ = "faq"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    question: Mapped[str] = mapped_column(String(255))
    answer: Mapped[str] = mapped_column(Text)
    category: Mapped[str] = mapped_column(String(64))


class Conversation(Base):
    __tablename__ = "conversations"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(String(64), unique=True)
    user: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(Enum("open", "handled"), default="open")
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class Message(Base):
    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    conversation_id: Mapped[int] = mapped_column(ForeignKey("conversations.id"))
    role: Mapped[str] = mapped_column(Enum("user", "assistant", "tool"))
    content: Mapped[str] = mapped_column(Text)
    tool_calls: Mapped[list | None] = mapped_column(JSON, nullable=True)
    tool_call_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    summary: Mapped[str | None] = mapped_column(Text, nullable=True)  # Ch07 摘要覆盖标记
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class Ticket(Base):
    __tablename__ = "tickets"

    ticket_no: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    conversation_id: Mapped[int] = mapped_column(ForeignKey("conversations.id"))
    description: Mapped[str] = mapped_column(Text)
    ticket_type: Mapped[str] = mapped_column(String(64))
    # Ch09: +csat_pending 临时态(用户点未解决待评价);评价提交后回 processing
    status: Mapped[str] = mapped_column(
        Enum("open", "processing", "resolved", "csat_pending"), default="open"
    )
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class CsatSurvey(Base):
    """Ch09 满意度调查独立表(spec §5.1);与 tickets 生命周期解耦,长期留存。

    ticket_id 可空:无工单的闲聊会话也可反馈;FK ON DELETE SET NULL。
    score 由 API 层 pydantic 校验 1-5,模型层不加约束(方便脏数据排查)。
    """

    __tablename__ = "csat_surveys"

    id: Mapped[int] = mapped_column(_BIGINT, primary_key=True, autoincrement=True)
    conversation_id: Mapped[int] = mapped_column(_BIGINT)
    ticket_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("tickets.ticket_no"), nullable=True
    )
    score: Mapped[int] = mapped_column(Integer)
    comment: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class LowConfidenceQuestion(Base):
    """低置信度问题池(用户 DDL 权威);ch09 加召回快照与归并落点两列。"""

    __tablename__ = "low_confidence_questions"

    id: Mapped[int] = mapped_column(_BIGINT, primary_key=True, autoincrement=True)
    # int 对齐现有 conversations.id(FK 同类型同符号;用户拍板 2026-10-29)
    conversation_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("conversations.id"), nullable=True
    )
    raw_question: Mapped[str] = mapped_column(Text)
    source: Mapped[str] = mapped_column(
        Enum("retrieval_low_conf", "self_check", "user_feedback")
    )
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Ch09:落池时召回片段快照(Top5×200字);没走检索为 NULL
    retrieved_chunks: Mapped[list | None] = mapped_column(JSON, nullable=True)
    # Ch09:标准化查重后归并到的缺口行;NULL=尚未处理
    matched_review_id: Mapped[int | None] = mapped_column(_BIGINT, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class ReviewQueue(Base):
    """Ch09 飞轮待审队列(用户 DDL 权威);一行 = 一个去重后的知识缺口。

    查重命中累加 occurrence_count 不新建行;通过后 approved_answer 走 ch03 落库。
    """

    __tablename__ = "review_queue"

    id: Mapped[int] = mapped_column(_BIGINT, primary_key=True, autoincrement=True)
    normalized_question: Mapped[str] = mapped_column(String(512))
    ai_suggested_answer: Mapped[str | None] = mapped_column(Text, nullable=True)
    occurrence_count: Mapped[int] = mapped_column(Integer, default=1)
    review_status: Mapped[str] = mapped_column(
        Enum("待审", "通过", "驳回"), default="待审"
    )
    approved_answer: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), onupdate=func.now()
    )


class EvalRun(Base):
    """Ch09 评估流水线轮次(用户 DDL 权威);一行 = 一轮,按时间连趋势。"""

    __tablename__ = "eval_runs"

    id: Mapped[int] = mapped_column(_BIGINT, primary_key=True, autoincrement=True)
    triggered_by: Mapped[str] = mapped_column(Enum("定时", "手动"), default="定时")
    dataset_size: Mapped[int] = mapped_column(Integer)
    metrics: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class FaithCase(Base):
    """编造个案台账(用户 DDL 权威);一题一行(uk_eval_id),复发退回未解决由写入方维护。"""

    __tablename__ = "faith_cases"

    id: Mapped[int] = mapped_column(_BIGINT, primary_key=True, autoincrement=True)
    eval_id: Mapped[str] = mapped_column(String(16), unique=True)
    bucket: Mapped[str] = mapped_column(String(24))
    query: Mapped[str] = mapped_column(String(512))
    strategy: Mapped[str] = mapped_column(String(24), default="hybrid_rerank")
    answer: Mapped[str] = mapped_column(Text)
    reason: Mapped[str] = mapped_column(Text)
    citations: Mapped[list | None] = mapped_column(JSON, nullable=True)
    judge_model: Mapped[str | None] = mapped_column(String(64), nullable=True)
    status: Mapped[str] = mapped_column(
        Enum("未解决", "已解决", "无需解决"), default="未解决"
    )
    seen_count: Mapped[int] = mapped_column(Integer, default=1)
    first_seen_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    last_seen_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    resolution: Mapped[str | None] = mapped_column(String(300), nullable=True)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


class ConversationTrace(Base):
    """节点级轨迹表(Ch05 spec §9.1):七节点逐节点留痕 + summary 行,验收 1 机器可查。

    节点行由 logging 节点统一 flush(各节点只缓冲进 State.trace,C7);
    payload 存关键产出 JSON(text 列);匿名会话 conversation_id 为 NULL(C8)。
    """

    __tablename__ = "conversation_traces"

    id: Mapped[int] = mapped_column(_BIGINT, primary_key=True, autoincrement=True)
    conversation_id: Mapped[int | None] = mapped_column(_BIGINT, nullable=True)
    node: Mapped[str] = mapped_column(String(64))
    payload: Mapped[str | None] = mapped_column(Text, nullable=True)
    duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class ToolAuditLog(Base):
    """Ch08 工具审计日志(spec §9.3):引擎每次拦截/执行落一条,验收机器可查。

    status: ok / blocked / error / schema_blocked / timeout
    payload 存关键出入参 JSON(text 列),fail-open: 审计写失败不阻塞对话。
    """

    __tablename__ = "tool_audit_logs"

    id: Mapped[int] = mapped_column(_BIGINT, primary_key=True, autoincrement=True)
    conversation_id: Mapped[int | None] = mapped_column(_BIGINT, nullable=True)
    turn: Mapped[int | None] = mapped_column(Integer, nullable=True)
    tool_name: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(24))
    reason: Mapped[str | None] = mapped_column(String(300), nullable=True)
    payload: Mapped[str | None] = mapped_column(Text, nullable=True)
    duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class TopicClassification(Base):
    """Ch10 主题分类结果(用户 DDL 权威);一行 = 一个低置信度问题的归类标签集。

    旁路批量归类落表(实时对话主链路不写);question_id 唯一,重复触发幂等。
    labels 存 17 类里命中的若干个(JSON 数组)。
    """

    __tablename__ = "topic_classifications"

    id: Mapped[int] = mapped_column(_BIGINT, primary_key=True, autoincrement=True)
    question_id: Mapped[int] = mapped_column(
        _BIGINT, ForeignKey("low_confidence_questions.id"), unique=True
    )
    labels: Mapped[list] = mapped_column(JSON)
    classified_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class ConversationSummary(Base):
    """Ch07 分层摘要表:一段一行,只追加,压完的段不再回炉重压。

    layer1_from_msg_id 是摘要覆盖边界:此 id 之前的消息已进摘要;
    summary_upto_msg_id 是摘要覆盖到哪条消息 id;
    seq 是第几段摘要,从 1 开始。
    """

    __tablename__ = "conversation_summaries"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    conversation_id: Mapped[int] = mapped_column(ForeignKey("conversations.id"))
    layer1_from_msg_id: Mapped[int] = mapped_column(BigInteger)
    summary_upto_msg_id: Mapped[int] = mapped_column(BigInteger)
    summary: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    seq: Mapped[int] = mapped_column(Integer, default=1)
