"""幂等灌 faq 测试数据:python -m app.db.seed。

必须含"退货政策"条目;故意不含任何"邮费"条目(验收 3 依赖此缺口)。
"""
from pathlib import Path

from sqlalchemy.orm import Session

from app.db.models import Base, Conversation, Faq, Message
from app.db.session import SessionLocal, engine

FAQ_ROWS = [
    {"question": "退货政策是什么?", "answer": "自签收之日起 7 天内可无理由退货,商品需保持原包装不影响二次销售。", "category": "退货"},
    {"question": "如何申请退款?", "answer": "在订单详情页点击\"申请售后\",选择退款原因后提交,1-3 个工作日内处理。", "category": "售后"},
    {"question": "订单多久可以发货?", "answer": "现货商品 48 小时内发货,预售商品以页面标注时间为准。", "category": "订单"},
    {"question": "如何联系人工客服?", "answer": "工作日 9:00-21:00 可在本对话中输入\"转人工\"接入人工客服。", "category": "其他"},
]


def seed(session: Session | None = None) -> None:
    """faq 表已有数据则跳过,保证幂等。"""
    own = session is None
    if own:
        Base.metadata.create_all(engine)
        session = SessionLocal()
    try:
        assert session is not None
        count = session.query(Faq).count()
        if count > 0:
            print(f"faq 已有 {count} 条数据,跳过灌数")
            if own:
                session.commit()
            return
        session.add_all([Faq(**row) for row in FAQ_ROWS])
        session.commit()
        print(f"灌入 {len(FAQ_ROWS)} 条 faq 测试数据")
    finally:
        if own:
            session.close()


def seed_conversations(dir: Path | None = None, session: Session | None = None) -> dict:
    """幂等灌演示对话:把 .md(user:/assistant: 行)灌进 conversations+messages。

    一份文件 = 一个 Conversation(session_id=文件 stem, user="seed", status="open");
    session_id 已存在则整份跳过;非 user:/assistant: 前缀的行忽略(与 collect_db_sessions
    忽略 tool 帧一致),空内容行跳过。返回 {seeded, skipped}。
    """
    docs_dir = Path(dir) if dir is not None else Path("data/conversations")
    own = session is None
    if own:
        Base.metadata.create_all(engine)
        session = SessionLocal()
    stats = {"seeded": 0, "skipped": 0}
    try:
        for md_file in sorted(docs_dir.glob("*.md")):
            session_id = md_file.stem
            if session.query(Conversation).filter_by(session_id=session_id).first():
                stats["skipped"] += 1
                continue
            conv = Conversation(session_id=session_id, user="seed", status="open")
            session.add(conv)
            session.flush()
            for line in md_file.read_text(encoding="utf-8").splitlines():
                if line.startswith("user: "):
                    content = line[len("user: "):].strip()
                    if content:
                        session.add(Message(conversation_id=conv.id, role="user", content=content))
                elif line.startswith("assistant: "):
                    content = line[len("assistant: "):].strip()
                    if content:
                        session.add(Message(conversation_id=conv.id, role="assistant", content=content))
            stats["seeded"] += 1
        session.commit()
    finally:
        if own:
            session.close()
    return stats


if __name__ == "__main__":
    seed()
