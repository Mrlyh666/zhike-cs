"""工单工具:make_create_ticket_tool 闭包工厂——写 tickets 表并标记会话 handled。

conversation_id 通过闭包注入,不进 args_schema(模型不可见,spec §8)。
"""
import json
from typing import Any

from langchain_core.tools import BaseTool, tool
from sqlalchemy.orm import Session

from app.db.log import mark_handled
from app.db.models import Ticket
from app.db.session import SessionLocal


def _to_json(data: dict[str, Any]) -> str:
    return json.dumps(data, ensure_ascii=False)


def make_create_ticket_tool(conversation_id: int) -> BaseTool:
    """创建绑定到指定会话的 create_ticket 工具。"""

    @tool
    def create_ticket(description: str, ticket_type: str) -> str:
        """为用户创建工单;description 描述问题,ticket_type 为工单类型。"""
        with SessionLocal() as session:  # type: Session
            ticket = Ticket(
                conversation_id=conversation_id,
                description=description,
                ticket_type=ticket_type,
                status="open",
            )
            session.add(ticket)
            session.commit()
            ticket_no = ticket.ticket_no
        mark_handled(conversation_id)
        return _to_json({"ticket_no": ticket_no, "status": "open"})

    return create_ticket
