"""对话接口请求/响应模型。"""
from pydantic import BaseModel


class ChatRequest(BaseModel):
    session_id: str | None = None
    client_id: str = ""
    message: str = ""
    resume_intent: str | None = None  # refund / after_sales
    resume_order: str | None = None
    resume_query: str | None = None
    resume_ticket: str | None = None  # Ch08: confirm / cancel
