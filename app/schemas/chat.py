"""对话接口请求/响应模型。"""
from pydantic import BaseModel


class ChatRequest(BaseModel):
    session_id: str | None = None
    message: str
