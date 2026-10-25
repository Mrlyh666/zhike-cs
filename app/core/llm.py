"""后端无关的模型入口:统一 OpenAI 协议,换后端只改 .env,代码不动。"""
from langchain_openai import ChatOpenAI

from app.core.config import settings


def get_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=settings.model_name,
        base_url=settings.base_url,
        api_key=settings.api_key,
    )
