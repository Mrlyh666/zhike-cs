"""后端无关的模型入口:统一 OpenAI 协议,换后端只改 .env,代码不动。"""
from langchain_openai import ChatOpenAI

from app.core.config import Settings


def get_llm() -> ChatOpenAI:
    # 每次现读配置,避免模块级缓存在测试/多环境下拿到过期值(评审 Minor 修正)
    s = Settings()
    return ChatOpenAI(
        model=s.model_name,
        base_url=s.base_url,
        api_key=s.api_key,
    )
