"""应用配置:模型端点、模型名、密钥、上下文 token 预算,全部来自 .env(OpenAI 协议,后端可换)。"""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    base_url: str = "https://api.deepseek.com/v1"
    model_name: str = "deepseek-chat"
    api_key: str = ""
    max_context_tokens: int = 4096
    db_url: str = "mysql+pymysql://root:root@localhost:3306/mewhelp?charset=utf8mb4"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
