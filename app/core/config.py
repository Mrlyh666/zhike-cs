"""应用配置:模型端点、模型名、密钥、上下文 token 预算,全部来自 .env(OpenAI 协议,后端可换)。"""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    base_url: str = "https://api.deepseek.com/v1"
    model_name: str = "deepseek-chat"
    api_key: str = ""
    max_context_tokens: int = 4096
    db_url: str = "mysql+pymysql://root:root@localhost:3306/mewhelp?charset=utf8mb4"

    # ── ch03 知识库增量 ──────────────────────────────────────
    milvus_uri: str = "http://localhost:19530"
    siliconflow_api_key: str = ""
    embed_model: str = "BAAI/bge-m3"
    embed_dim: int = 1024
    # ── ch04 混合检索增量 ──────────────────────────────────────
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    kb_top_k: int = 3
    kb_min_score: float = 0.55
    kb_dedupe_threshold: float = 0.92
    kb_chunk_max_chars: int = 500
    kb_overlap_chars: int = 80

    # ── ch05 Agent 循环增量 ──────────────────────────────────
    max_agent_steps: int = 5
    max_agent_output_tokens: int = 800

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
