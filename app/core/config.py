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

    # ── ch06 分流器增量 ──────────────────────────────────────
    intent_model: str = ""  # 空=单次调用(主模型);非空=低置信度升级重判
    intent_confidence_threshold: float = 0.7  # 升级阈值(< 语义,等于不升级)

    # ── ch07 上下文分层 ──────────────────────────────────────
    model_context_window: int = 18000
    max_output_tokens: int = 2000
    max_user_input_tokens: int = 2000
    tool_result_max_tokens: int = 1200
    rerank_top_k: int = 5
    layer1_ratio: float = 0.7
    max_summary_segments: int = 10
    # ── Ch08 MCP Server 地址(空=不连接,优雅跳过) ──────────────
    mcp_logistics_url: str = ""
    mcp_aftersales_url: str = ""
    # ── Ch09 置信度闸阈值(校准占位:evals/calibrate_gate.py 跑 ch04 评估集后定稿) ──
    evidence_confidence_threshold: float = 0.40
    # ── Ch09 Langfuse(留空=不挂 trace,对话照常) ─────────────────
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "http://localhost:3000"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


def should_escalate(conf: float | None, threshold: float) -> bool:
    """意图识别双层升级判定:解析失败(None)不升级;conf < 阈值才升级。"""
    if conf is None:
        return False
    return conf < threshold


settings = Settings()
