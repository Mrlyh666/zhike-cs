"""知识库配置:无独立单例,全部字段在 app.core.config.Settings(现读,与 Ch02 一致)。

用法:from app.core.config import settings; settings.milvus_uri 等。
"""
from app.core.config import settings  # noqa: F401

__all__ = ["settings"]
