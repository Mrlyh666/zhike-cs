"""Task 1: get_llm() 从 .env 读取后端无关配置,构造 ChatOpenAI。"""
import os


def test_get_llm_reads_env(monkeypatch):
    monkeypatch.setenv("BASE_URL", "https://api.example.com/v1")
    monkeypatch.setenv("MODEL_NAME", "test-model")
    monkeypatch.setenv("API_KEY", "sk-test")
    from app.core.llm import get_llm

    llm = get_llm()
    assert type(llm).__name__ == "ChatOpenAI"
    assert llm.model_name == "test-model"


def test_settings_default_budget(monkeypatch):
    monkeypatch.setenv("BASE_URL", "https://api.example.com/v1")
    monkeypatch.setenv("MODEL_NAME", "test-model")
    monkeypatch.setenv("API_KEY", "sk-test")
    monkeypatch.delenv("MAX_CONTEXT_TOKENS", raising=False)
    from app.core.config import Settings

    s = Settings()
    assert s.max_context_tokens == 4096
