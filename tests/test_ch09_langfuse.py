# Ch09 T5: Langfuse 挂接(fail-open)+ intent 进 trace metadata + cost-by-intent

import pytest


def _env(monkeypatch, **kw):
    from app.core.config import Settings
    base = dict(langfuse_public_key="", langfuse_secret_key="", langfuse_host="http://localhost:3000")
    base.update(kw)
    monkeypatch.setattr("app.api.observability_api.Settings", lambda: Settings(**base))


# ── handler 工厂 fail-open(Review Focus 1) ──────────────────

def test_handler_none_when_env_empty(monkeypatch):
    _env(monkeypatch)
    from app.api.observability_api import make_langfuse_handler
    assert make_langfuse_handler() is None


def test_handler_none_when_ctor_raises(monkeypatch):
    """handler 构造抛错 → None + warning,绝不拖挂对话。"""
    _env(monkeypatch, langfuse_public_key="pk", langfuse_secret_key="sk")
    import app.api.observability_api as obs

    def _boom(**kw):
        raise RuntimeError("langfuse down")
    monkeypatch.setattr(obs, "_CallbackHandler", _boom)
    assert obs.make_langfuse_handler() is None


def test_handler_ok_when_env_set(monkeypatch):
    _env(monkeypatch, langfuse_public_key="pk", langfuse_secret_key="sk")
    import app.api.observability_api as obs
    created = {}

    def _fake(**kw):
        created.update(kw)
        return {"handler": True}

    monkeypatch.setattr(obs, "_CallbackHandler", _fake)
    h = obs.make_langfuse_handler(metadata={"session_id": "s1"})
    assert h == {"handler": True}
    assert created["public_key"] == "pk" and created["metadata"]["session_id"] == "s1"


# ── intent 进 trace metadata ────────────────────────────────

async def test_intent_node_writes_metadata():
    """intent_node 经 RunnableConfig 把意图写进 metadata(后续 span 全带,LLM 烧钱可归因)。"""
    from app.agent.nodes import intent_node
    from app.core.llm import get_llm
    import app.core.llm as llm_mod

    class _Stub:
        async def ainvoke(self, messages):
            import json
            from langchain_core.messages import AIMessage
            return AIMessage(content=json.dumps(
                {"intent": "商品咨询", "confidence": 0.9}))

    orig = llm_mod.get_llm
    import app.agent.nodes as nodes_mod
    orig_nodes = nodes_mod.get_llm
    llm_mod.get_llm = lambda: _Stub()
    nodes_mod.get_llm = lambda: _Stub()  # intent_node 走 nodes 绑定,桩控防真实端点漂移
    config = {"metadata": {}}
    try:
        out = await intent_node({"raw_message": "这款猫粮多少钱",
                                 "resolved_query": "这款猫粮多少钱"}, config)
    finally:
        llm_mod.get_llm = orig
        nodes_mod.get_llm = orig_nodes
    assert out["intent"] == "商品咨询"
    assert config["metadata"]["intent"] == "商品咨询"


# ── cost-by-intent 聚合 ─────────────────────────────────────

def test_cost_by_intent_aggregates(monkeypatch):
    import app.api.observability_api as obs
    fake_traces = [
        type("T", (), {"metadata": {"intent": "物流"},
                       "usage": {"total": 100}})(),
        type("T", (), {"metadata": {"intent": "物流"},
                       "usage": {"total": 200}})(),
        type("T", (), {"metadata": {"intent": "闲聊"},
                       "usage": {"total": 50}})(),
    ]
    monkeypatch.setattr(obs, "_fetch_traces", lambda: fake_traces)
    out = obs.cost_by_intent()
    by = {r["intent"]: r for r in out}
    assert by["物流"]["total_tokens"] == 300 and by["物流"]["req_count"] == 2
    assert by["闲聊"]["total_tokens"] == 50


def test_cost_by_intent_unreachable_empty(monkeypatch):
    """Langfuse API 不可达 → 空表,不阻塞页面。"""
    import app.api.observability_api as obs

    def _boom():
        raise RuntimeError("down")
    monkeypatch.setattr(obs, "_fetch_traces", _boom)
    assert obs.cost_by_intent() == []
