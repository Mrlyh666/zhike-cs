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


# ── B 组:recent-activity(最近对话 + 按天聚合) ────────────────

def _trace(id, ts, intent, tokens):
    """假 trace 对象(结构与 Langfuse SDK 返回对齐:属性访问)。"""
    from types import SimpleNamespace
    from datetime import datetime
    return SimpleNamespace(id=id, timestamp=datetime.fromisoformat(ts),
                           metadata={"intent": intent}, usage={"total": tokens})


def test_recent_activity_groups_by_day(monkeypatch):
    """最近对话列表 + 按天聚合:日期分组/计数/tokens 求和。"""
    import app.api.observability_api as obs
    fake = [
        _trace("t1", "2026-11-09T10:00:00", "商品咨询", 100),
        _trace("t2", "2026-11-09T11:00:00", "商品咨询", 200),
        _trace("t3", "2026-11-10T09:00:00", "物流", 50),
    ]
    monkeypatch.setattr(obs, "_fetch_traces", lambda: fake)
    d = obs._recent_activity()
    assert [t["id"] for t in d["traces"]] == ["t1", "t2", "t3"]
    assert d["by_day"] == [
        {"day": "2026-11-09", "tokens": 300, "count": 2},
        {"day": "2026-11-10", "tokens": 50, "count": 1},
    ]


def test_recent_activity_no_intent_no_usage(monkeypatch):
    """无 intent 元数据 → "未标注";usage 缺失 → 回退 observations 聚合精确 token。"""
    from types import SimpleNamespace
    from datetime import datetime
    import app.api.observability_api as obs
    fake = [SimpleNamespace(id="t9", timestamp=datetime.fromisoformat("2026-11-10T08:00:00"),
                            metadata=None, usage=None)]
    monkeypatch.setattr(obs, "_fetch_traces", lambda: fake)

    class _FakeLF:
        def get_observations(self, trace_id=None):
            from types import SimpleNamespace as NS
            return SimpleNamespace(data=[NS(totalTokens=120), NS(totalTokens=30)])
    monkeypatch.setattr(obs, "_langfuse_client", lambda: _FakeLF())
    d = obs._recent_activity()
    assert d["traces"][0]["intent"] == "未标注"
    assert d["traces"][0]["total_tokens"] == 150  # 120+30 精确回退
    assert d["by_day"][0]["tokens"] == 150


def test_recent_activity_fallback_error_zero(monkeypatch):
    """observations 回退失败 → tokens 记 0,单条失败不影响整体。"""
    from types import SimpleNamespace
    from datetime import datetime
    import app.api.observability_api as obs
    fake = [SimpleNamespace(id="t9", timestamp=datetime.fromisoformat("2026-11-10T08:00:00"),
                            metadata={"intent": "物流"}, usage=None)]
    monkeypatch.setattr(obs, "_fetch_traces", lambda: fake)

    class _BoomLF:
        def get_observations(self, trace_id=None):
            raise RuntimeError("down")
    monkeypatch.setattr(obs, "_langfuse_client", lambda: _BoomLF())
    d = obs._recent_activity()
    assert d["traces"][0]["total_tokens"] == 0
    assert d["by_day"][0]["tokens"] == 0


def test_recent_activity_fail_open(monkeypatch):
    """Langfuse 不可达 → {traces: [], by_day: []},不裸栈。"""
    import app.api.observability_api as obs

    def _boom():
        raise RuntimeError("down")
    monkeypatch.setattr(obs, "_fetch_traces", _boom)
    assert obs._recent_activity() == {"traces": [], "by_day": []}


def test_recent_activity_endpoint_cached(monkeypatch):
    """端点层 60s 缓存:第二次调用不重新拉取。"""
    import time
    import app.api.observability_api as obs
    calls = {"n": 0}

    def fake_fetch():
        calls["n"] += 1
        return []
    monkeypatch.setattr(obs, "_fetch_traces", fake_fetch)
    monkeypatch.setattr(obs, "_recent_cache", {"ts": 0.0, "data": {"traces": [], "by_day": []}})
    obs.recent_activity_endpoint()
    obs.recent_activity_endpoint()
    assert calls["n"] == 1  # 第二次命中缓存
    assert time.time() - obs._recent_cache["ts"] < 60


# ── 并发归因隔离(contextvars,review P2 修复回归) ─────────────

class _IntentSpy:
    def __init__(self, name):
        self.name = name
        self.intents = []

    def set_intent(self, intent):
        self.intents.append(intent)


async def test_contextvar_isolates_concurrent_requests():
    """并发两个请求上下文各绑各的 handler,intent 归因不串号。"""
    import asyncio
    import contextvars
    import app.api.observability_api as obs

    async def one(name, intent):
        spy = _IntentSpy(name)
        obs.set_current_handler(spy)
        await asyncio.sleep(0.01)  # 让出控制权,模拟并发交错
        obs.notify_langfuse_intent(intent)
        return spy

    ctx_a = contextvars.copy_context()
    ctx_b = contextvars.copy_context()
    # 在两个独立 context 里跑,验证读写互不污染
    def _run_a():
        return asyncio.run(one("A", "商品咨询"))
    def _run_b():
        return asyncio.run(one("B", "物流"))

    import concurrent.futures as cf
    with cf.ThreadPoolExecutor(2) as pool:
        ra, rb = list(pool.map(lambda f: f(), [_run_a, _run_b]))
    assert ra.intents == ["商品咨询"] and rb.intents == ["物流"]

    obs.clear_current_handler()


def test_clear_current_handler_stops_notify():
    """finally 清理后 notify 不再写入任何 handler。"""
    import app.api.observability_api as obs
    spy = _IntentSpy("A")
    obs.set_current_handler(spy)
    obs.clear_current_handler()
    obs.notify_langfuse_intent("物流")
    assert spy.intents == []
    assert obs._current_handler.get() is None


def test_notify_fail_open_logs_not_raises(monkeypatch):
    """handler.set_intent 抛错 → warning 不炸(裸 except 改为带日志口径)。"""
    import app.api.observability_api as obs

    class _Boom:
        def set_intent(self, intent):
            raise RuntimeError("lf down")
    obs.set_current_handler(_Boom())
    obs.notify_langfuse_intent("物流")  # 不 raise 即通过
    obs.clear_current_handler()


# ── 回调体 fail-open 保护(review P2:Langfuse 抖动不炸 /chat) ──

class _TraceBoom:
    """span/generation/update/end 全抛异常的桩 trace(模拟 Langfuse 抖动)。"""

    def span(self, **kw):
        raise RuntimeError("lf down")

    def generation(self, **kw):
        raise RuntimeError("lf down")

    def update(self, **kw):
        raise RuntimeError("lf down")

    def end(self):
        raise RuntimeError("lf down")


def _make_cb(monkeypatch):
    """真 LangfuseChatCallback,Langfuse SDK 用抖动桩替换。"""
    import langfuse
    from app.observability.langfuse_handler import LangfuseChatCallback

    class _LFBoom:
        def trace(self, **kw):
            return _TraceBoom()
    monkeypatch.setattr(langfuse, "Langfuse", lambda **kw: _LFBoom())
    return LangfuseChatCallback(public_key="pk", secret_key="sk", host="http://x")


def test_callback_fail_open_all_hooks(monkeypatch):
    """全部回调钩子在 SDK 抖动/空 messages 下不 raise(只 warning)。"""
    import uuid
    cb = _make_cb(monkeypatch)
    rid = uuid.uuid4()
    cb.on_chain_start({}, "hello", run_id=rid, metadata={"langgraph_node": "intent"})
    cb.on_chain_end({}, run_id=rid)
    cb.on_chat_model_start({}, [], run_id=rid)  # 空 messages:曾直接 messages[0] 炸
    cb.on_chat_model_end(None, run_id=rid)
    cb.on_llm_end(None, run_id=rid)
    cb.on_tool_start({}, "args", run_id=rid, run_name="query_order")
    cb.on_tool_end("ok", run_id=rid)


def test_callback_normal_path_still_works(monkeypatch):
    """SDK 正常时回调照常记录(保护不改变正常行为)。"""
    import uuid
    import langfuse
    from app.observability.langfuse_handler import LangfuseChatCallback

    spans_created, ended = [], []

    class _Span:
        def update(self, **kw):
            pass

        def end(self):
            ended.append(True)

    class _Trace:
        def span(self, **kw):
            spans_created.append(kw.get("name"))
            return _Span()

        def generation(self, **kw):
            spans_created.append(kw.get("name"))
            return _Span()

        def update(self, **kw):
            pass

    class _LF:
        def trace(self, **kw):
            return _Trace()
    monkeypatch.setattr(langfuse, "Langfuse", lambda **kw: _LF())
    cb = LangfuseChatCallback(public_key="pk", secret_key="sk", host="http://x")
    rid = uuid.uuid4()
    rid_llm = uuid.uuid4()  # 真实链路 chain 与 chat_model 的 run_id 各自独立
    cb.on_chain_start({}, "q", run_id=rid, metadata={"langgraph_node": "intent"})
    cb.on_chain_end({}, run_id=rid)
    msg = type("M", (), {"content": "hi"})()  # messages 形如 list[list[BaseMessage]]
    cb.on_chat_model_start({"invocation_params": {"model_name": "m"}}, [[msg]],
                           run_id=rid_llm, run_name="llm")
    cb.on_chat_model_end(None, run_id=rid_llm)
    assert "node:intent" in spans_created and "llm" in spans_created
    assert len(ended) == 2
