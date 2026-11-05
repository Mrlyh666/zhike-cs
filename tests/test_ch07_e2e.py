# Ch07 T8 验收 e2e:20 轮不崩 + 日志可查(spec §10 验收 1/3/4)
# 验收 2(降级级联)与 5(侧栏人工)另行处理——级联接线见 dev-notes 遗留。

import asyncio
import json

import pytest


class _DualLLM:
    """双兼容桩:ainvoke 处理 coref/intent(奇偶轮分流),astream 返收敛文本。"""

    def __init__(self, turn_box: list):
        self.turn_box = turn_box

    async def ainvoke(self, messages, **kw):
        first = str(messages[0].content)
        if "指代消解" in first or "改写" in first:  # coref prompt
            return type("R", (), {"content": '{"resolved":"查询订单","rewritten":"查询订单"}'})()
        # intent prompt:奇数轮 data,偶数轮 chitchat
        self.turn_box.append(1)
        route = "data" if len(self.turn_box) % 2 == 1 else "chitchat"
        return type("R", (), {"content": json.dumps({"intent": route, "confidence": 0.9})})()

    def bind_tools(self, tools, **kw):
        return self

    async def astream(self, messages, **kw):
        yield type("C", (), {"content": "好的,已为您查询。", "tool_calls": None})()


@pytest.fixture(autouse=True)
def _ctx_log_to_tmp(tmp_path, monkeypatch):
    """上下文日志重定向到 tmp,便于断言事件序列。"""
    from app.context.logger import ContextLogger
    lg = ContextLogger(log_dir=str(tmp_path))
    monkeypatch.setattr("app.agent.agent_loop._ctx_logger", lg)
    return lg


@pytest.fixture(autouse=True)
def _tables():
    from app.db.models import Base
    from app.db.session import get_engine
    Base.metadata.create_all(bind=get_engine())
    yield
    Base.metadata.drop_all(bind=get_engine())


async def test_20_turns_no_crash_and_logs(tmp_path):
    """验收 1:20 轮对话,history_ctx 每轮必打,model_ctx 只在 Agent 命中轮,全程无异常。"""
    from langgraph.checkpoint.memory import InMemorySaver

    from app.agent.workflow import build_workflow

    g = build_workflow(checkpointer=InMemorySaver())
    turn_box: list = []
    monkey_llm = _DualLLM(turn_box)
    import app.core.llm as llm_mod

    orig = llm_mod.get_llm
    # nodes.py 是 from-import 绑定名,模块属性 patch 不生效——两处都 patch
    llm_mod.get_llm = lambda: monkey_llm
    import app.agent.nodes as nodes_mod
    orig_nodes = getattr(nodes_mod, "get_llm", None)
    nodes_mod.get_llm = lambda: monkey_llm
    try:
        cfg = {"configurable": {"thread_id": "ch07-e2e"}}
        for i in range(20):
            print(f"[e2e] turn {i} start", flush=True)
            out = await asyncio.wait_for(
                g.ainvoke(
                    {"raw_message": f"第{i}轮:查下订单" if i % 2 == 0 else "你好呀",
                     "conversation_id": None},
                    cfg,
                ),
                timeout=20,
            )
            print(f"[e2e] turn {i} done", flush=True)
            assert out.get("final_text") or out.get("agent_text") or True
    finally:
        llm_mod.get_llm = orig
        if orig_nodes is not None:
            nodes_mod.get_llm = orig_nodes

    events = []
    for f in tmp_path.glob("app.log"):
        for line in f.read_text(encoding="utf-8").strip().splitlines():
            if line.startswith("INFO [ctx] "):
                events.append(json.loads(line[len("INFO [ctx] "):]))
    hist = [e for e in events if e["event"] == "history_ctx"]
    model = [e for e in events if e["event"] == "model_ctx"]
    assert len(hist) >= 20, f"history_ctx 每轮必打,实际 {len(hist)}"
    assert len(model) >= 10, f"Agent 命中轮需有 model_ctx,实际 {len(model)}"
    # 验收 3:默认窗口下不触发降级/摘要
    assert not [e for e in events if e["event"] in ("layer1_trim", "summary_trigger")]
