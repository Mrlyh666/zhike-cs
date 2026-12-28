"""事件循环不被同步调用冻结的回归测试(2026-12-28 排障)。

ChatOpenAI 首构 / 远程 DB / Langfuse flush 都是 ~30s 的同步调用,曾直接跑在
asyncio 事件循环上把并发请求整体卡死。约定:节点内的同步 I/O 一律
asyncio.to_thread 挪走;本文件用心跳协程验证循环在慢调用期间仍可调度。
"""
import asyncio
import time

import app.agent.nodes as nodes


async def _collect_ticks(during: float) -> list[float]:
    """跑 during 秒的心跳,返回每次心跳的时刻。"""
    ticks: list[float] = []
    deadline = time.perf_counter() + during
    while time.perf_counter() < deadline:
        await asyncio.sleep(0.02)
        ticks.append(time.perf_counter())
    return ticks


async def test_retrieval_node_keeps_loop_alive(monkeypatch):
    """hybrid_search 同步慢(模拟远程检索)时,循环仍能调度心跳协程。"""

    def slow_search(*args, **kwargs):
        time.sleep(0.4)
        return []

    monkeypatch.setattr(nodes, "hybrid_search", slow_search)
    hb = asyncio.ensure_future(_collect_ticks(0.5))
    out = await nodes.retrieval_node({"resolved_query": "退货政策", "raw_message": "x"})
    ticks = await hb
    assert out["evidence"] == []
    # 0.4s 的同步调用若在循环上执行,心跳会整段停摆;线程池执行则照常跳动
    assert len(ticks) >= 5


async def test_logging_node_keeps_loop_alive(monkeypatch):
    """logging 落库同步慢(模拟远程 DB)时,循环仍能调度心跳协程。"""
    import app.db.log as db_log

    def slow_trace(*args, **kwargs):
        time.sleep(0.4)

    monkeypatch.setattr(db_log, "append_trace_row", slow_trace)
    monkeypatch.setattr(db_log, "append_message", lambda *a, **k: None)
    hb = asyncio.ensure_future(_collect_ticks(0.5))
    out = await nodes.logging_node({
        "conversation_id": None, "intent": "售后", "route": "after_sales",
        "fixed_response": "x", "handoff_options": [],
        "response_messages": [],
        "trace": [{"node": "retrieval", "payload": {}}],
    })
    ticks = await hb
    assert out["trace"][0]["node"] == "logging"
    assert len(ticks) >= 5
