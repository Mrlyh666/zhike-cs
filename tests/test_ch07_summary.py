# Ch07 T3: 摘要任务(触发+在途守卫+段落上限)

import asyncio
import pytest


def test_summarize_skip_when_in_flight():
    """在途守卫:摘要已在跑 → 层2超预算也不触发新任务。"""
    from app.context.summary_task import SummarizeTask
    t = SummarizeTask(1)
    t.in_flight = True
    asyncio.run(t.trigger(3000, 2000))
    assert t.in_flight is True  # 未新增 task


def test_summarize_trigger_when_not_in_flight():
    """不在途 + 层2超预算 → 触发摘要任务。"""
    from app.context.summary_task import SummarizeTask
    t = SummarizeTask(2)
    assert t.in_flight is False
    asyncio.run(t.trigger(3000, 2000))
    assert t.in_flight is True


def test_summarize_no_trigger_when_under_budget():
    """层2 没超预算 → 不触发。"""
    from app.context.summary_task import SummarizeTask
    t = SummarizeTask(3)
    asyncio.run(t.trigger(1000, 2000))
    assert t.in_flight is False


def test_summarize_segment_limit():
    """段落上限:超过 MAX_SUMMARY_SEGMENTS 丢弃最旧段。"""
    from app.core.config import Settings
    from app.context.summary_task import cap_segments
    s = Settings()
    segments = ["段1", "段2", "段3", "段4", "段5", "段6", "段7", "段8", "段9", "段10", "段11"]
    kept = cap_segments(segments, s.max_summary_segments)
    assert len(kept) == s.max_summary_segments
    assert kept[0] == "段2"  # 丢弃最旧段1
    assert kept[-1] == "段11"


def test_render_summary_block_joins_segments():
    """拼接格式:header + 每段一行 '- 段'。"""
    from app.context.summary_prompt import render_summary_block, SUMMARY_HEADER
    block = render_summary_block(["问过订单2026102888想退款", "报过手机号13800138000查物流"], 10)
    assert block.startswith(SUMMARY_HEADER)
    assert "- 问过订单2026102888想退款" in block
    assert "- 报过手机号13800138000查物流" in block


def test_render_summary_block_drops_oldest_when_over_cap():
    """拼接时超过上限丢弃最旧段。"""
    from app.context.summary_prompt import render_summary_block
    segs = [f"段{i}" for i in range(1, 13)]  # 12 段
    block = render_summary_block(segs, 10)
    assert "- 段1\n" not in block   # 最旧段被丢(按行边界断言,避免"段1"误匹配"段10")
    assert "- 段12" in block        # 最新段保留


def test_render_summary_block_empty_returns_empty():
    """空段/全空白 → 空串(调用方不挂载空块)。"""
    from app.context.summary_prompt import render_summary_block
    assert render_summary_block([], 10) == ""
    assert render_summary_block(["", "  "], 10) == ""


def test_build_summary_dialogue_lines():
    """摘要输入渲染:role: content 逐行,空 content 跳过。"""
    from app.context.summary_prompt import build_summary_dialogue
    msgs = [
        {"role": "user", "content": "你好"},
        {"role": "assistant", "content": "您好,请问有什么可以帮您?"},
        {"role": "user", "content": ""},
        {"role": "tool", "content": "[tool result]"},
    ]
    out = build_summary_dialogue(msgs)
    assert out == "user: 你好\nassistant: 您好,请问有什么可以帮您?\ntool: [tool result]"
