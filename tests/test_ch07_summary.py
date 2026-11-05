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
