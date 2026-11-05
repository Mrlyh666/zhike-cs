# Ch07 T6: 上下文可观测日志
# 格式(spec §8): INFO [ctx] {json},事件: model_ctx/history_ctx/layer1_trim/summary_*

import json
import pytest


@pytest.fixture()
def ctx_logger(tmp_path):
    from app.context.logger import ContextLogger
    return ContextLogger(log_dir=str(tmp_path))


def _last_event(log_path) -> dict:
    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    payload = lines[-1]
    assert payload.startswith("INFO [ctx] ")
    return json.loads(payload[len("INFO [ctx] "):])


def test_log_model_ctx(ctx_logger):
    ctx_logger.log_model_ctx(summary="梗概", window_count=7, tokens=1234, conv_id=5, msg_ids=[1, 2, 3])
    event = _last_event(ctx_logger.log_path)
    assert event["event"] == "model_ctx"
    assert event["summary"] == "梗概"
    assert event["window_count"] == 7
    assert event["tokens"] == 1234


def test_log_history_ctx(ctx_logger):
    ctx_logger.log_history_ctx(summary_row="问过订单想退款", window_count=4, tokens=800, conv_id=5)
    event = _last_event(ctx_logger.log_path)
    assert event["event"] == "history_ctx"
    assert event["summary_row"] == "问过订单想退款"


def test_log_layer1_trim(ctx_logger):
    ctx_logger.log_layer1_trim(conv_id=5, from_msg=10, new_from=14, tokens_before=5000, tokens_after=4200)
    event = _last_event(ctx_logger.log_path)
    assert event["event"] == "layer1_trim"
    assert event["new_from"] == 14


def test_log_summary_lifecycle(ctx_logger):
    """摘要任务全生命周期留痕: trigger → start → done / skip / fail。"""
    ctx_logger.log_summary_trigger(conv_id=5, layer2_tokens=2000, budget=1500)
    ctx_logger.log_summary_start(conv_id=5, seq=1, from_msg=2, upto_msg=14)
    ctx_logger.log_summary_done(conv_id=5, seq=1, upto_msg=14, tokens=120, elapsed_ms=350)
    ctx_logger.log_summary_skip(conv_id=6, reason="in_flight")
    ctx_logger.log_summary_fail(conv_id=7, seq=2, error="llm timeout")

    lines = ctx_logger.log_path.read_text(encoding="utf-8").strip().splitlines()
    events = [json.loads(l[len("INFO [ctx] "):])["event"] for l in lines]
    assert events == ["summary_trigger", "summary_start", "summary_done", "summary_skip", "summary_fail"]


def test_log_json_parseable_all_events(ctx_logger):
    """所有事件行都是合法 JSON(验收 4 grep/机器解析)。"""
    ctx_logger.log_model_ctx(summary="s", window_count=1, tokens=10, conv_id=1, msg_ids=[])
    ctx_logger.log_history_ctx(summary_row="", window_count=0, tokens=0, conv_id=1)
    for line in ctx_logger.log_path.read_text(encoding="utf-8").strip().splitlines():
        assert line.startswith("INFO [ctx] ")
        json.loads(line[len("INFO [ctx] "):])
