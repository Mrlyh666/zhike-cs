"""Ch07 上下文可观测日志(spec §8):INFO [ctx] {json},grep/机器解析友好。

事件: model_ctx(主力 Agent 每轮) / history_ctx(coref+intent 每轮必打) /
layer1_trim(层1降级) / summary_trigger|start|done|skip|fail(摘要留痕)。
"""
import json
import pathlib
import threading

_PREFIX = "INFO [ctx] "


class ContextLogger:
    """上下文日志写入器:每事件一行 JSON,线程安全(摘要任务在后台线程跑)。"""

    def __init__(self, log_dir: str = "log"):
        self._dir = pathlib.Path(log_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self._dir / "app.log"
        self._lock = threading.Lock()

    def _write(self, event: str, **data) -> None:
        payload = {"event": event, **data}
        line = _PREFIX + json.dumps(payload, ensure_ascii=False)
        with self._lock, self.log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    # ── 每轮调模型前 ─────────────────────────────────────────
    def log_model_ctx(self, summary: str, window_count: int, tokens: int,
                      conv_id: int, msg_ids: list) -> None:
        """主力 Agent 每轮:摘要全文 + 滑窗窗口条数 + tokens 估算。"""
        self._write("model_ctx", conv_id=conv_id, summary=summary,
                    window_count=window_count, tokens=tokens, msg_ids=msg_ids)

    def log_history_ctx(self, summary_row: str, window_count: int, tokens: int,
                        conv_id: int) -> None:
        """coref/intent 共用,每轮必打(含闲聊兜底轮)。"""
        self._write("history_ctx", conv_id=conv_id, summary_row=summary_row,
                    window_count=window_count, tokens=tokens)

    # ── 降级/摘要留痕 ────────────────────────────────────────
    def log_layer1_trim(self, conv_id: int, from_msg: int, new_from: int,
                        tokens_before: int, tokens_after: int) -> None:
        self._write("layer1_trim", conv_id=conv_id, from_msg=from_msg,
                    new_from=new_from, tokens_before=tokens_before,
                    tokens_after=tokens_after)

    def log_summary_trigger(self, conv_id: int, layer2_tokens: int, budget: int) -> None:
        self._write("summary_trigger", conv_id=conv_id,
                    layer2_tokens=layer2_tokens, budget=budget)

    def log_summary_start(self, conv_id: int, seq: int, from_msg: int, upto_msg: int) -> None:
        self._write("summary_start", conv_id=conv_id, seq=seq,
                    from_msg=from_msg, upto_msg=upto_msg)

    def log_summary_done(self, conv_id: int, seq: int, upto_msg: int,
                         tokens: int, elapsed_ms: int) -> None:
        self._write("summary_done", conv_id=conv_id, seq=seq, upto_msg=upto_msg,
                    tokens=tokens, elapsed_ms=elapsed_ms)

    def log_summary_skip(self, conv_id: int, reason: str) -> None:
        self._write("summary_skip", conv_id=conv_id, reason=reason)

    def log_summary_fail(self, conv_id: int, seq: int, error: str) -> None:
        self._write("summary_fail", conv_id=conv_id, seq=seq, error=error)
