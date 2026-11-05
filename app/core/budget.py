"""Ch07 T0: 预算倒推纯函数(从模型窗口倒推历史预算)。

公式:history = window - transient - fixed
层1 = history × LAYER1_RATIO,层2 = history - 层1
"""
from app.core.config import Settings


def compute_transient(s: Settings) -> int:
    """ReAct 瞬时峰值:用户输入 + 输出 + 工具结果 × 步数。"""
    tool_per_step = max(200, s.tool_result_max_tokens * s.rerank_top_k * 0.3)
    return s.max_user_input_tokens + s.max_output_tokens + (s.max_agent_steps * tool_per_step)


def compute_fixed(s: Settings) -> int:
    """固定开销:system + evidence + summary + safety。"""
    system = 300
    evidence = s.kb_chunk_max_chars * s.rerank_top_k * 0.5
    summary = 300
    safety = 200
    return system + int(evidence) + summary + safety


def compute_history_budget(s: Settings) -> int:
    """历史预算 = 窗口 - transient - fixed。"""
    return s.model_context_window - compute_transient(s) - compute_fixed(s)


def compute_layer_budgets(s: Settings) -> tuple[int, int]:
    """(层1, 层2) = (history × ratio, history - 层1)。"""
    history = compute_history_budget(s)
    layer1 = int(history * s.layer1_ratio)
    return layer1, history - layer1


def budget_self_check(s: Settings) -> str | None:
    """启动自检:transient + fixed > window → 警告,否则 None。"""
    if compute_transient(s) + compute_fixed(s) > s.model_context_window:
        return "上下文预算不足"
    return None
