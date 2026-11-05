"""Ch07 T0: 预算倒推纯函数测试(transient/fixed/history/层预算/自检)。"""
import pytest


class TestBudgetReverseCompute:
    """从模型窗口倒推历史预算,不写死常量。"""

    def test_transient_formula(self):
        """transient = MAX_USER_INPUT_TOKENS + MAX_OUTPUT_TOKENS + MAX_AGENT_STEPS × max(200, TOOL_RESULT × RERANK_TOP_K × 0.3)"""
        from app.core.budget import compute_transient, Settings
        s = Settings(model_context_window=18000, max_output_tokens=2000,
                     max_user_input_tokens=2000, max_agent_steps=3,
                     tool_result_max_tokens=1200, rerank_top_k=5)
        result = compute_transient(s)
        expected = 2000 + 2000 + (3 * max(200, 1200 * 5 * 0.3))
        assert result == expected

    def test_fixed_formula(self):
        """fixed = system + evidence + summary + safety"""
        from app.core.budget import compute_fixed, Settings
        s = Settings(model_context_window=18000, max_output_tokens=2000,
                     max_user_input_tokens=2000, max_agent_steps=3,
                     tool_result_max_tokens=1200, rerank_top_k=5,
                     kb_chunk_max_chars=500, layer1_ratio=0.7,
                     max_summary_segments=10)
        result = compute_fixed(s)
        assert result > 0

    def test_history_budget(self):
        """history = window - transient - fixed"""
        from app.core.budget import compute_history_budget, compute_transient, compute_fixed, Settings
        s = Settings(model_context_window=18000, max_output_tokens=2000,
                     max_user_input_tokens=2000, max_agent_steps=3,
                     tool_result_max_tokens=1200, rerank_top_k=5,
                     kb_chunk_max_chars=500, layer1_ratio=0.7,
                     max_summary_segments=10)
        result = compute_history_budget(s)
        assert result == s.model_context_window - compute_transient(s) - compute_fixed(s)
        assert result > 0

    def test_layer_budgets(self):
        """层1 = history × LAYER1_RATIO,层2 = history - 层1"""
        from app.core.budget import compute_layer_budgets, compute_history_budget, Settings
        s = Settings(model_context_window=18000, max_output_tokens=2000,
                     max_user_input_tokens=2000, max_agent_steps=3,
                     tool_result_max_tokens=1200, rerank_top_k=5,
                     kb_chunk_max_chars=500, layer1_ratio=0.7,
                     max_summary_segments=10)
        layer1, layer2 = compute_layer_budgets(s)
        history = compute_history_budget(s)
        assert layer1 + layer2 == history
        assert layer1 == history * s.layer1_ratio

    def test_self_check_warns(self):
        """窗口太小 → 警告"""
        from app.core.budget import budget_self_check, Settings
        s = Settings(model_context_window=100, max_output_tokens=2000,
                     max_user_input_tokens=2000, max_agent_steps=3,
                     tool_result_max_tokens=1200, rerank_top_k=5,
                     kb_chunk_max_chars=500, layer1_ratio=0.7,
                     max_summary_segments=10)
        warning = budget_self_check(s)
        assert warning is not None
        assert "上下文预算不足" in warning

    def test_self_check_ok(self):
        """窗口够用 → 无警告"""
        from app.core.budget import budget_self_check, Settings
        s = Settings(model_context_window=18000, max_output_tokens=2000,
                     max_user_input_tokens=2000, max_agent_steps=3,
                     tool_result_max_tokens=1200, rerank_top_k=5,
                     kb_chunk_max_chars=500, layer1_ratio=0.7,
                     max_summary_segments=10)
        assert budget_self_check(s) is None
