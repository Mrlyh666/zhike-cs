"""Query 改写归一测试:口语模糊问法 → 标准问法(LLM);任何失败回退原 query(fail-open,spec 拍板 4)。"""
import pytest  # noqa: E402

from app.knowledge.query_rewrite import rewrite_query  # noqa: E402


def _llm_returning(text: str):
    return lambda prompt: text


def test_rewrite_normalizes_colloquial():
    assert rewrite_query("这玩意儿咋清洗啊", llm=_llm_returning("保温杯怎么清洗 消毒方式")) == "保温杯怎么清洗 消毒方式"


def test_rewrite_strips_whitespace_and_quotes():
    assert rewrite_query("怎么退货", llm=_llm_returning('  "七天无理由退货流程" \n')) == "七天无理由退货流程"


def test_rewrite_falls_back_when_llm_raises():
    def boom(prompt):
        raise RuntimeError("llm down")

    assert rewrite_query("怎么退货", llm=boom) == "怎么退货"


def test_rewrite_falls_back_on_empty_or_refusal():
    assert rewrite_query("怎么退货", llm=_llm_returning("")) == "怎么退货"
    assert rewrite_query("怎么退货", llm=_llm_returning("   \n  ")) == "怎么退货"
    assert rewrite_query("怎么退货", llm=_llm_returning("抱歉，我无法改写")) == "怎么退货"


def test_rewrite_falls_back_on_multiline_garbage():
    assert rewrite_query("怎么退货", llm=_llm_returning("第一行\n第二行\n第三行")) == "怎么退货"


def test_rewrite_passthrough_empty_input():
    assert rewrite_query("   ", llm=_llm_returning("不该被调用")) == "   "


def test_rewrite_default_llm_used_when_not_injected(monkeypatch):
    """未注入 llm 时走 _default_llm()（LangChain 适配层）；monkeypatch 断言接线正确（不真调模型）。"""
    import app.knowledge.query_rewrite as qr

    monkeypatch.setattr(qr, "_default_llm", lambda: _llm_returning("退货运费谁承担"))
    assert rewrite_query("退货运费是不是我出") == "退货运费谁承担"


def test_default_llm_adapts_langchain_invoke(monkeypatch):
    """_default_llm 把 LangChain 模型(.invoke().content)适配成 callable(prompt)->str 契约。"""
    import app.knowledge.query_rewrite as qr

    class _FakeLC:
        def invoke(self, prompt):
            class _Msg:
                content = "适配后的问法"

            return _Msg()

    monkeypatch.setattr(qr, "get_llm", lambda: _FakeLC())
    assert qr._default_llm()("任意 prompt") == "适配后的问法"
