# Ch10 T2: LLM 多标签预标测试(全桩,不触真实 LLM)
import json


class _Resp:
    def __init__(self, content):
        self.content = content


class _StubLLM:
    """预设 content 桩:str 每次返同一内容;list 按调用次序取(多条问题用)。"""

    def __init__(self, content):
        self._contents = list(content) if isinstance(content, (list, tuple)) else [content]
        self.prompts: list[str] = []

    async def ainvoke(self, prompt, **kw):
        self.prompts.append(prompt)
        content = self._contents.pop(0) if len(self._contents) > 1 else self._contents[0]
        return _Resp(content)


def test_prelabel_filters_out_of_range_labels():
    """越界标签过滤:「退款」非术语表类,只留合法标签。"""
    from app.topics.labeling import prelabel
    stub = _StubLLM(json.dumps(["退换货", "退款"], ensure_ascii=False))
    assert prelabel(["这个能退吗"], llm=stub) == [["退换货"]]


def test_prelabel_all_out_of_range_falls_back_other():
    """全部越界 → 过滤后 0 命中 → 兜底 ["其他"]。"""
    from app.topics.labeling import prelabel
    stub = _StubLLM(json.dumps(["退款", "发货"], ensure_ascii=False))
    assert prelabel(["这个能退吗"], llm=stub) == [["其他"]]


def test_prelabel_empty_array_falls_back_other():
    """桩返回空数组 → 兜底 ["其他"]。"""
    from app.topics.labeling import prelabel
    stub = _StubLLM("[]")
    assert prelabel(["今天天气怎么样"], llm=stub) == [["其他"]]


def test_prelabel_keeps_valid_multi_labels():
    """合法多标签原样保留(保序、不增不减)。"""
    from app.topics.labeling import prelabel
    stub = _StubLLM(json.dumps(["尺码", "退换货"], ensure_ascii=False))
    assert prelabel(["衣服买大了,想退"], llm=stub) == [["尺码", "退换货"]]


def test_prelabel_dedupes_repeated_labels():
    """重复标签去重保序。"""
    from app.topics.labeling import prelabel
    stub = _StubLLM(json.dumps(["尺码", "尺码", "退换货"], ensure_ascii=False))
    assert prelabel(["衣服买大了,想退"], llm=stub) == [["尺码", "退换货"]]


def test_prelabel_strips_markdown_code_block():
    """JSON 带 markdown 代码块包裹 → 正确剥壳。"""
    from app.topics.labeling import prelabel
    stub = _StubLLM('```json\n["发票"]\n```')
    assert prelabel(["发票丢了能补开吗"], llm=stub) == [["发票"]]


def test_prelabel_bad_json_falls_back_other():
    """LLM 返回非 JSON → 兜底 ["其他"],不抛错。"""
    from app.topics.labeling import prelabel
    stub = _StubLLM("这个真没法分")
    assert prelabel(["某问题"], llm=stub) == [["其他"]]


def test_prelabel_prompt_contains_taxonomy_iron_rule_and_boundaries():
    """Prompt 口径:17 类术语表 + BOUNDARY_RULES + 铁律 + 只输出 JSON 数组。"""
    from app.topics.labeling import IRON_RULE, prelabel
    from app.topics.taxonomy import BOUNDARY_RULES, LABELS, TAXONOMY
    stub = _StubLLM("[]")
    prelabel(["测试问题"], llm=stub)
    prompt = stub.prompts[0]
    for label in LABELS:
        assert label in prompt, f"Prompt 缺类: {label}"
    for entry in TAXONOMY:
        assert entry["boundary"] in prompt, f"缺边界说明: {entry['label']}"
    assert BOUNDARY_RULES in prompt
    assert IRON_RULE in prompt
    assert "JSON 数组" in prompt


def test_prelabel_default_llm_is_get_llm(monkeypatch):
    """不传 llm 默认走 get_llm()(桩掉验证默认路径,不触真实端点)。"""
    import app.topics.labeling as labeling
    stub = _StubLLM(json.dumps(["支付"], ensure_ascii=False))
    monkeypatch.setattr(labeling, "get_llm", lambda: stub)
    assert labeling.prelabel(["支付失败了"]) == [["支付"]]
    assert len(stub.prompts) == 1
