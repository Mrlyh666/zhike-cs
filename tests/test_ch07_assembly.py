# Ch07 T5: 模型上下文拼装顺序
# 顺序(spec §7): [1]System(人设) → [2]层2 → [3]层1 → [4]Human(用户句) → [5]System(梗概+证据)

import pytest


def test_assembly_order_full():
    """完整链:两条 SystemMessage 保留,层2在层1前,梗概+证据合并挂用户句后。"""
    from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
    from app.context.assemble import assemble_model_context

    layer2 = [HumanMessage(content="旧消息1"), AIMessage(content="旧回复1")]
    layer1 = [HumanMessage(content="新消息2"), AIMessage(content="新回复2")]
    out = assemble_model_context(
        system="人设+红线",
        layer2_msgs=layer2,
        layer1_msgs=layer1,
        user_input="能退吗",
        summary="此前对话梗概:\n- 问过订单2026102888想退款",
        evidence="[证据] 退货政策……",
    )
    # [1] SystemMessage 人设打头
    assert isinstance(out[0], SystemMessage) and out[0].content == "人设+红线"
    # [2] 层2 在 [3] 层1 前
    assert out[1] is layer2[0] and out[2] is layer2[1]
    assert out[3] is layer1[0] and out[4] is layer1[1]
    # [4] HumanMessage 用户句
    assert isinstance(out[5], HumanMessage) and out[5].content == "能退吗"
    # [5] SystemMessage 梗概+证据合并在最后
    assert isinstance(out[5 + 1], SystemMessage)
    assert "此前对话梗概" in out[6].content and "[证据]" in out[6].content
    assert len(out) == 7


def test_assembly_no_summary_no_evidence():
    """梗概和证据都为空 → 不挂载第 [5] 条 SystemMessage。"""
    from langchain_core.messages import SystemMessage, HumanMessage
    from app.context.assemble import assemble_model_context

    out = assemble_model_context(
        system="人设", layer2_msgs=[], layer1_msgs=[],
        user_input="你好", summary="", evidence="",
    )
    assert len(out) == 2
    assert isinstance(out[0], SystemMessage)
    assert isinstance(out[1], HumanMessage)


def test_assembly_summary_only():
    """只有梗概(新会话早期无检索场景不常见,但允许)→ 挂载只有梗概。"""
    from langchain_core.messages import SystemMessage
    from app.context.assemble import assemble_model_context

    out = assemble_model_context(
        system="人设", layer2_msgs=[], layer1_msgs=[],
        user_input="继续", summary="梗概内容", evidence="",
    )
    assert len(out) == 3
    assert isinstance(out[2], SystemMessage) and "梗概内容" in out[2].content
    assert "[证据]" not in out[2].content


def test_assembly_evidence_only():
    """只有证据(首轮无历史梗概)→ 挂载只有证据。"""
    from langchain_core.messages import SystemMessage
    from app.context.assemble import assemble_model_context

    out = assemble_model_context(
        system="人设", layer2_msgs=[], layer1_msgs=[],
        user_input="退货政策是什么", summary="", evidence="[证据] 7天无理由",
    )
    assert len(out) == 3
    assert isinstance(out[2], SystemMessage) and "[证据]" in out[2].content
