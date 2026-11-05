"""Ch07 模型上下文拼装(spec §7):固定顺序调模型前组装。

[1] SystemMessage: 人设+红线(固定打头)
[2] 层2 截短对话(半压形态)
[3] 层1 原文对话
[4] HumanMessage: 用户当前句
[5] SystemMessage: 早期梗概 + 检索证据块(挂用户句后,[1]和[5]保持两条)
"""
from langchain_core.messages import SystemMessage, HumanMessage, BaseMessage

EVIDENCE_HEADER = "相关证据:"


def _merge_summary_evidence(summary: str, evidence: str) -> str:
    """梗概 + 证据拼成第 [5] 条 SystemMessage 内容;两者都空返回空串。"""
    parts = [p for p in (summary.strip(), evidence.strip()) if p]
    return "\n\n".join(parts)


def assemble_model_context(
    system: str,
    layer2_msgs: list[BaseMessage],
    layer1_msgs: list[BaseMessage],
    user_input: str,
    summary: str,
    evidence: str,
) -> list[BaseMessage]:
    """拼装顺序:[1]system → [2]层2 → [3]层1 → [4]用户句 → [5]梗概+证据。"""
    msgs: list[BaseMessage] = [SystemMessage(content=system)]
    msgs.extend(layer2_msgs)
    msgs.extend(layer1_msgs)
    msgs.append(HumanMessage(content=user_input))
    combined = _merge_summary_evidence(summary, evidence)
    if combined:
        msgs.append(SystemMessage(content=combined))
    return msgs
