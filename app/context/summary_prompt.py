"""Ch07 摘要提示词 + 段落拼接(纯 Prompt/数据,行为由标注样例验证代替 TDD)。

摘要要点(spec §6):只提炼事实与诉求,不编造,寒暄不留,几十到一两百字,纯文本输出。
"""
from langchain_core.prompts import PromptTemplate

SUMMARY_PROMPT_TEMPLATE = PromptTemplate.from_template(
    "你是会话摘要助手。阅读下面的客服对话,输出一段纯文本梗概。\n"
    "要求:\n"
    "① 只提炼事实与诉求:问过哪款商品、报过的订单号/手机号、明确诉求、还没解决的问题;\n"
    "② 对话里没出现的内容一个字不许编;\n"
    "③ 寒暄闲聊一律不留;\n"
    "④ 长度控制在几十到一两百字;\n"
    "⑤ 输出纯文本梗概,不加标题、不加序号、不加任何格式。\n\n"
    "对话内容:\n{dialogue}"
)

SUMMARY_HEADER = "此前对话梗概:"


def render_summary_block(segments: list[str], max_segments: int) -> str:
    """把摘要段落拼成挂载用文本块;超过上限丢弃最旧段(滚动丢弃)。

    空/全空白段一律跳过;全部为空返回空串(调用方不挂载空块)。
    """
    from app.context.summary_task import cap_segments

    kept = cap_segments([s for s in segments if s and s.strip()], max_segments)
    if not kept:
        return ""
    return SUMMARY_HEADER + "\n" + "\n".join(f"- {s}" for s in kept)


def build_summary_dialogue(messages: list[dict]) -> str:
    """把层2消息渲染成摘要输入的纯文本对话(role: content 逐行)。"""
    lines = []
    for m in messages:
        role = m.get("role", "user")
        content = (m.get("content") or "").strip()
        if content:
            lines.append(f"{role}: {content}")
    return "\n".join(lines)
