"""多轮上下文(G4):内存会话存储 + token 预算裁剪。

裁剪策略(spec §8):System Prompt 恒保留;从最旧一轮 user/assistant 开始丢,
直到 token 估算 ≤ 预算;永远保留最新一轮——哪怕它自己就超预算(Review Focus 1)。
token 估算用 len(text)//4(spec 约束,跨后端近似)。
"""
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage


def _cost(content) -> int:
    """单条消息 token 粗估;content 非 str(如带 tool_calls 的空 content)按 0。"""
    return len(content) // 4 if isinstance(content, str) else 0


def estimate_tokens(messages: list[BaseMessage]) -> int:
    """粗估 token 数:每条消息 _cost(content) 求和。"""
    return sum(_cost(m.content) for m in messages)


def trim_to_budget(messages: list[BaseMessage], budget: int) -> list[BaseMessage]:
    """按 token 预算裁剪历史,恒留 system(若有)与最新一轮。"""
    if not messages:
        return []

    system: BaseMessage | None = None
    rest = messages
    if isinstance(messages[0], SystemMessage):
        system, rest = messages[0], messages[1:]

    budget_rest = budget - (estimate_tokens([system]) if system else 0)

    kept: list[BaseMessage] = []
    used = 0
    for msg in reversed(rest):
        cost = _cost(msg.content)
        if kept and used + cost > budget_rest:
            break               # 加不下更旧的了,截断
        kept.append(msg)        # 最新一条恒收(Review Focus 1:哪怕自己超预算)
        used += cost
    kept.reverse()

    result: list[BaseMessage] = [system] if system is not None else []
    return result + kept


class SessionStore:
    """最简版会话存储:内存 dict,进程重启即清空。"""

    def __init__(self) -> None:
        self._sessions: dict[str, list[BaseMessage]] = {}

    def append(self, session_id: str, user: str, assistant: str) -> None:
        """一轮对话完成(user 问 + assistant 答都齐了)才入库。"""
        self.append_messages(
            session_id, [HumanMessage(user), AIMessage(assistant)]
        )

    def append_messages(
        self, session_id: str, messages: list[BaseMessage]
    ) -> None:
        """追加任意消息序列;工具交换轮把 AIMessage(tool_calls)/ToolMessage
        也计入内存历史(Ch02 拍板 1)。"""
        self._sessions.setdefault(session_id, []).extend(messages)

    def get_messages(self, session_id: str) -> list[BaseMessage]:
        return list(self._sessions.get(session_id, []))
