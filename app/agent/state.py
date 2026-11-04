"""Ch05 State schema(spec §5.2):图内状态一路贯穿,checkpointer 持久化。"""
from operator import add
from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage


class AgentState(TypedDict, total=False):
    conversation_id: int | None      # 会话行 id(chat.py 前置 ensure_conversation 注入,C8)
    raw_message: str                 # 本轮用户原文(输入)
    resolved_query: str              # 指代消解后(T1 前=原文透传)
    rewritten_query: str | None      # 口语归一(T1 产出,resume 路径可能为 None)
    intent: str | None               # 七类之一;None=解析失败
    intent_confidence: float | None
    route: str | None                # chitchat/complaint/knowledge/business/fallback
    fixed_response: str | None       # 闲聊/投诉固定话术(route 产出)
    evidence: list[dict]             # 知识类检索命中(复用 hybrid_search 行结构)
    evidence_score: float | None     # 闸用:max(score)
    gate_passed: bool
    response_messages: list[BaseMessage]  # 本轮该记入历史的消息序列(logging 消费)
    agent_text: str | None           # Agent 最终回答(agent 产出)
    agent_steps: list[dict]          # 每步 {tool,args,summary},trace 用
    handoff_options: list[str]       # ["human","ticket"] 子集,handoff 帧用
    messages: Annotated[list[BaseMessage], add]  # 历史(C10),checkpointer 持久化
    trace: Annotated[list[dict], add]           # 节点轨迹缓冲,logging 统一 flush 落库(C7)
