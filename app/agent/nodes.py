"""Ch05 七节点实现(T2 建骨架桩,T3/T4/T5 逐节点实装)。

节点职责(spec §6):每个节点返回 state 片段 + 缓冲一条 trace 行
{"node","payload"};trace 由 logging 节点统一 flush 落库(C7)。
"""
from langchain_core.messages import AIMessage, HumanMessage

CHITCHAT_TEXT = "喵~我在喵帮忙,关于商品、订单、售后都可以问我哦!"
COMPLAINT_TEXT = (
    "非常抱歉给您带来不愉快的体验。您可以选择【转人工】让人工客服跟进,"
    "或【建工单】留下问题,我们会尽快处理。"
)

# 手/建单标记(拍板 ⑤:文本标记 → handoff 帧;C14:标记文本保留在原文)
_HANDOFF_MARKERS = {"【转人工】": "human", "【建工单】": "ticket"}


def _trace_row(node: str, payload: dict) -> dict:
    return {"node": node, "payload": payload}


def _scan_handoff(text: str) -> list[str]:
    return [kind for marker, kind in _HANDOFF_MARKERS.items() if marker in text]


async def coref_node(state) -> dict:
    """指代消解(最简):原样透传(spec §6.1)。"""
    return {
        "resolved_query": state["raw_message"],
        "trace": [_trace_row("coref", {"mode": "passthrough"})],
    }


async def intent_node(state) -> dict:
    """意图识别(T2 桩:不调模型;T3 实装)。"""
    return {
        "intent": None,
        "trace": [_trace_row("intent", {"intent": None})],
    }


async def route_node(state) -> dict:
    """分流(纯代码,spec §5.3 路由表)。chitchat/complaint 产出话术,T2 不命中。"""
    intent = state.get("intent")
    route = {
        "物流": "business", "订单": "business", "售后": "business",
        "商品咨询": "knowledge", "退款退货": "knowledge",
        "投诉": "complaint", "闲聊": "chitchat",
    }.get(intent, "fallback")  # 未知/None → fallback(拍板 ④)
    out: dict = {"route": route}
    text = state.get("fixed_response")
    if route in ("chitchat", "complaint"):
        text = CHITCHAT_TEXT if route == "chitchat" else COMPLAINT_TEXT
        out["fixed_response"] = text
        from langgraph.config import get_stream_writer
        get_stream_writer()({"type": "content", "text": text})
        if route == "complaint":
            out["handoff_options"] = _scan_handoff(text)
            get_stream_writer()({"type": "handoff", "options": out["handoff_options"]})
    out["trace"] = [_trace_row("route", {"route": route})]
    return out


async def retrieval_node(state) -> dict:
    """知识检索(T2 桩:透传;T4 实装强制检索)。"""
    return {"trace": [_trace_row("retrieval", {"stub": True})]}


async def gate_node(state) -> dict:
    """置信度闸(T2 桩:恒过;T4 实装阈值判定)。"""
    return {"gate_passed": True, "trace": [_trace_row("gate", {"passed": True})]}


async def agent_node(state) -> dict:
    """主力 Agent(T2 桩;T5 实装 ReAct 子循环)。"""
    text = "stub agent"
    return {
        "agent_text": text,
        "response_messages": [
            HumanMessage(state["resolved_query"]),
            AIMessage(text),
        ],
        "trace": [_trace_row("agent", {"steps": 0, "stub": True})],
    }


async def logging_node(state) -> dict:
    """日志记录(T2 桩:append 历史 + 占位 trace;T6 实装落库)。"""
    return {
        "messages": list(state.get("response_messages") or []),
        "trace": [_trace_row("logging", {"turn": None, "stub": True})],
    }
