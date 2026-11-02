"""Ch05 七节点实现(T2 建骨架桩,T3/T4/T5 逐节点实装)。

节点职责(spec §6):每个节点返回 state 片段 + 缓冲一条 trace 行
{"node","payload"};trace 由 logging 节点统一 flush 落库(C7)。
"""
import json

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.core.llm import get_llm
from app.prompts.intent import INTENT_PROMPT

CHITCHAT_TEXT = "喵~我在喵帮忙,关于商品、订单、售后都可以问我哦!"
COMPLAINT_TEXT = (
    "非常抱歉给您带来不愉快的体验。您可以选择【转人工】让人工客服跟进,"
    "或【建工单】留下问题,我们会尽快处理。"
)

# 手/建单标记(拍板 ⑤:文本标记 → handoff 帧;C14:标记文本保留在原文)
_HANDOFF_MARKERS = {"【转人工】": "human", "【建工单】": "ticket"}

INTENT_LABELS = ["物流", "订单", "商品咨询", "退款退货", "售后", "投诉", "闲聊"]


def _trace_row(node: str, payload: dict) -> dict:
    return {"node": node, "payload": payload}


def _scan_handoff(text: str) -> list[str]:
    return [kind for marker, kind in _HANDOFF_MARKERS.items() if marker in text]


def parse_intent_response(text: str) -> tuple[str | None, float | None]:
    """模型输出 → (intent, confidence) 容错解析(Review Focus 3)。

    剥离 ```json 围栏、取首个 {...} 片段再 parse;intent 不在七类或
    畸形输出一律归 (None, None) → 路由 fallback(拍板 ④)。
    """
    if not text or not text.strip():
        return None, None
    body = text.strip()
    if "```" in body:  # markdown 代码块包裹:取围栏内内容
        body = body.split("```")[1] if body.count("```") >= 2 else body
        body = body.strip()
        if body.lower().startswith("json"):
            body = body[4:].strip()
    start, end = body.find("{"), body.rfind("}")
    if start < 0 or end <= start:
        return None, None
    try:
        data = json.loads(body[start:end + 1])
    except (json.JSONDecodeError, ValueError):
        return None, None
    intent = data.get("intent")
    if intent not in INTENT_LABELS:
        return None, None
    try:
        conf = float(data.get("confidence", 0.0))
    except (TypeError, ValueError):
        conf = None
    return intent, conf


async def coref_node(state) -> dict:
    """指代消解(最简):原样透传(spec §6.1)。"""
    return {
        "resolved_query": state["raw_message"],
        "trace": [_trace_row("coref", {"mode": "passthrough"})],
    }


async def intent_node(state) -> dict:
    """意图识别(T3 实装):一次模型调用判七类,输出 JSON(C11)。"""
    resp = await get_llm().ainvoke([
        SystemMessage(content=INTENT_PROMPT.format()),
        HumanMessage(content=state["resolved_query"]),
    ])
    intent, conf = parse_intent_response(resp.content or "")
    return {
        "intent": intent,
        "intent_confidence": conf,
        "trace": [_trace_row("intent", {"intent": intent, "confidence": conf})],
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
