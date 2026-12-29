"""Ch05 七节点实现(T2 建骨架桩,T3/T4/T5 逐节点实装)+ Ch06 分流器扩展。

节点职责(spec §6):每个节点返回 state 片段 + 缓冲一条 trace 行
{"node","payload"};trace 由 logging 节点统一 flush 落库(C7)。
"""
import asyncio
import json
import re

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.core.config import Settings, should_escalate, settings
from app.core.llm import get_llm
from app.db.models import Message
from app.db.pool import add_low_confidence_question
from app.db.session import SessionLocal
from app.knowledge.reranker import rerank
from app.knowledge.retriever import RetrievalUnavailable, hybrid_search
from app.prompts.coref_prompt import CORE_PROMPT
from app.prompts.expand_prompt import QUERY_EXPAND_PROMPT
from app.prompts.intent import INTENT_PROMPT

CHITCHAT_TEXT = "您好~我在知客,关于商品、订单、售后都可以问我哦!"
FALLBACK_TEXT = "抱歉,这个问题我暂时处理不了,已为您记录,建议转人工客服"

# 订单号提取正则(spec R7):SO\d{8,} 或 4-12 位纯数字
# 数字边界用 (?<!\d)/(?!\d) 而非 \b——中文-数字连续(「订单1001」)在
# Unicode 模式下 \b 不成立,会漏提取
_SO_RE = re.compile(r"SO\d{8,}")
_NUM_RE = re.compile(r"(?<!\d)\d{4,12}(?!\d)")
# 排除语境:数字紧邻这些词时是价格/年份/数量,不是订单号
_EXCLUDE_NEIGHBORS = ("元", "块", "包", "件", "年", "月", "折", "券", "次")

ORDER_GUIDE_TEXT = "请选择要退款的订单"


async def policy_search_node(state) -> dict:
    """政策条款检索(Ch06 T5 实装,spec §6.5):扩写 → 多查询检索 → 去重合并。

    扩写失败 → 单查询降级(base 查询);RetrievalUnavailable/异常 → 该查询
    跳过(空证据不抛);空结果原样继续(不闸,agent_refund 拿空证据)。
    """
    base = state.get("rewritten_query") or state.get("resolved_query") or state["raw_message"]
    intent = state.get("intent")
    try:
        resp = await get_llm().ainvoke([
            SystemMessage(content=QUERY_EXPAND_PROMPT.format(intent=intent or "退款退货")),
            HumanMessage(content=base),
        ])
        queries = parse_expand_response(resp.content or "") or [base]
    except Exception:
        queries = [base]
    hit_lists = []
    for q in queries:
        try:
            hit_lists.append(hybrid_search(q, top_k=3, rerank_fn=rerank))
        except RetrievalUnavailable:
            continue
        except Exception:
            continue
    merged = merge_hits(hit_lists)
    max_score = max((float(h.get("score") or 0.0) for h in merged
                     if not h.get("score_is_rrf")), default=None)
    return {
        "refund_policy": merged,
        "expansion_queries": queries,
        "trace": [_trace_row("policy_search", {
            "queries": queries, "merged": len(merged), "max_score": max_score})],
    }


async def agent_refund_node(state) -> dict:
    """退款判断收口(Ch06 T6 实装,spec R11):只把「这一单能不能退」交给主力 Agent。

    query 固定带订单数据(order_id/product/status)+政策条款证据;
    _scan_handoff 扫描标记(Agent 说拿不准会带【转人工】)。
    """
    from langgraph.config import get_stream_writer

    from app.agent.agent_loop import run_agent_loop
    from app.tools.registry import TOOLS, get_global_registry, get_global_registry

    order = state.get("refund_order") or {}
    query = (f"订单 {order.get('order_id', '?')}(商品 {order.get('product', '?')})"
             f"状态 {order.get('status', '?')},用户问:能不能退。请根据政策条款判断"
             f"这一单能不能退,给出可否结论与操作指引")
    w = get_stream_writer()
    # 退款路径的证据帧:policy_search 的条款已注入模型上下文(模型照标 [n]),
    # 但 gate 不在退款子流程上,没人发 citations 帧 → 前端 citeItems 为空,
    # 答案里的 [n] 不可点(2026-12-28 用户报告)。对齐 gate 的发送时机:先于 content。
    if state.get("refund_policy"):
        w({"type": "citations", "items": _evidence_items(state["refund_policy"])})
    text, steps, response_messages = await run_agent_loop(
        llm=get_llm(),
        # Ch08: 绑定注册中心只读清单(内置 + MCP);factory 写工具不进清单
        tools=get_global_registry().as_list(),
        history=state.get("messages") or [],
        query=query,
        evidence=state.get("refund_policy") or [],
        writer=w,
        max_steps=settings.max_agent_steps,
        max_output_tokens=settings.max_agent_output_tokens,
        context_budget=settings.max_context_tokens,
        registry=get_global_registry(),  # H3: 经执行引擎
    )
    handoff_options = _scan_handoff(text)
    if handoff_options:
        get_stream_writer()({"type": "handoff", "options": handoff_options})
    return {
        "agent_text": text,
        "agent_steps": steps,
        "response_messages": response_messages,
        "handoff_options": handoff_options,
        "trace": [_trace_row("agent_refund", {"steps": len(steps)})],
    }


async def order_inject_node(state) -> dict:
    """退款路径订单注入(Ch06 T4 实装,spec §6.4):

    resume 路径归一(resolved_query/intent/route)→ 订单号来源
    (resume_order 优先,否则正则提取)→ refund_order;缺号 →
    needs_order_select + order_select 帧 + 引导话术本轮结束。
    """
    from langgraph.config import get_stream_writer

    from app.tools.ecommerce import query_order, query_recent_orders

    resolved = state.get("resume_query") or state.get("resolved_query") or state["raw_message"]
    out: dict = {"resolved_query": resolved, "trace": []}
    if state.get("resume_intent"):
        out["route"] = state["resume_intent"]
        out["intent"] = "退款退货" if state["resume_intent"] == "refund" else "售后"
    order_id = state.get("resume_order") or extract_order_id(resolved)
    mode = "resume" if state.get("resume_order") else "extracted"
    if order_id:
        out["refund_order"] = json.loads(
            await asyncio.to_thread(query_order.invoke, order_id))
        out["needs_order_select"] = False
        out["trace"].append(_trace_row("order_inject", {"mode": mode, "order_id": order_id}))
        return out
    # 缺订单号:选择器
    out["needs_order_select"] = True
    out["refund_order"] = None
    orders = await asyncio.to_thread(query_recent_orders)
    try:
        get_stream_writer()({"type": "order_select",
                             "route": out.get("route", "refund"), "orders": orders})
    except Exception:
        pass  # 节点级调用无图上下文时 writer 不可用,跳过发帧
    out["agent_text"] = ORDER_GUIDE_TEXT
    out["response_messages"] = [
        HumanMessage(content=state["raw_message"]),
        AIMessage(content=ORDER_GUIDE_TEXT),
    ]
    out["trace"].append(_trace_row("order_inject", {"mode": "selector", "orders": len(orders)}))
    return out
COMPLAINT_TEXT = (
    "非常抱歉给您带来不愉快的体验。您可以选择【转人工】让人工客服跟进,"
    "或【建工单】留下问题,我们会尽快处理。"
)

# 手/建单标记(拍板 ⑤:文本标记 → handoff 帧;C14:标记文本保留在原文)
_HANDOFF_MARKERS = {"【转人工】": "human", "【建工单】": "ticket"}

INTENT_LABELS = ["物流", "订单", "商品咨询", "退款退货", "售后", "建工单", "投诉", "闲聊", "其他"]


def _trace_row(node: str, payload: dict) -> dict:
    return {"node": node, "payload": payload}


def _scan_handoff(text: str) -> list[str]:
    return [kind for marker, kind in _HANDOFF_MARKERS.items() if marker in text]


def extract_order_id(query: str) -> str | None:
    """订单号提取:SO\d{8,} 或 4-12 位纯数字且不紧邻价格/年份/数量语境。"""
    m = _SO_RE.search(query)
    if m:
        return m.group(0)
    for m in _NUM_RE.finditer(query):
        window = query[max(0, m.start() - 1): m.end() + 1]
        if any(w in window for w in _EXCLUDE_NEIGHBORS):
            continue
        return m.group(0)
    return None


def parse_expand_response(text: str) -> list[str] | None:
    """扩写输出解析:剥围栏/取 {...};queries 非空截前 3;失败 → None。"""
    if not text or not text.strip():
        return None
    body = text.strip()
    if "```" in body:  # markdown 代码块包裹:取围栏内内容
        body = body.split("```")[1] if body.count("```") >= 2 else body
        body = body.strip()
        if body.lower().startswith("json"):
            body = body[4:].strip()
    start, end = body.find("{"), body.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(body[start:end + 1])
    except (json.JSONDecodeError, ValueError):
        return None
    queries = data.get("queries")
    if not isinstance(queries, list) or not queries:
        return None
    return [str(q) for q in queries[:3]]


def merge_hits(hit_lists: list[list[dict]]) -> list[dict]:
    """多查询检索结果合并去重:chunk_id 优先(id 次之),保首次出现顺序。"""
    seen: set = set()
    merged: list[dict] = []
    for hits in hit_lists:
        for h in hits:
            key = h.get("chunk_id")
            if key is None:
                key = ("id", h.get("id"))
            if key in seen:
                continue
            seen.add(key)
            merged.append(h)
    return merged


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
    try:
        conf = float(data.get("confidence", 0.0))
    except (TypeError, ValueError):
        conf = None
    intent = data.get("intent")
    if intent not in INTENT_LABELS:
        # Ch06 T2:八类外归「其他」(比 None 语义更准);解析异常仍 None
        return "其他", conf
    return intent, conf


async def coref_node(state) -> dict:
    """指代消解+改写合一(Ch06 T1 实装,spec §6.1)。

    LLM 结合最近历史把本轮问题补全成不依赖上下文的完整问题,口语归一成
    标准问法;LLM 异常/JSON 非法 → 降级原样透传(resolved=rewritten=raw)。
    """
    history = "\n".join(
        f"用户:{m.content}" for m in (state.get("messages") or [])[-6:]
    )
    # Ch07 history_ctx:每轮必打(含 LLM 异常降级轮/闲聊兜底轮),fail-silent
    try:
        from app.agent.agent_loop import _get_ctx_logger
        _lg = _get_ctx_logger()
        if _lg is not None:
            _lg.log_history_ctx(
                summary_row=(state.get("summary") or "")[:200],
                window_count=len(state.get("messages") or []),
                tokens=sum(len(str(m.content)) // 4 for m in (state.get("messages") or [])),
                conv_id=state.get("conversation_id") or 0,
            )
    except Exception:
        pass
    try:
        resp = await get_llm().ainvoke([
            SystemMessage(content=CORE_PROMPT.format(history=history)),
            HumanMessage(content=state["raw_message"]),
        ])
        resolved, rewritten = parse_coref_response(resp.content or "")
        if resolved:
            return {
                "resolved_query": resolved,
                "rewritten_query": rewritten or resolved,
                "trace": [_trace_row("coref", {
                    "mode": "llm", "resolved_len": len(resolved),
                    "rewritten": rewritten})],
            }
    except Exception:  # LLM 异常 → 降级透传,不阻塞下游
        pass
    return {
        "resolved_query": state["raw_message"],
        "rewritten_query": state["raw_message"],
        "trace": [_trace_row("coref", {"mode": "passthrough"})],
    }


def parse_coref_response(text: str) -> tuple[str | None, str | None]:
    """模型输出 → (resolved_query, rewritten_query) 容错解析。

    剥 ```json 围栏、取首个 {...} 片段再 parse;resolved 空或畸形输出
    一律归 (None, None) → 调用方降级透传。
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
    resolved = data.get("resolved_query")
    if not resolved or not isinstance(resolved, str):
        return None, None
    rewritten = data.get("rewritten_query")
    return resolved, (rewritten if rewritten else resolved)


def _build_intent_llm(s):
    """intent_model 重判 LLM 构造(测试可桩此函数)。"""
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model=s.intent_model, base_url=s.base_url, api_key=s.api_key)


async def intent_node(state, config=None) -> dict:
    """意图识别(Ch06 T2 升级):八类 + 双层模型。

    主模型 ainvoke → parse → should_escalate 且 intent_model 配置 →
    intent_model 同 prompt 二次 ainvoke 重判,以重判为准(重判解析失败 →
    (None, None) → fallback)。Ch09:意图写进 RunnableConfig.metadata——
    后续 LLM span 全带该元数据,Langfuse 按意图聚合 token 花销。
    """
    s = Settings()
    resp = await get_llm().ainvoke([
        SystemMessage(content=INTENT_PROMPT.format()),
        HumanMessage(content=state["resolved_query"]),
    ])
    intent, conf = parse_intent_response(resp.content or "")
    escalated = False
    if should_escalate(conf, s.intent_confidence_threshold) and s.intent_model:
        resp2 = await _build_intent_llm(s).ainvoke([
            SystemMessage(content=INTENT_PROMPT.format()),
            HumanMessage(content=state["resolved_query"]),
        ])
        intent2, conf2 = parse_intent_response(resp2.content or "")
        intent, conf, escalated = intent2, conf2, True
    if intent:
        if config is not None and isinstance(config.get("metadata"), dict):
            config["metadata"]["intent"] = intent  # 可变字典引用贯穿后续 span
        from app.api.observability_api import notify_langfuse_intent
        notify_langfuse_intent(intent)  # Ch09: handler 归因用(bypass metadata 拷贝)
    return {
        "intent": intent,
        "intent_confidence": conf,
        "trace": [_trace_row("intent", {"intent": intent, "confidence": conf,
                                        "escalated": escalated})],
    }


async def route_node(state) -> dict:
    """分流(纯代码,spec §5.3 路由表 + Ch06 §5.2)。chitchat/complaint 产出话术。"""
    intent = state.get("intent")
    route = {
        "物流": "business", "订单": "business",
        "商品咨询": "knowledge",
        "退款退货": "refund",  # Ch06:退款走确定性子流程
        "售后": "after_sales",  # Ch06:售后走确定性子流程
        "建工单": "ticket",  # Ch08:建工单确认流
        "投诉": "complaint", "闲聊": "chitchat",
    }.get(intent, "fallback")  # 未知/None → fallback(拍板 ④)
    out: dict = {"route": route}
    if route in ("chitchat", "complaint"):
        text = CHITCHAT_TEXT if route == "chitchat" else COMPLAINT_TEXT
        out["fixed_response"] = text
        from langgraph.config import get_stream_writer
        get_stream_writer()({"type": "content", "text": text})
        if route == "complaint":
            out["handoff_options"] = _scan_handoff(text)
            get_stream_writer()({"type": "handoff", "options": out["handoff_options"]})
        # I1 修复:固定话术出口也产 response_messages——history 不丢、messages 落库
        out["response_messages"] = [
            HumanMessage(content=state["resolved_query"]),
            AIMessage(content=text),
        ]
    out["trace"] = [_trace_row("route", {"route": route})]
    return out


async def retrieval_node(state) -> dict:
    """知识检索(T4 实装):强制 RAG(spec §6.4),证据存 state。

    RetrievalUnavailable → 空证据(闸会拦,兜底话术)。
    citations 帧不在此处发——C13 裁决:发出去无法收回,改由 gate 判定通过后发。
    """
    try:
        # 同步检索(内部含同步 LLM 扩写/Milvus/重排)挪线程池:直接在循环上跑
        # 会冻结全服务(2026-12-28 排障:并发请求被卡 30s)
        hits = await asyncio.to_thread(
            hybrid_search, state["resolved_query"], rerank_fn=rerank)
    except RetrievalUnavailable:
        hits = []
    # I3 修复:rerank 降级返 RRF 分(~0.016 量级,与 kb_min_score 不同尺度),
    # 拿它撞阈值会把"重排故障"误判成"证据够"——按检索不可用处理
    # (与 Ch04 query_faq 的 score_is_rrf 判据对齐)。
    degraded = any(h.get("score_is_rrf") for h in hits)
    if degraded:
        hits = []
    evidence_score = (
        max(float(h.get("score") or 0.0) for h in hits) if hits else None
    )
    return {
        "evidence": hits,
        "evidence_score": evidence_score,
        "trace": [_trace_row("retrieval", {
            "hits": len(hits), "max_score": evidence_score,
            "degraded": degraded})],
    }


def gate_passes(evidence: list, evidence_score: float | None,
                threshold: float) -> bool:
    """闸判定(纯函数,spec §6.5 / C2):非空 且 max_score ≥ 阈值。"""
    return bool(evidence) and evidence_score is not None \
        and evidence_score >= threshold


def _evidence_items(evidence: list[dict]) -> list[dict]:
    """citations items 结构(拍板 8):n/chunk_id/section_path/question/answer。"""
    return [
        {"n": i + 1,
         "chunk_id": f.get("chunk_id"),
         "section_path": f.get("section_path") or "",
         "question": f.get("question") or "",
         "answer": f.get("answer") or ""}
        for i, f in enumerate(evidence)
    ]


def compute_evidence_confidence(evidence: list[dict]) -> float:
    """Ch09:evidence_confidence 三信号合成(spec §6)。

    0.5×Top1 相关性分 + 0.3×有效证据数(≥kb_min_score,3 条封顶) + 0.2×Top1-Top2 分差。
    权重为校准占位——evals/calibrate_gate.py 跑 ch04 评估集后定稿(过程记 dev-notes)。
    """
    if not evidence:
        return 0.0
    scores = sorted(
        (float(h.get("score") or 0.0) for h in evidence), reverse=True
    )
    top1 = scores[0]
    top2 = scores[1] if len(scores) > 1 else 0.0
    valid_ratio = min(
        sum(1 for s in scores if s >= settings.kb_min_score) / 3, 1.0
    )
    gap = (top1 - top2) if len(scores) > 1 else 0.0
    return round(0.5 * top1 + 0.3 * valid_ratio + 0.2 * gap, 4)


async def gate_node(state) -> dict:
    """置信度闸(ch09 升级:三信号合成 evidence_confidence;位置不动:检索后/Agent 前)。

    证据够 → citations → agent;弱 → 兜底话术 + 落池(带召回快照) + handoff → logging。
    通过/拦截都写 retrieval_snapshot(飞轮快照尽力回捞)。不发 citations(C13)。
    """
    evidence = state.get("evidence") or []
    from app.db.pool import clip_snapshot
    snapshot = clip_snapshot(evidence)
    confidence = compute_evidence_confidence(evidence)
    threshold = settings.evidence_confidence_threshold
    passed = confidence >= threshold
    from langgraph.config import get_stream_writer
    w = get_stream_writer()
    if passed:
        w({"type": "citations", "items": _evidence_items(evidence)})
        out: dict = {"gate_passed": True, "retrieval_snapshot": snapshot}
    else:
        w({"type": "content", "text": FALLBACK_TEXT})
        try:
            await asyncio.to_thread(
                add_low_confidence_question,
                state["resolved_query"], "证据不足", state.get("conversation_id"),
                source="retrieval_low_conf", retrieved_chunks=evidence)
        except Exception:  # fail-silent:DB 故障不阻塞对话
            pass
        w({"type": "handoff", "options": ["human"]})
        # I1 修复:弱证据出口同样产 response_messages——历史连续、turn 计算正确
        out = {
            "gate_passed": False,
            "retrieval_snapshot": snapshot,
            "response_messages": [
                HumanMessage(content=state["resolved_query"]),
                AIMessage(content=FALLBACK_TEXT),
            ],
        }
    out["trace"] = [_trace_row("gate", {
        "passed": out["gate_passed"], "confidence": confidence,
        "threshold": threshold})]
    return out


async def agent_node(state) -> dict:
    """主力 Agent(T5 实装):ReAct 子循环(spec §7),骨架核心节点。"""
    from langgraph.config import get_stream_writer

    from app.agent.agent_loop import run_agent_loop
    from app.tools.registry import TOOLS, get_global_registry

    # Ch07 验收2:分层渲染历史(层3丢/层2半压/层1原样+超预算挪锚点),
    # 匿名会话/DB 故障退回原样透传
    history = state.get("messages") or []
    new_layer1_from = None
    conv_id = state.get("conversation_id")
    if conv_id is not None:
        try:
            from app.context.render import default_layer1_budget, render_history
            rendered = render_history(
                conv_id,
                state.get("summary_upto") or 0,
                state.get("layer1_from") or 0,
                layer1_budget=default_layer1_budget(),
            )
            if rendered is not None:
                history, new_layer1_from = rendered
        except Exception:
            pass

    text, steps, response_messages = await run_agent_loop(
        llm=get_llm(),
        # Ch08: 绑定注册中心只读清单(内置 + MCP 动态发现);factory 写工具不进清单(C9)
        tools=get_global_registry().as_list(),
        history=history,
        query=state["resolved_query"],
        evidence=state.get("evidence") or [],
        writer=get_stream_writer(),
        max_steps=settings.max_agent_steps,
        max_output_tokens=settings.max_agent_output_tokens,
        context_budget=settings.max_context_tokens,
        summary_block=state.get("summary") or "",
        conv_id=conv_id,
        registry=get_global_registry(),  # H3: 经执行引擎
    )
    handoff_options = _scan_handoff(text)  # C14:标记保留原文,选项另发帧
    w = get_stream_writer()
    if handoff_options:
        w({"type": "handoff", "options": handoff_options})
    out = {
        "agent_text": text,
        "agent_steps": steps,
        "response_messages": response_messages,
        "handoff_options": handoff_options,
        "trace": [_trace_row("agent", {"steps": len(steps)})],
    }
    if new_layer1_from is not None and new_layer1_from != (state.get("layer1_from") or 0):
        out["layer1_from"] = new_layer1_from  # 层1超预算挪锚点只改 id
    return out


_ROLE_MAP = {"human": "user", "ai": "assistant", "system": "system", "tool": "tool"}


def _persist_logging(state) -> dict:
    """logging_node 的同步落库体(跑在线程池,不占事件循环)。

    所有落库 fail-silent(DB 故障不阻塞对话);trace 行由各节点缓冲到此统一写(C7)。
    """
    from app.db.log import append_message, append_trace_row

    conversation_id = state.get("conversation_id")
    summary = {
        "turn": None,
        "intent": state.get("intent"),
        "route": state.get("route"),
        "final": (state.get("agent_text") or state.get("fixed_response")
                  or FALLBACK_TEXT)[:500],
        "handoff": state.get("handoff_options") or [],
    }
    if conversation_id is not None:
        try:
            # turn = 该会话已有 assistant 消息数 + 1
            with SessionLocal() as session:
                turn = (
                    session.query(Message)
                    .filter_by(conversation_id=conversation_id, role="assistant")
                    .count()
                    + 1
                )
        except Exception:  # fail-silent
            turn = 1
        summary["turn"] = turn
    # I4 修复:logging 行先构造,与各节点行一起 flush——它是最后节点,
    # 自己追加的行若不在 flush 序列里就永不落库
    logging_row = _trace_row("logging", {
        "turn": summary["turn"], "final_len": len(summary["final"])})
    for row in [logging_row, *(state.get("trace") or [])]:
        append_trace_row(conversation_id, row["node"], row.get("payload"))
    if conversation_id is not None:
        append_trace_row(conversation_id, "summary", summary)
        for m in state.get("response_messages") or []:
            role = _ROLE_MAP.get(m.type, m.type)  # human/ai → user/assistant
            append_message(conversation_id, role, str(m.content),
                           tool_calls=(
                               [tc.get("name", "") for tc in getattr(m, "tool_calls", [])]
                               if getattr(m, "tool_calls", None) else None
                           ),
                           tool_call_id=getattr(m, "tool_call_id", None))
    return logging_row


async def logging_node(state) -> dict:
    """日志记录(T6 实装):trace 统一 flush 落库 + messages 落库 + 历史入 State。

    同步落库体整体挪线程池(2026-12-28:远程 DB 同步调用会冻结事件循环)。
    """
    logging_row = await asyncio.to_thread(_persist_logging, state)
    # Ch07 摘要触发:落库后异步起摘要任务(不阻塞当前轮),fail-silent
    await _maybe_trigger_summary(state)
    return {
        "messages": list(state.get("response_messages") or []),
        "trace": [logging_row],
    }


async def _maybe_trigger_summary(state) -> None:
    """层2超预算 → asyncio.create_task 起后台摘要;在途则跳过;异常静默。

    层2 消息从 DB 按锚点区间取(State.messages 本轮为空,checkpointer 历史
    不带消息 id,锚点判定必须用落库消息);DB 读取挪线程池。
    """
    from app.context.summary_task import SummarizeTask

    conversation_id = state.get("conversation_id")
    if conversation_id is None:
        return
    try:
        task = SummarizeTask(conversation_id)
        from app.context.render import _load_messages

        rows = await asyncio.to_thread(_load_messages, conversation_id)
        summary_upto = state.get("summary_upto") or 0
        layer1_from = state.get("layer1_from") or 0
        layer2 = [m for m in rows if summary_upto < m["id"] <= layer1_from]
        layer2_tokens = sum(len(str(m["content"])) // 4 for m in layer2)
        _, layer2_budget = _layer_budgets()
        import asyncio as _aio

        if layer2_tokens <= layer2_budget:
            return
        if task.in_flight:
            try:
                from app.agent.agent_loop import _get_ctx_logger
                _lg = _get_ctx_logger()
                if _lg is not None:
                    _lg.log_summary_skip(conv_id=conversation_id, reason="in_flight")
            except Exception:
                pass
            return

        from app.core.llm import get_llm

        async def _run():
            from app.context.summary_task import run_summary_task

            upto = max((state.get("summary_upto") or 0), 0)
            try:
                await run_summary_task(conversation_id, layer2, upto, get_llm())
            finally:
                task.clear_in_flight()

        task.trigger(layer2_tokens, layer2_budget)
        try:
            from app.agent.agent_loop import _get_ctx_logger
            _lg = _get_ctx_logger()
            if _lg is not None:
                _lg.log_summary_trigger(conv_id=conversation_id,
                                        layer2_tokens=layer2_tokens,
                                        budget=layer2_budget)
        except Exception:
            pass
        asyncio.create_task(_run())
    except Exception:  # 摘要触发失败不阻塞主链路
        pass


def _layer_budgets() -> tuple[int, int]:
    """层1/层2 预算,失败返回保守默认(0, 0)→ 不触发。"""
    try:
        from app.core.budget import compute_layer_budgets
        return compute_layer_budgets(settings)
    except Exception:
        return (0, 0)


# ── Ch08 建单确认流 ──────────────────────────────────────────────

_TICKET_CHECK_PROMPT = (
    "你是电商客服,判断用户建工单的信息是否齐全。\n"
    "必填:问题描述(description)。选填:工单类型(ticket_type,默认'商品问题')。\n"
    "返回 JSON:{\"complete\": bool, \"ticket_type\": str, \"description\": str, "
    "\"missing\": [str], \"followup\": str}\n"
    "信息不齐时 complete=false,missing 列出缺的字段,followup 是追问话术。\n"
    "信息齐时 complete=true,ticket_type 和 description 填用户原文(不许编造)。"
)


async def ticket_check_node(state) -> dict:
    """Ch08 建单确认:LLM 核对信息 → 缺则追问 / 齐则 interrupt 等前端确认。

    一个节点内完成 check + interrupt + execute(恢复后从 interrupt 点继续)。
    """
    import json as _json

    from langgraph.config import get_stream_writer

    writer = get_stream_writer()
    query = state.get("resolved_query") or state.get("raw_message") or ""
    conv_id = state.get("conversation_id")

    # LLM 核对
    llm = get_llm()
    resp = await llm.ainvoke([
        SystemMessage(content=_TICKET_CHECK_PROMPT),
        HumanMessage(content=query),
    ])
    try:
        check = _json.loads(resp.content)
    except (_json.JSONDecodeError, TypeError):
        check = {"complete": False, "missing": ["description"], "followup": "请描述一下您遇到的问题"}

    if not check.get("complete"):
        followup = check.get("followup", "请描述一下您遇到的问题")
        writer({"type": "content", "text": followup})
        return {"agent_text": followup, "ticket_check_result": None}

    # 信息齐: 推 preview 帧(check 节点只在首跑执行一次,confirm 节点恢复重跑不重复推)
    writer({"type": "ticket_preview",
            "ticket_type": check.get("ticket_type", "商品问题"),
            "description": check.get("description", "")})
    # 存 check 结果到 state(幂等:interrupt 恢复后不重跑 LLM)
    return {"ticket_check_result": check}


async def ticket_confirm_node(state) -> dict:
    """H2: interrupt + 执行(confirm/cancel)。从 state 取 check 结果(不重跑 LLM)。"""
    import json as _json

    from langgraph.config import get_stream_writer
    from langgraph.types import interrupt

    writer = get_stream_writer()
    conv_id = state.get("conversation_id")
    check = state.get("ticket_check_result") or {}

    # 幂等: 如果已经执行过(有 agent_text),直接返回
    if state.get("agent_text"):
        return {}

    # interrupt(preview 帧已由 check 节点推过,这里只挂起等前端确认)
    preview = {
        "type": "ticket_preview",
        "ticket_type": check.get("ticket_type", "商品问题"),
        "description": check.get("description", ""),
    }
    resume_val = interrupt(preview)

    action = (resume_val or {}).get("action", "cancel")

    if action == "confirm":
        # 执行 create_ticket(allow_write=True 放行)
        from app.tools.executor import ToolEntry, execute_tool
        from app.tools.ticket import make_create_ticket_tool

        tool = make_create_ticket_tool(conv_id or 0)
        entry = ToolEntry(tool=tool, name="create_ticket", source="builtin",
                          permission="write")
        result_text, status, _ = await execute_tool(
            entry,
            {"description": check.get("description", ""),
             "ticket_type": check.get("ticket_type", "商品问题")},
            conversation_id=conv_id, allow_write=True, turn=0,
        )
        # H1 修复: 检查 status, 失败不假成功
        if status != "ok":
            err = ""
            try:
                err = _json.loads(result_text).get("tool_error", "")
            except Exception:
                pass
            reply = f"建单失败: {err or status},请稍后重试或联系人工客服"
            writer({"type": "content", "text": reply})
            return {"agent_text": reply, "ticket_preview": None}
        try:
            data = _json.loads(result_text)
            ticket_no = data.get("ticket_no", "")
        except Exception:
            ticket_no = ""
        reply = f"工单 {ticket_no} 已创建,我们会尽快处理" if ticket_no else "工单已创建"
        writer({"type": "content", "text": reply})
        if ticket_no:
            # Ch09a:结构化工单号帧——前端挂 👍/👎 不靠正则猜文本
            writer({"type": "ticket_created", "ticket_no": int(ticket_no)})
        return {"agent_text": reply, "ticket_preview": None}
    else:
        # cancel: 审计 blocked
        from app.tools.executor import _audit_log
        await _audit_log("create_ticket", "blocked", "用户取消建单",
                         _json.dumps(check, ensure_ascii=False), conv_id, 0)
        writer({"type": "content", "text": "已取消建单"})
        return {"agent_text": "已取消建单", "ticket_preview": None}
