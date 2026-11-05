"""Ch05 七节点 + Ch06 退款三节点图定义:build_workflow(checkpointer) → 编译后的图。

拓扑(spec §5.1,T2 Ruling 修正 + Ch06 扩展):
START 条件边(resume_intent ∈ {refund, after_sales} → 直达 order_inject,否则 coref);
coref→intent→route,route_next 分流;knowledge→retrieval→gate(gate 条件边:过→agent、
弱→logging);business/fallback→agent→logging;refund/after_sales→order_inject→
(needs_order_select→logging / 否则 policy_search→agent_refund→logging);
固定话术出口(chitchat/complaint)→logging→END——所有出口统一过 logging 做
trace flush + 历史落库(C7)。
"""
from langgraph.graph import END, START, StateGraph

from app.agent import nodes
from app.agent.state import AgentState


def start_next(state: AgentState) -> str:
    """START 条件边:resume 请求(refund/after_sales)直达 order_inject 续退款流程,
    不重跑 coref/intent;Ch08 resume_ticket 直达 ticket_check;普通请求走 coref。"""
    if state.get("resume_intent") in ("refund", "after_sales"):
        return "order_inject"
    if state.get("resume_ticket") in ("confirm", "cancel"):
        return "ticket_check"  # Ch08: 建单确认恢复
    return "coref"


def route_next(state: AgentState) -> str:
    """分流条件边(纯代码,写死;spec §5.3 + Ch06 路由表 + Ch08 ticket)。"""
    route = state.get("route")
    if route in ("chitchat", "complaint"):
        return "logging"  # 固定话术出口同样过 logging(T2 Ruling)
    if route in ("refund", "after_sales"):
        return "order_inject"  # Ch06:退款/售后走确定性子流程
    if route == "ticket":
        return "ticket_check"  # Ch08:建工单确认流
    if route == "knowledge":
        return "retrieval"
    return "agent"  # business / fallback(未知兜底)


def order_inject_next(state: AgentState) -> str:
    """order_inject 条件边:缺订单号→logging(本轮结束,引导话术落库);
    拿到订单→policy_search(扩写检索政策条款)。"""
    return "logging" if state.get("needs_order_select") else "policy_search"


def gate_next(state: AgentState) -> str:
    """闸后条件边:证据过→agent;弱→logging(兜底话术 + 落库,Ruling T2)。"""
    return "agent" if state.get("gate_passed") else "logging"


def ticket_check_next(state: AgentState) -> str:
    """ticket_check 条件边:信息齐(ticket_check_result 非空)→ticket_confirm;缺→logging。"""
    return "ticket_confirm" if state.get("ticket_check_result") else "logging"


def build_workflow(checkpointer):
    """组装图(Ch05 七节点 + Ch06 退款三节点 + Ch08 建单两节点);checkpointer 由调用方注入
    (生产 AsyncSqliteSaver/测试 InMemorySaver)。"""
    builder = StateGraph(AgentState)
    builder.add_node("coref", nodes.coref_node)
    builder.add_node("intent", nodes.intent_node)
    builder.add_node("route", nodes.route_node)
    builder.add_node("retrieval", nodes.retrieval_node)
    builder.add_node("gate", nodes.gate_node)
    builder.add_node("agent", nodes.agent_node)
    builder.add_node("order_inject", nodes.order_inject_node)
    builder.add_node("policy_search", nodes.policy_search_node)
    builder.add_node("agent_refund", nodes.agent_refund_node)
    builder.add_node("ticket_check", nodes.ticket_check_node)  # Ch08: LLM 核对
    builder.add_node("ticket_confirm", nodes.ticket_confirm_node)  # Ch08: interrupt + 执行
    builder.add_node("logging", nodes.logging_node)

    builder.add_conditional_edges(START, start_next)
    builder.add_edge("coref", "intent")
    builder.add_edge("intent", "route")
    builder.add_conditional_edges("route", route_next)
    builder.add_edge("retrieval", "gate")
    builder.add_conditional_edges("gate", gate_next)
    builder.add_conditional_edges("order_inject", order_inject_next)
    builder.add_edge("policy_search", "agent_refund")
    builder.add_edge("agent_refund", "logging")
    builder.add_conditional_edges("ticket_check", ticket_check_next)  # Ch08
    builder.add_edge("ticket_confirm", "logging")  # Ch08
    builder.add_edge("agent", "logging")
    builder.add_edge("logging", END)
    return builder.compile(checkpointer=checkpointer)
