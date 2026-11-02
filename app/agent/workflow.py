"""Ch05 图定义:build_workflow(checkpointer) → 编译后的七节点图。

拓扑(spec §5.1,T2 Ruling 修正):START→coref→intent→route,route_next 分流;
knowledge→retrieval→gate(gate 条件边:过→agent、弱→logging);
business/fallback→agent→logging;固定话术出口(chitchat/complaint)→logging→END
——所有出口统一过 logging 做 trace flush + 历史落库(C7)。
"""
from langgraph.graph import END, START, StateGraph

from app.agent import nodes
from app.agent.state import AgentState


def route_next(state: AgentState) -> str:
    """分流条件边(纯代码,写死;spec §5.3)。"""
    route = state.get("route")
    if route in ("chitchat", "complaint"):
        return "logging"  # 固定话术出口同样过 logging(T2 Ruling)
    if route == "knowledge":
        return "retrieval"
    return "agent"  # business / fallback(未知兜底)


def gate_next(state: AgentState) -> str:
    """闸后条件边:证据过→agent;弱→logging(兜底话术 + 落库,Ruling T2)。"""
    return "agent" if state.get("gate_passed") else "logging"


def build_workflow(checkpointer):
    """组装七节点图;checkpointer 由调用方注入(生产 AsyncSqliteSaver/测试 InMemorySaver)。"""
    builder = StateGraph(AgentState)
    builder.add_node("coref", nodes.coref_node)
    builder.add_node("intent", nodes.intent_node)
    builder.add_node("route", nodes.route_node)
    builder.add_node("retrieval", nodes.retrieval_node)
    builder.add_node("gate", nodes.gate_node)
    builder.add_node("agent", nodes.agent_node)
    builder.add_node("logging", nodes.logging_node)

    builder.add_edge(START, "coref")
    builder.add_edge("coref", "intent")
    builder.add_edge("intent", "route")
    builder.add_conditional_edges("route", route_next)
    builder.add_edge("retrieval", "gate")
    builder.add_conditional_edges("gate", gate_next)
    builder.add_edge("agent", "logging")
    builder.add_edge("logging", END)
    return builder.compile(checkpointer=checkpointer)
