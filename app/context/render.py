"""Ch07 验收2补齐:生产链路的分层历史渲染。

DB 消息按锚点分层(层3 丢/层2 半压/层1 原样),层1 超预算挪锚点记
layer1_trim 日志;DB 故障 fail-silent 返 None,调用方退回原样透传。
"""
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from app.core.config import settings

_LAYER2_ASSISTANT_KEEP = 80  # 层2 assistant 截短字符数(spec §5 裁定)


def _load_messages(conv_id: int) -> list[dict]:
    """查该会话全部消息(id/role/content,按 id 升序);工具结果不落表无需处理。"""
    from app.db.models import Message
    from app.db.session import SessionLocal

    with SessionLocal() as session:
        rows = (
            session.query(Message.id, Message.role, Message.content)
            .filter(Message.conversation_id == conv_id)
            .order_by(Message.id)
            .all()
        )
        return [{"id": r.id, "role": r.role, "content": r.content or ""} for r in rows]


def _to_base_message(m: dict) -> BaseMessage:
    if m["role"] == "assistant":
        return AIMessage(content=m["content"])
    return HumanMessage(content=m["content"])


def render_history(
    conv_id: int | None,
    summary_upto: int,
    layer1_from: int,
    layer1_budget: int | None = None,
) -> tuple[list[BaseMessage], int] | None:
    """按锚点渲染分层历史。返回 (BaseMessage 列表, 新 layer1_from);None=退回透传。

    层3(id ≤ summary_upto)丢弃——内容已在梗概里;层2(summary_upto < id ≤
    layer1_from)半压;层1(id > layer1_from)原样。layer1_budget 给定时做
    超预算判定并挪锚点(只挪 id 不搬数据)。
    """
    if conv_id is None:
        return None
    try:
        rows = _load_messages(conv_id)
    except Exception:  # fail-silent:DB 故障不阻塞对话
        return None

    layer2, layer1 = [], []
    for m in rows:
        mid = m["id"]
        if mid <= summary_upto:
            continue  # 层3:已进梗概
        if mid <= layer1_from:
            # 层2 半压:user 原样 / assistant 只留开头 80 字
            if m["role"] == "assistant" and len(m["content"]) > _LAYER2_ASSISTANT_KEEP:
                m = {**m, "content": m["content"][:_LAYER2_ASSISTANT_KEEP]}
            layer2.append(m)
        else:
            layer1.append(m)

    new_layer1_from = layer1_from
    if layer1_budget is not None and layer1:
        try:
            from app.context.budget_trim import compute_layer_trim, trim_layer1

            tokens = sum(len(str(m["content"])) // 4 for m in layer1)
            trim = compute_layer_trim(tokens, layer1_budget)
            if trim > 0:
                state = {"layer1_from": layer1_from, "summary_upto": summary_upto,
                         "messages": rows}
                trimmed = trim_layer1(state, trim, lambda x: len(str(x["content"])) // 4)
                new_layer1_from = trimmed["layer1_from"]
                layer1 = [m for m in rows if m["id"] > new_layer1_from]
                try:
                    from app.agent.agent_loop import _get_ctx_logger
                    _lg = _get_ctx_logger()
                    if _lg is not None:
                        _lg.log_layer1_trim(
                            conv_id=conv_id, from_msg=layer1_from,
                            new_from=new_layer1_from,
                            tokens_before=tokens,
                            tokens_after=sum(len(str(m["content"])) // 4 for m in layer1),
                        )
                except Exception:
                    pass
        except Exception:
            pass

    msgs = [_to_base_message(m) for m in layer2 + layer1]
    return msgs, new_layer1_from


def default_layer1_budget() -> int | None:
    """层1 预算(默认配置);预算算不出返回 None(不做降级判定)。"""
    try:
        from app.core.budget import compute_layer_budgets
        return compute_layer_budgets(settings)[0]
    except Exception:
        return None
