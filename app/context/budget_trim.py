"""Ch07 预算降级判定:层1超预算挪锚点,层2超预算触发摘要。"""


def compute_layer_trim(layer1_tokens: int, layer1_budget: int) -> int:
    """层1 超预算 → 返回需挪锚点的 token 量,不超预算返回 0。"""
    if layer1_tokens <= layer1_budget:
        return 0
    return layer1_tokens - layer1_budget


def trim_layer1(state: dict, trim_tokens: int, msg_token_fn) -> dict:
    """挪锚点:layer1_from 前移,不搬数据、不动 summary_upto。"""
    if trim_tokens <= 0:
        return state
    messages = state.get("messages") or []
    layer1_msgs = [m for m in messages if m["id"] > state["layer1_from"]]
    cumulative = 0
    new_from = state["layer1_from"]
    for msg in layer1_msgs:
        cumulative += msg_token_fn(msg)
        if cumulative >= trim_tokens:
            new_from = msg["id"]
            break
    out = dict(state)
    out["layer1_from"] = new_from
    return out


def should_trigger_summary(layer2_tokens: int, layer2_budget: int) -> bool:
    """层2 超预算 → 触发摘要。"""
    return layer2_tokens > layer2_budget
