"""Ch07 摘要任务:层2超预算时后台异步摘要,不阻塞当前轮。"""


def cap_segments(segments: list[str], max_segments: int) -> list[str]:
    """段落上限:超过 max_segments 丢弃最旧段(滚动丢弃,不重写已存在段)。"""
    if len(segments) <= max_segments:
        return list(segments)
    return segments[-max_segments:]


class SummarizeTask:
    """per-conversation 摘要任务,进程内 _summary_in_flight 字典管理在途标记。"""

    _in_flight: dict[int, bool] = {}

    def __init__(self, conv_id: int):
        self.conv_id = conv_id
        self.in_flight = SummarizeTask._in_flight.get(conv_id, False)

    async def trigger(self, layer2_tokens: int, layer2_budget: int) -> None:
        """层2超预算且未在途 → 标记在途(摘要实际逻辑 T4 摘要提示词就绪后补)。"""
        if layer2_tokens <= layer2_budget:
            return
        if self.in_flight:
            return  # 在途守卫:跳过本轮触发
        SummarizeTask._in_flight[self.conv_id] = True
        self.in_flight = True

    def clear_in_flight(self) -> None:
        """摘要完成/失败后清除在途标记。"""
        SummarizeTask._in_flight[self.conv_id] = False
        self.in_flight = False
