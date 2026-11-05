"""Ch08: 物流 MCP Server(FastMCP + Streamable HTTP, mock 数据)。

独立进程: python -m mcp_servers.logistics_server
端口: 8901(可环境变量覆盖)
"""
import json
import os
import random

from mcp.server.fastmcp import FastMCP

_PORT = int(os.environ.get("LOGISTICS_MCP_PORT", "8901"))
mcp = FastMCP("logistics", host="0.0.0.0", port=_PORT, stateless_http=True)

# 固定单号 1001 → 稳定返回「已发货」(验收可复现)
_TRACE_STEPS = [
    "已揽收", "运输中", "到达分拨中心", "派送中", "已签收",
]


@mcp.tool()
def get_logistics_trace(order_id: str) -> str:
    """查询订单物流轨迹,返回各节点时间和描述。"""
    if order_id == "1001":
        trace = [
            {"step": "已揽收", "time": "2026-11-01 10:00", "location": "深圳仓"},
            {"step": "运输中", "time": "2026-11-02 08:00", "location": "广州转运中心"},
            {"step": "已发货", "time": "2026-11-03 14:00", "location": "北京站"},
        ]
        return json.dumps({"found": True, "order_id": order_id, "trace": trace}, ensure_ascii=False)

    # 随机 mock: 3-5 段轨迹
    n = random.randint(3, 5)
    trace = []
    for i in range(n):
        step = _TRACE_STEPS[min(i, len(_TRACE_STEPS) - 1)]
        day = random.randint(1, 5)
        hour = random.randint(8, 20)
        trace.append({
            "step": step,
            "time": f"2026-11-{day:02d} {hour:02d}:00",
            "location": random.choice(["深圳仓", "广州转运", "上海站", "北京站", "杭州分拨"]),
        })
    return json.dumps({"found": True, "order_id": order_id, "trace": trace}, ensure_ascii=False)


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
