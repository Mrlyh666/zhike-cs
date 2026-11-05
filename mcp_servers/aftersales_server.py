"""Ch08: 售后 MCP Server(FastMCP + Streamable HTTP, mock 数据)。

独立进程: python -m mcp_servers.aftersales_server
端口: 8902(可环境变量覆盖)
"""
import json
import os
import random

from mcp.server.fastmcp import FastMCP

_PORT = int(os.environ.get("AFTERSALES_MCP_PORT", "8902"))
mcp = FastMCP("aftersales", host="0.0.0.0", port=_PORT, stateless_http=True)


@mcp.tool()
def check_warranty(product: str, order_id: str) -> str:
    """查询商品是否在保修期内,返回保修状态和剩余天数。"""
    if order_id == "1001":
        return json.dumps({
            "found": True, "product": product, "order_id": order_id,
            "in_warranty": True, "remaining_days": 180,
            "warranty_end": "2027-05-01",
        }, ensure_ascii=False)

    in_warranty = random.random() < 0.7
    remaining = random.randint(0, 365) if in_warranty else 0
    return json.dumps({
        "found": True, "product": product, "order_id": order_id,
        "in_warranty": in_warranty, "remaining_days": remaining,
        "warranty_end": f"2027-{random.randint(1,12):02d}-{random.randint(1,28):02d}",
    }, ensure_ascii=False)


@mcp.tool()
def get_refund_progress(order_id: str) -> str:
    """查询退货/退款进度,返回当前节点和预计完成时间。"""
    if order_id == "1001":
        return json.dumps({
            "found": True, "order_id": order_id,
            "status": "审核中", "progress": 60,
            "eta": "2026-11-10", "note": "仓库验收中",
        }, ensure_ascii=False)

    status = random.choice(["已提交", "审核中", "仓库验收中", "退款处理中", "已完成"])
    progress = random.randint(10, 100)
    return json.dumps({
        "found": True, "order_id": order_id,
        "status": status, "progress": progress,
        "eta": f"2026-11-{random.randint(8, 20):02d}",
        "note": "正常处理中",
    }, ensure_ascii=False)


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
