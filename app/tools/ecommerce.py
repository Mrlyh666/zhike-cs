"""随机数据业务工具:query_order / query_product / query_logistics。

演示用纯函数,不接真实 API、不建表;内部随机生成数据。
固定演示单号 1001 的订单状态为「已发货」。
"""

import json
import random
from typing import Any

from langchain_core.tools import tool


def _to_json(data: dict[str, Any]) -> str:
    """结构化返回:JSON 字符串(ensure_ascii=False,便于中文回灌模型)。"""
    return json.dumps(data, ensure_ascii=False)


def query_recent_orders() -> list[dict]:
    """当前会话最近订单(演示数据,固定 3 单含 1001)。

    普通函数(非 @tool,不进 TOOLS)——供退款选择器候选订单(spec §6.4)。
    """
    return [
        {"order_id": "1001", "product": "冻干鸡肉粒 100g", "amount": 59.9, "status": "已发货"},
        {"order_id": "1002", "product": "猫条组合装 20支", "amount": 39.9, "status": "已签收"},
        {"order_id": "1003", "product": "豆腐猫砂 6L", "amount": 29.9, "status": "已签收"},
    ]


@tool
def query_order(order_id: str) -> str:
    """根据订单号查询订单信息(演示数据)。"""
    if order_id == "1001":
        data = {
            "order_id": "1001",
            "product": "冻干鸡肉粒 100g",
            "amount": 59.9,
            "status": "已发货",
            "created_at": "2025-06-01 10:23:45",
        }
    else:
        products = ["冻干鸡肉粒 100g", "猫条组合装 20支", "豆腐猫砂 6L", "幼猫粮 1.5kg"]
        statuses = ["待付款", "已付款", "已发货", "已签收", "售后中"]
        data = {
            "order_id": order_id,
            "product": random.choice(products),
            "amount": round(random.uniform(19.9, 199.9), 2),
            "status": random.choice(statuses),
            "created_at": f"2025-06-{random.randint(1, 28):02d} {random.randint(0, 23):02d}:{random.randint(0, 59):02d}:00",
        }
    return _to_json(data)


@tool
def query_product(keyword: str) -> str:
    """根据关键词搜索在售商品(演示数据)。"""
    catalog = [
        {"name": "冻干鸡肉粒 100g", "price": 59.9, "stock": 128},
        {"name": "冻干三文鱼粒 100g", "price": 69.9, "stock": 64},
        {"name": "猫条金枪鱼口味 20支", "price": 39.9, "stock": 256},
        {"name": "豆腐猫砂 6L", "price": 29.9, "stock": 88},
        {"name": "幼猫粮 1.5kg", "price": 89.0, "stock": 42},
    ]
    hits = [item for item in catalog if keyword in item["name"]]
    if not hits:
        hits = [dict(item, name=f"{keyword} 相关商品 {i + 1}", price=round(random.uniform(19.9, 99.9), 2)) for i, item in enumerate(random.sample(catalog, 2))]
    return _to_json({"keyword": keyword, "products": hits[:3]})


@tool
def query_logistics(order_id: str) -> str:
    """根据订单号查询物流信息(演示数据,含物流公司与两条轨迹)。"""
    companies = ["顺丰速运", "中通快递", "圆通速递", "京东物流"]
    data = {
        "order_id": order_id,
        "company": random.choice(companies),
        "traces": [
            {"time": "2025-06-02 09:15:00", "desc": "包裹已从上海转运中心发出"},
            {"time": "2025-06-02 18:40:00", "desc": "包裹正在派送中,请保持电话畅通"},
        ],
    }
    return _to_json(data)
