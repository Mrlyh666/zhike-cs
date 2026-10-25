"""售后结构化输出 schema(G3,spec §10):订单号 / 诉求类型 / 期望方案。"""
from enum import Enum

from pydantic import BaseModel, Field


class RequestType(str, Enum):
    REFUND = "退款"
    RETURN = "退货"
    EXCHANGE = "换货"
    LOGISTICS = "物流发货"
    QUALITY = "质量问题"
    OTHER = "其他"


class AfterSales(BaseModel):
    """用户售后描述的结构化提取结果。"""

    order_id: str | None = Field(
        default=None, description="订单号;用户未提到则为 null,不得编造"
    )
    request_type: RequestType = Field(
        default=RequestType.OTHER, description="诉求类型,拿不准兜底'其他'"
    )
    expected_solution: str | None = Field(
        default=None, description="用户期望的处理方案;未提到则为 null"
    )
