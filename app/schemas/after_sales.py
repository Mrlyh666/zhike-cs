"""售后结构化输出 schema(G3,spec §10):订单号 / 诉求类型 / 期望方案。"""
from enum import Enum

from pydantic import BaseModel, Field, field_validator

_PLACEHOLDERS = {"unknown", "none", "null", "n/a", "na", "无", "未知", "未提供", "没有"}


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
        default=None,
        description=(
            "订单号;仅当用户原文中明确出现订单号(如 DD 开头或明确说'订单号XXX')时才提取,"
            "原样摘录,不得改写;原文没有订单号时必须返回 null,严禁编造、猜测或拼接任何单号"
        ),
    )
    @field_validator("order_id", mode="before")
    @classmethod
    def _reject_placeholder(cls, v):
        """边界校验:占位/空白值归一为 null,防模型变相编造(如 'unknown'/'1')。"""
        if isinstance(v, str):
            s = v.strip()
            if not s or s.lower() in _PLACEHOLDERS:
                return None
        return v

    request_type: RequestType = Field(
        default=RequestType.OTHER, description="诉求类型,拿不准兜底'其他'"
    )
    expected_solution: str | None = Field(
        default=None, description="用户期望的处理方案;未提到则为 null"
    )
