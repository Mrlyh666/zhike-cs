"""生成后自评结果模型(spec 拍板 13):useful 自评,with_structured_output 用。"""
from pydantic import BaseModel


class SelfCheck(BaseModel):
    """召回证据是否足以回答用户问题。useful=false → 拒答帧 + 问题入池。"""

    useful: bool
    reason: str
