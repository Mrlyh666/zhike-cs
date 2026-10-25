"""对话接口:/chat(SSE 逐 token 流式)、/extract(售后结构化 JSON)、/health。

每轮流程:取会话历史 → 拼 system + 历史 + 本轮 user → 按 token 预算裁剪
→ astream 逐块推 SSE → 完整回复入库(断连不入库半截)。
"""
import json
from uuid import uuid4

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from app.context.session import SessionStore, trim_to_budget
from app.core.config import settings
from app.core.llm import get_llm
from app.prompts.system import get_system_message
from app.schemas.after_sales import AfterSales
from app.schemas.chat import ChatRequest

router = APIRouter()

store = SessionStore()


def _sse(obj: dict) -> str:
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"


_SSE_DONE = "data: [DONE]\n\n"


@router.get("/health")
def health() -> dict:
    return {"status": "ok"}


class ExtractRequest(BaseModel):
    text: str


def extract_after_sales(text: str) -> AfterSales:
    """售后描述 → AfterSales:/extract 与评估集共用的同一条提取路径。"""
    guide = SystemMessage(
        content="从用户留言中提取售后信息。用户原文没有出现订单号时,"
        "order_id 必须填 null,禁止填 'unknown'、'1' 等任何占位或编造值;"
        "request_type 拿不准时选'其他'。"
    )
    result = (
        get_llm()
        .with_structured_output(AfterSales)
        .invoke([guide, HumanMessage(text)])
    )
    if result.order_id and result.order_id not in text:
        # 摘录语义:order_id 必须是用户原文子串,模型编造的号在此边界归 null
        result = result.model_copy(update={"order_id": None})
    return result


@router.post("/extract")
def extract(req: ExtractRequest) -> dict:
    """售后描述 → 结构化 JSON(spec §10);非流式,直接返回解析结果。"""
    return extract_after_sales(req.text).model_dump()


@router.post("/chat")
async def chat(req: ChatRequest) -> StreamingResponse:
    sid = req.session_id or uuid4().hex
    full = [get_system_message(), *store.get_messages(sid), HumanMessage(req.message)]
    trimmed = trim_to_budget(full, settings.max_context_tokens)
    llm = get_llm()

    async def event_stream():
        buf: list[str] = []
        try:
            async for chunk in llm.astream(trimmed):
                text = chunk.content
                if not text:
                    continue  # 思考模型的推理 chunk content 为空,不推给客户端
                buf.append(text)
                yield _sse({"content": text})
            yield _SSE_DONE
            store.append(sid, req.message, "".join(buf))
        except GeneratorExit:
            return  # 客户端断连:不存半截回复(Review Focus 5)
        except Exception as e:
            yield _sse({"error": str(e)})  # Review Focus 3:错误可判定
            yield _SSE_DONE

    return StreamingResponse(event_stream(), media_type="text/event-stream")
