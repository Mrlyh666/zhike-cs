"""对话接口:/chat(图管线 SSE 流式,Ch05)、/extract(售后结构化 JSON)、/tickets、/health。

/chat 流程(Ch05):ensure_conversation(惰性建行,失败降级匿名会话)→ 七节点图管线
astream(coref→intent→route→[retrieval→gate]|agent→logging),custom 帧原样转 SSE、
updates 帧丢弃;checkpointer 读 app.state(生产 AsyncSqliteSaver),测试 fallback
InMemorySaver;断连不存半截回复(C6)。
/tickets:建工单——用户在前端自选"建工单"后调用,是后端唯一的建单入口(C9)。
"""
import asyncio
import json
import logging
from uuid import uuid4

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from app.core.llm import get_llm
from app.db.log import ensure_conversation
from app.schemas.after_sales import AfterSales
from app.schemas.chat import ChatRequest
from app.tools.ticket import make_create_ticket_tool

logger = logging.getLogger(__name__)

router = APIRouter()


def _sse(obj: dict) -> str:
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"


_SSE_DONE = "data: [DONE]\n\n"


async def _flush_lf(handler) -> None:
    """Langfuse flush 挪线程池(fail-open):同步 HTTP 上传直跑循环会卡并发请求。"""
    if handler is None:
        return
    try:
        await asyncio.to_thread(handler.flush)
    except Exception:  # noqa: BLE001 —— trace 丢了不能拖垮响应
        pass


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


class TicketRequest(BaseModel):
    session_id: str
    description: str
    ticket_type: str = "after_sales"


@router.post("/tickets")
def create_ticket(req: TicketRequest) -> dict:
    """建工单:用户前端自选"建工单"后调用;后端唯一建单入口(C9)。

    ensure_conversation 建/复用会话行 → create_ticket 工具写 tickets 表。
    """
    cid = ensure_conversation(req.session_id, "demo")
    tool = make_create_ticket_tool(cid)
    return json.loads(tool.invoke({
        "description": req.description,
        "ticket_type": req.ticket_type,
    }))


@router.post("/chat")
async def chat(req: ChatRequest, request: Request) -> StreamingResponse:
    sid = req.session_id or uuid4().hex

    async def event_stream():
        # 惰性建 conversations 行;DB 不可用 → 降级匿名会话(trace 行写 NULL,C8)
        conversation_id: int | None = None
        _lf_handler = None  # Ch09: 预置,finally 里 flush 需作用域可见
        try:
            # 同步 DB 调用挪线程池:远程 MySQL 经代理,直连会冻结事件循环
            conversation_id = await asyncio.to_thread(
                ensure_conversation, sid, req.client_id or "demo")
        except Exception as e:  # noqa: BLE001 —— DB 故障不硬 500
            yield _sse({"type": "error", "message": f"数据记录暂不可用: {e}"})

        try:
            from app.agent.workflow import build_workflow

            checkpointer = getattr(request.app.state, "checkpointer", None)
            if checkpointer is None:  # 测试 fallback(lifespan 未触发)
                from langgraph.checkpoint.memory import InMemorySaver

                checkpointer = InMemorySaver()
            graph = build_workflow(checkpointer)

            # Ch08: resume_ticket 恢复建单确认流(Command resume,同 thread_id)
            if req.resume_ticket in ("confirm", "cancel"):
                from langgraph.types import Command
                graph_input: object = Command(resume={"action": req.resume_ticket})
            else:
                graph_input = {"raw_message": req.message, "conversation_id": conversation_id,
                 "resume_intent": req.resume_intent,
                 "resume_order": req.resume_order,
                 "resume_query": req.resume_query,
                 "resume_ticket": req.resume_ticket}

            # Ch09: per-request Langfuse handler(fail-open);meta 可变字典供
            # intent_node 把意图写进 metadata,后续 LLM span 全带(按意图归因烧钱)
            from app.api.observability_api import make_langfuse_handler
            _meta = {"session_id": sid}
            _lf_handler = make_langfuse_handler(metadata=_meta)
            graph_cfg = {"configurable": {"thread_id": sid}, "metadata": _meta,
                         "callbacks": [_lf_handler] if _lf_handler else []}
            async for mode, part in graph.astream(
                graph_input,
                graph_cfg,
                stream_mode=["custom", "updates"],
            ):
                if mode == "custom":
                    yield _sse(part)
            yield _SSE_DONE
        except GeneratorExit:
            await _flush_lf(_lf_handler)  # 断连也要推送已产生的 trace
            return  # 客户端断连:不存半截回复(C6)
        except Exception as e:
            yield _sse({"type": "error", "message": str(e)})
            yield _SSE_DONE
        finally:
            await _flush_lf(_lf_handler)  # Ch09: 所有路径(含异常)都推送 trace
            from app.api.observability_api import clear_current_handler
            clear_current_handler()  # Ch09: finally 清理,防残留句柄串到后续请求

    return StreamingResponse(event_stream(), media_type="text/event-stream")
