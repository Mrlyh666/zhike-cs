"""对话接口:/chat(SSE 逐 token 流式 + 单轮工具编排,spec §7)、
/extract(售后结构化 JSON)、/health。

/chat 流程:ensure_conversation(惰性建行,失败降级纯对话)→ 内存历史 + system
+ 本轮 user → trim_to_budget → 第一枪 bind_tools astream:
- 纯文本 → 流式吐 content,流程同 Ch01;
- 返回 tool_calls → 混合文本先吐,再推 {"type":"tool"} 状态帧 → run_tool 执行
  → 落 assistant(tool_calls)+tool 两条消息 → 回灌 ToolMessage → 第二枪 astream
  收敛(第二枪再带 tool_calls 忽略;content 为空推兜底文本帧)。
Ch04 生成质控:query_faq 命中 → 证据块([n] 角标,首尾交错)注入第二枪 + citations 帧
→ 回答后 useful 自评(拍板 13,失败宁漏不误)→ useful=false 推 refuse 帧 + 问题入池。
最终回答 + 本轮 user 落库并记入内存历史(含工具交换);断连不入库半截回答。
"""
import json
import logging
from uuid import uuid4

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from pydantic import BaseModel

from app.context.session import SessionStore, trim_to_budget
from app.core.config import settings
from app.core.llm import get_llm
from app.db.log import append_message, ensure_conversation
from app.db.pool import add_low_confidence_question
from app.prompts.system import get_system_message
from app.schemas.after_sales import AfterSales
from app.schemas.chat import ChatRequest
from app.schemas.self_check import SelfCheck
from app.tools.registry import build_request_tools, run_tool

logger = logging.getLogger(__name__)

router = APIRouter()

store = SessionStore()

_FALLBACK_TEXT = "抱歉,这个问题我暂时处理不了,已为您记录,建议转人工客服"

_REPLY_RULES = (
    "回答规则:\n"
    "① 仅依据下方证据回答,不得使用证据之外的知识;\n"
    "② 关键句尾标注来源编号,如 [1];\n"
    "③ 证据不足以回答时,明确说明暂无法回答并建议转人工,不要编造。\n"
)


def build_evidence_block(faqs: list[dict]) -> tuple[str, list[dict]]:
    """query_faq 命中 → (prompt 证据块, citations items)。

    - 证据块按首尾交错序排布(1,3,5,…,10,8,6,4,2,最优在首尾,缓解 lost-in-the-middle,
      spec 拍板 9),编号保持原命中序号(1-based),每条带 section_path;
    - citations items = {n, chunk_id, section_path, question, answer}(拍板 8,无 source_id),
      前端凭 n → 项映射展示来源原文。
    """
    items = [
        {
            "n": i + 1,
            "chunk_id": f.get("chunk_id"),
            "section_path": f.get("section_path") or "",
            "question": f.get("question") or "",
            "answer": f.get("answer") or "",
        }
        for i, f in enumerate(faqs)
    ]
    n = len(items)
    order = list(range(1, n + 1, 2)) + list(range(n if n % 2 == 0 else n - 1, 1, -2))
    lines = [
        f"[{items[pos - 1]['n']}] ({items[pos - 1]['section_path']})\n"
        f"问:{items[pos - 1]['question']}\n答:{items[pos - 1]['answer']}"
        for pos in order
    ]
    block = "以下为检索到的知识证据(编号供引用):\n" + "\n\n".join(lines)
    return block, items


def judge_usefulness(
    question: str, answer: str, evidence_block: str, *, llm=None
) -> tuple[bool, str]:
    """生成后自评(spec 拍板 13):召回证据是否足以回答该问题。

    llm 注入契约:已 with_structured_output(SelfCheck) 的 Runnable(.invoke(messages));
    任何异常 → (True, "")——自评是增益项,宁漏不误,不因自评故障拒绝回答。
    """
    try:
        check = llm or get_llm().with_structured_output(SelfCheck)
        result = check.invoke(
            [
                SystemMessage(
                    content="你是客服回答质量自评器。判断「召回的证据」是否足以回答用户问题:"
                    "证据不含答案所需信息、或与问题无关 → useful=false。只依据证据判断。"
                ),
                HumanMessage(
                    content=f"用户问题:{question}\n生成答案:{answer}\n证据:\n{evidence_block}"
                ),
            ]
        )
        return bool(result.useful), str(getattr(result, "reason", "") or "")
    except Exception as exc:  # noqa: BLE001 —— 自评失败宁漏不误
        logger.warning("useful 自评失败,按可用处理: %s", exc)
        return True, ""


def _sse(obj: dict) -> str:
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"


_SSE_DONE = "data: [DONE]\n\n"


def _normalize_tool_calls(raw_tool_calls: list[dict]) -> list[dict]:
    """把流式 chunk 上的 tool_calls 归一为 [{name,args,id}]。"""
    out: list[dict] = []
    for tc in raw_tool_calls:
        out.append(
            {
                "name": tc.get("name", ""),
                "args": tc.get("args", {}),
                "id": tc.get("id") or "",
            }
        )
    return out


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
    full: list[BaseMessage] = [
        get_system_message(),
        *store.get_messages(sid),
        HumanMessage(req.message),
    ]
    trimmed = trim_to_budget(full, settings.max_context_tokens)
    llm = get_llm()

    async def event_stream():
        # 惰性建 conversations 行;DB 不可用 → 降级为 Ch01 纯对话(spec §7)
        conversation_id: int | None = None
        try:
            conversation_id = ensure_conversation(
                sid, req.client_id or "demo"
            )
        except Exception as e:  # noqa: BLE001 —— DB 故障不硬 500
            yield _sse({"type": "error", "message": f"数据记录暂不可用: {e}"})

        if conversation_id is not None:
            llm_bound = llm.bind_tools(build_request_tools(conversation_id))
        else:
            llm_bound = llm  # 降级路径:不 bind,不调工具

        try:
            # ---- 第一枪:流式收文本,聚合 tool_calls ----
            # 流式下 tool_calls 以 tool_call_chunks 片段分散在多个 chunk,
            # 必须用 AIMessageChunk 相加按 index 重组完整参数(逐 chunk 读
            # tool_calls 只会拿到碎片,langchain-core 1.x 语义)。
            text_parts: list[str] = []
            agg: AIMessageChunk | None = None
            async for chunk in llm_bound.astream(trimmed):
                if chunk.content:
                    text_parts.append(chunk.content)
                    yield _sse({"content": chunk.content})
                if isinstance(chunk, AIMessageChunk):
                    agg = chunk if agg is None else agg + chunk
            tool_calls = _normalize_tool_calls(
                list(agg.tool_calls) if agg is not None and agg.tool_calls
                else []
            )
            mixed_text = "".join(text_parts)

            if not tool_calls:
                # 纯文本路径,行为同 Ch01
                yield _SSE_DONE
                store.append(sid, req.message, mixed_text)
                if conversation_id is not None:
                    append_message(conversation_id, "user", req.message)
                    append_message(conversation_id, "assistant", mixed_text)
                return

            # ---- 工具路径:混合文本已吐,现推状态帧并执行 ----
            for tc in tool_calls:
                yield _sse({"type": "tool", "name": tc["name"],
                            "args": tc["args"]})

            tool_msgs: list[BaseMessage] = []
            for tc in tool_calls:
                tool = next(
                    (t for t in build_request_tools(conversation_id or 0)
                     if t.name == tc["name"]), None
                )
                result = (await run_tool(tool, tc["args"])
                          if tool is not None else
                          json.dumps({"tool_error":
                                      f"未知工具: {tc['name']}"},
                                     ensure_ascii=False))
                tool_msgs.append(
                    ToolMessage(content=result, tool_call_id=tc["id"])
                )

            # 落库工具交换(spec §7 3.c:第二枪之前持久化,
            # 断连/第二枪异常也不丢留痕;append_message 自吞 DB 错误)
            if conversation_id is not None:
                append_message(conversation_id, "assistant", mixed_text,
                               tool_calls=tool_calls)
                for tc, tm in zip(tool_calls, tool_msgs):
                    append_message(conversation_id, "tool", tm.content,
                                   tool_call_id=tc["id"])

            # ---- Ch04 生成质控:query_faq 命中 → 证据块注入 + citations 帧 ----
            evidence_block = ""
            evidence_items: list[dict] = []
            for tc, tm in zip(tool_calls, tool_msgs):
                if tc["name"] != "query_faq":
                    continue
                try:
                    data = json.loads(tm.content)
                    if data.get("found") and data.get("faqs"):
                        evidence_block, evidence_items = build_evidence_block(data["faqs"])
                        break  # 单轮只有一个 query_faq 证据源,取首个命中
                except Exception as exc:  # noqa: BLE001 —— 工具结果畸形时按无证据处理
                    logger.warning("query_faq 结果解析失败,按无证据处理: %s", exc)
            if evidence_items:
                yield _sse({"type": "citations", "items": evidence_items})

            # ---- 第二枪:[system, 历史, user, assistant(tool_calls), tool] ----
            second_msgs: list[BaseMessage] = [
                *trimmed[:-1],  # system + 历史
                HumanMessage(req.message),
                AIMessage(content=mixed_text, tool_calls=tool_calls),
                *tool_msgs,
            ]
            if evidence_block:
                # 证据注入:引用规则 + 交错证据块(仅 query_faq 路径,纯对话不背引用成本)
                second_msgs.append(SystemMessage(content=_REPLY_RULES + evidence_block))
            second = trim_to_budget(second_msgs, settings.max_context_tokens)
            final_parts: list[str] = []
            async for chunk in llm_bound.astream(second):
                if chunk.content:
                    final_parts.append(chunk.content)
                    yield _sse({"content": chunk.content})
            final_text = "".join(final_parts)
            if not final_text:
                # 第二枪空 content(哪怕再带 tool_calls 也忽略)→ 兜底文本
                final_text = _FALLBACK_TEXT
                yield _sse({"content": final_text})

            # ---- Ch04 useful 自评(拍板 13):仅证据路径;false → refuse 帧 + 问题入池 ----
            if evidence_block:
                useful, reason = judge_usefulness(
                    req.message, final_text, evidence_block
                )
                if not useful:
                    yield _sse({"type": "refuse", "reason": reason})
                    add_low_confidence_question(
                        req.message, reason or "自评不足", conversation_id
                    )
            yield _SSE_DONE

            # 落库本轮 user + 最终回答(spec §7 4)+ 内存历史(含工具交换,拍板 1)
            if conversation_id is not None:
                append_message(conversation_id, "user", req.message)
                append_message(conversation_id, "assistant", final_text)
            memory: list[BaseMessage] = [HumanMessage(req.message)]
            if tool_calls:
                memory.append(
                    AIMessage(content=mixed_text, tool_calls=tool_calls)
                )
                memory.extend(tool_msgs)
            memory.append(AIMessage(final_text))
            store.append_messages(sid, memory)
        except GeneratorExit:
            return  # 客户端断连:不存半截回复(Ch01 行为不变)
        except Exception as e:
            yield _sse({"type": "error", "message": str(e)})
            yield _SSE_DONE

    return StreamingResponse(event_stream(), media_type="text/event-stream")
