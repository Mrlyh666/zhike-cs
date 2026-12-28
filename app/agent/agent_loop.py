"""Ch05 T5:主力 Agent 的 ReAct 子循环(骨架核心节点的内核)。

T0 的 naive_loop 是教学物;这里是流式 + 停止条件 + 证据注入的生产形态。
- 停止条件:无 tool_calls(收敛)/ 达 max_steps / 累计输出 token 超限
- 空 content 推理块跳过后再推送(思考模型坑,Ch01 教训)
- tool_call_chunks 碎片用 AIMessageChunk 相加重组(Ch02 教训)
- 中间消息只存局部变量,不写 State(C6:断连半截回复不存)
- query_faq 命中 → 证据块注入 + citations 帧(Ch04 语义;Ch05 重构把 citations 收敛到
  gate 节点时弄丢了 business/fallback 路由的这份机制,2026-12-24 排障恢复)
"""
import json

from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from app.context.session import trim_to_budget
from app.tools.executor import ToolEntry, execute_tool
from app.tools.registry import run_tool

FALLBACK_TEXT = "抱歉,这个问题我暂时处理不了,已为您记录,建议转人工客服"

_REPLY_RULES = (
    "回答规则:\n"
    "① 仅依据下方证据回答,不得使用证据之外的知识;\n"
    "② 关键句尾标注来源编号,如 [1];\n"
    "③ 证据不足以回答时,明确说明暂无法回答并建议转人工,不要编造。\n"
)

_ctx_logger = None


def _get_ctx_logger():
    """Ch07 上下文日志器:惰性单例,初始化失败返回 None(日志故障不阻塞对话)。"""
    global _ctx_logger
    if _ctx_logger is None:
        try:
            from app.context.logger import ContextLogger
            _ctx_logger = ContextLogger()
        except Exception:
            _ctx_logger = False  # False=初始化失败,不再重试
    return _ctx_logger or None


def build_evidence_block(faqs: list[dict]) -> tuple[str, list[dict]]:
    """证据块 + citations items(照 Ch04 拍板 8/9:交错排版,最优在首尾)。"""
    items = [
        {"n": i + 1,
         "chunk_id": f.get("chunk_id"),
         "section_path": f.get("section_path") or "",
         "question": f.get("question") or "",
         "answer": f.get("answer") or ""}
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


def _normalize_tool_calls(raw_tool_calls: list) -> list[dict]:
    """聚合后的 tool_calls → [{name,args,id}](同 Ch02 语义)。"""
    return [
        {"name": tc.get("name", ""),
         "args": tc.get("args", {}),
         "id": tc.get("id") or ""}
        for tc in raw_tool_calls
    ]


async def run_agent_loop(
    *, llm, tools: list, history: list, query: str,
    evidence: list[dict], writer, max_steps: int,
    max_output_tokens: int, context_budget: int,
    summary_block: str = "", conv_id: int | None = None,
    registry=None,
) -> tuple[str, list[dict], list]:
    """主力 Agent ReAct 子循环。返回 (最终文本, agent_steps, response_messages)。

    Ch07:history 已由调用方按层渲染(层2截短+层1原文);summary_block 为
    早期梗概挂载块,与证据合并进第 [5] 条 SystemMessage(spec §7)。
    """
    from app.prompts.system import get_system_message
    from app.context.assemble import assemble_model_context

    messages = assemble_model_context(
        system=get_system_message().content,
        layer2_msgs=[], layer1_msgs=list(history),
        user_input=query,
        summary=summary_block, evidence="",
    )
    if evidence:
        block, _ = build_evidence_block(evidence)
        messages.append(SystemMessage(content=_REPLY_RULES + block))

    ctx_logger = _get_ctx_logger()
    steps: list[dict] = []
    evidence_items: list[dict] = []  # Ch04 语义:单轮只取首个命中的 query_faq 作证据源
    response_messages: list = [HumanMessage(content=query)]
    used_tokens = 0
    final_text = ""

    for _ in range(max_steps):
        messages = trim_to_budget(messages, context_budget)
        if ctx_logger is not None:
            ctx_logger.log_model_ctx(
                summary=summary_block, window_count=len(messages),
                tokens=sum(len(str(m.content)) // 4 for m in messages),
                conv_id=conv_id or 0, msg_ids=[],
            )
        agg: AIMessageChunk | None = None
        step_text = ""
        async for chunk in llm.bind_tools(tools).astream(messages):
            if chunk.content:  # 空 content 推理块跳过(思考模型)
                step_text += chunk.content
                writer({"type": "content", "text": chunk.content})
            if isinstance(chunk, AIMessageChunk):
                agg = chunk if agg is None else agg + chunk
        tool_calls = _normalize_tool_calls(
            list(agg.tool_calls) if agg is not None and agg.tool_calls else []
        )

        if not tool_calls:  # 收敛:无工具调用
            final_text = step_text
            break

        # 执行工具并喂回(同 T0 裸循环,只是流式 + 防护)
        messages.append(AIMessage(content=step_text, tool_calls=tool_calls))
        response_messages.append(
            AIMessage(content=step_text, tool_calls=tool_calls)
        )
        for tc in tool_calls:
            if registry is not None:
                # Ch08: 经执行引擎(校验→权限→超时→重试→审计)
                entry = registry.get_entry(tc["name"])
                if entry is None:
                    result = '{"tool_error": "未知工具"}'
                else:
                    writer({"type": "tool", "name": tc["name"], "args": tc["args"]})
                    result, _status, _retries = await execute_tool(
                        entry, tc["args"], conversation_id=conv_id, turn=_
                    )
            else:
                tool = next((t for t in tools if t.name == tc["name"]), None)
                if tool is None:
                    result = '{"tool_error": "未知工具"}'
                else:
                    writer({"type": "tool", "name": tc["name"], "args": tc["args"]})
                    result = await run_tool(tool, tc["args"])
            messages.append(ToolMessage(content=result, tool_call_id=tc["id"]))
            response_messages.append(
                ToolMessage(content=result, tool_call_id=tc["id"])
            )
            steps.append({"name": tc["name"], "args": tc["args"]})
            # Ch04 生成质控(恢复):Agent 自调 query_faq 的结果也作为证据——注入引用规则
            # +交错证据块(模型据此标 [n])并发 citations 帧。knowledge 路由的证据已由
            # gate 注入并发过 citations,这里跳过,避免双证据源的 [n] 编号打架。
            if tc["name"] == "query_faq" and not evidence and not evidence_items:
                try:
                    data = json.loads(result)
                except ValueError:  # 非 JSON(工具错误等)按无证据处理
                    data = None
                if data and data.get("found") and data.get("faqs"):
                    block, evidence_items = build_evidence_block(data["faqs"])
                    messages.append(SystemMessage(content=_REPLY_RULES + block))
                    writer({"type": "citations", "items": evidence_items})
        used_tokens += len(step_text) // 4
        if used_tokens > max_output_tokens:  # token 控制停止条件
            final_text = step_text
            break
    else:
        final_text = step_text  # max_steps 用尽:带最后一轮文本收敛

    if not final_text.strip():
        final_text = FALLBACK_TEXT
        # 兜底文本补发 content 帧(旧两枪管线吐兜底帧;空文本收敛时用户需要看到它)
        writer({"type": "content", "text": final_text})
    response_messages.append(AIMessage(content=final_text))
    return final_text, steps, response_messages
