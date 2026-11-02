"""Ch05 T0:祛魅热身——裸 Agent 循环(教学物,不进主链路)。

看清它就是个带工具的循环:调 LLM → 有 tool_calls 就执行并喂回 ToolMessage
→ 没有就收敛出答案。T5 的 agent_loop.py 与它同构(后者流式 emit + 停止条件)。
"""
import json

from langchain_core.messages import AIMessage, ToolMessage

from app.tools.registry import run_tool


async def naive_agent_loop(
    llm, tools: list, messages: list, max_steps: int = 5
) -> tuple[str, list[dict]]:
    """最裸的 Agent 循环。返回 (最终文本, 步骤列表 [{"name","args"}])。"""
    steps: list[dict] = []
    last_text = ""
    for _ in range(max_steps):
        resp = await llm.bind_tools(tools).ainvoke(messages)
        last_text = resp.content or ""
        if not resp.tool_calls:
            return last_text, steps
        # 执行工具并把交换喂回——这就是 Agent 的全部魔法
        messages.append(
            AIMessage(content=last_text, tool_calls=resp.tool_calls)
        )
        for tc in resp.tool_calls:
            tool = next((t for t in tools if t.name == tc["name"]), None)
            if tool is None:
                result = json.dumps(
                    {"tool_error": f"未知工具: {tc['name']}"},
                    ensure_ascii=False,
                )
            else:
                result = await run_tool(tool, tc["args"])
            messages.append(ToolMessage(content=result, tool_call_id=tc["id"]))
            steps.append({"name": tc["name"], "args": tc["args"]})
    # 达 max_steps 收敛(带最后一轮文本)
    return last_text, steps
