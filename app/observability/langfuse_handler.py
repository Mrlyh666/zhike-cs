"""Ch09 Langfuse 自定义回调(v2 SDK trace/span API)。

绕开 langfuse-langchain 对 langchain<1.0 API 的依赖，用 SDK v2 的低层
trace()/span() 直接落观测树。

fail-open 铁律:观测是旁路不是主链——每个回调体都包异常保护,Langfuse
抖动/空 messages/SDK 异常只 warning,绝不沿回调链炸进 /chat 主链路。
"""
import logging
import uuid
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

logger = logging.getLogger(__name__)


class LangfuseChatCallback(BaseCallbackHandler):
    """对话级 trace 回调:一次 /chat 请求 = 一棵 trace 树。"""

    def __init__(self, public_key: str, secret_key: str, host: str,
                 session_id: str | None = None,
                 metadata: dict | None = None,
                 user_id: str = "mewhelp"):
        super().__init__()
        from langfuse import Langfuse

        self._lf = Langfuse(public_key=public_key, secret_key=secret_key, host=host)
        self._meta = metadata or {}
        self._intent: str | None = None
        self._spans: dict[str, Any] = {}
        self._trace = self._lf.trace(
            id=str(uuid.uuid4()), name="chat-request",
            session_id=session_id or "unknown", user_id=user_id,
            metadata={"lang": "ch09"})

    def on_chain_start(self, serialized: dict, input_str: str, *,
                       run_id: uuid.UUID, run_name: str | None = None,
                       metadata: dict | None = None, **kwargs):
        """节点级 span:每个图节点(intent/route/gate/agent 等)一条。"""
        try:
            if metadata and metadata.get("langgraph_node"):
                span = self._trace.span(
                    name=f"node:{metadata['langgraph_node']}",
                    input={"input": str(input_str)[:300]})
                self._spans[str(run_id)] = span
        except Exception as exc:  # noqa: BLE001 —— fail-open,观测异常不进主链
            logger.warning("Langfuse on_chain_start 失败(旁路忽略): %s", exc)

    def on_chain_end(self, output: Any, *, run_id: uuid.UUID, **kwargs):
        try:
            span = self._spans.pop(str(run_id), None)
            if span:
                span.update(output={"output": str(output)[:500]})
                span.end()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Langfuse on_chain_end 失败(旁路忽略): %s", exc)

    def on_chat_model_start(self, serialized: dict, messages: list, *,
                            run_id: uuid.UUID, run_name: str | None = None,
                            metadata: dict | None = None, **kwargs):
        try:
            model = serialized.get("invocation_params", {}).get("model_name", "unknown")
            # generation 类型:仅 GENERATION 观测的 usage 会落到 prompt/completion/total_tokens 列
            gen = self._trace.generation(
                name=run_name or "llm", model=model,
                input={"messages": [str(m) for m in messages[0] if hasattr(m, "content")][:5]})
            self._spans[str(run_id)] = gen
        except Exception as exc:  # noqa: BLE001 —— 空 messages/SDK 抖动不炸 /chat
            logger.warning("Langfuse on_chat_model_start 失败(旁路忽略): %s", exc)

    @staticmethod
    def _extract_usage(response: Any) -> dict | None:
        """从 LLMResult 提取 token 用量(兼容 invoke 与流式两条路径)。"""
        try:
            um = getattr(response.generations[0][0].message, "usage_metadata", None)
            if um:
                return {"input": um.get("input_tokens", 0),
                        "output": um.get("output_tokens", 0),
                        "total": um.get("total_tokens", 0)}
            tu = (response.llm_output or {}).get("token_usage") or {}
            if tu:
                return {"input": tu.get("prompt_tokens", 0),
                        "output": tu.get("completion_tokens", 0),
                        "total": tu.get("total_tokens", 0)}
        except Exception:
            pass
        return None

    def _close_llm_span(self, run_id: uuid.UUID, response: Any) -> None:
        try:
            span = self._spans.pop(str(run_id), None)
            if not span:
                return
            usage = self._extract_usage(response)
            if usage:
                span.update(usage=usage)
            span.update(output={"tokens": usage or {}})
            span.end()
        except Exception as exc:  # noqa: BLE001 —— on_chat_model_end/on_llm_end 共用,覆盖两条路径
            logger.warning("Langfuse close llm span 失败(旁路忽略): %s", exc)

    def on_chat_model_end(self, response: Any, *, run_id: uuid.UUID, **kwargs):
        self._close_llm_span(run_id, response)

    def on_llm_end(self, response: Any, *, run_id: uuid.UUID, **kwargs):
        # 流式(astream)路径终点;invoke 路径两个回调都会触发,pop 幂等兜底
        self._close_llm_span(run_id, response)

    def on_tool_start(self, serialized: dict, input_str: str, *,
                      run_id: uuid.UUID, run_name: str | None = None, **kwargs):
        try:
            span = self._trace.span(
                name=run_name or "tool", input={"input": input_str[:200]})
            self._spans[str(run_id)] = span
        except Exception as exc:  # noqa: BLE001
            logger.warning("Langfuse on_tool_start 失败(旁路忽略): %s", exc)

    def on_tool_end(self, output: str, *, run_id: uuid.UUID, **kwargs):
        try:
            span = self._spans.pop(str(run_id), None)
            if span:
                span.update(output={"output": output[:500]})
                span.end()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Langfuse on_tool_end 失败(旁路忽略): %s", exc)

    def set_intent(self, intent: str):
        """intent_node 直接调用，绕开 LangGraph metadata 拷贝问题。"""
        self._intent = intent

    def flush(self, **kwargs):
        intent = self._intent or self._meta.get("intent")
        if intent:
            self._trace.update(metadata={"intent": intent})
        self._trace.update(output={"status": "completed"})
        self._lf.flush()
