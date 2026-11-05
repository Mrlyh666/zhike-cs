"""Ch08 T2: 工具参数 jsonschema 校验(spec §5)。

引擎在调工具前校验入参;不合法时拦截,把错误包成 {"tool_error": ...}
文本回灌(模型可自行修正重试),不抛穿、不真调工具。
"""
import json
from typing import Any

from langchain_core.tools import BaseTool


def schema_of(tool: BaseTool) -> dict[str, Any]:
    """取工具入参 JSON Schema(pydantic args_schema → model_json_schema)。"""
    schema = getattr(tool, "args_schema", None)
    if schema is None:
        return {}
    try:
        return schema.model_json_schema()
    except AttributeError:
        return {}


def validate_tool_args(tool: BaseTool, args: dict) -> str | None:
    """校验入参;合法返回 None,不合法返回 {"tool_error": ...} JSON 文本。"""
    try:
        import jsonschema

        jsonschema.validate(instance=args, schema=schema_of(tool))
        return None
    except jsonschema.ValidationError as exc:
        where = ".".join(str(p) for p in exc.absolute_path) or "入参"
        return json.dumps(
            {"tool_error": f"{tool.name} 参数不合法 [{where}]: {exc.message}"},
            ensure_ascii=False,
        )
    except Exception as exc:  # schema 本身坏等意外,拦截但不阻塞
        return json.dumps(
            {"tool_error": f"{tool.name} 参数校验异常: {exc}"}, ensure_ascii=False
        )
