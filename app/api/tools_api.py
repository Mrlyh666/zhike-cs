"""Ch08 T5: 工具清单 API(GET /api/tools + POST /api/tools/refresh)。"""
from fastapi import APIRouter, Request

router = APIRouter()


@router.get("/api/tools")
def get_tools(request: Request):
    """查看当前注册的工具清单(含来源和权限)。"""
    registry = getattr(request.app.state, "registry", None)
    if registry is None:
        return []
    entries = []
    for t in registry.as_list():
        source = registry._sources.get(t.name, "unknown")
        perm = "write" if t.name in registry._factories else "read"
        entries.append({
            "name": t.name,
            "description": t.description or "",
            "source": source,
            "permission": perm,
        })
    return entries


@router.post("/api/tools/refresh")
async def refresh_tools(request: Request):
    """触发 MCP 重发现:重建 Client,全量替换 mcp:* 条目。"""
    registry = getattr(request.app.state, "registry", None)
    mgr = getattr(request.app.state, "mcp_mgr", None)
    if registry is None or mgr is None:
        return {"servers": [], "tools": []}
    servers = await mgr.refresh(registry)
    return {"servers": servers, "tools": [t.name for t in registry.as_list()]}
