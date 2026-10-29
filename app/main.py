"""喵帮忙 · 电商智能客服(Ch01 纯对话)FastAPI 入口。"""
from fastapi import FastAPI
from fastapi.responses import FileResponse

from app.api.chat import router
from app.api.kb import router as kb_router

app = FastAPI(title="mewhelp", version="0.1.0")
app.include_router(router)
app.include_router(kb_router)


@app.get("/")
def index() -> FileResponse:
    """聊天页面(星露谷风,对接 /chat SSE)。"""
    return FileResponse("static/index.html")


@app.get("/kb")
def kb_console() -> FileResponse:
    """知识库运维台(§4 六区块;静态页 T7 落盘)。"""
    return FileResponse("static/kb.html")
