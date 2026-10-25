"""喵帮忙 · 电商智能客服(Ch01 纯对话)FastAPI 入口。"""
from fastapi import FastAPI
from fastapi.responses import FileResponse

from app.api.chat import router

app = FastAPI(title="mewhelp", version="0.1.0")
app.include_router(router)


@app.get("/")
def index() -> FileResponse:
    """聊天页面(星露谷风,对接 /chat SSE)。"""
    return FileResponse("static/index.html")
