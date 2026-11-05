"""喵帮忙 · 电商智能客服(Ch01 纯对话)FastAPI 入口。"""
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import FileResponse

from app.api.chat import router
from app.api.kb import router as kb_router
from app.api.context import router as context_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """生产 checkpointer:AsyncSqliteSaver 存 data/checkpoints.db。

    测试不触发(lifespan 未跑时 /chat 内 fallback InMemorySaver)。
    """
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    async with AsyncSqliteSaver.from_conn_string("data/checkpoints.db") as saver:
        await saver.setup()
        app.state.checkpointer = saver
        yield
    app.state.checkpointer = None


app = FastAPI(title="mewhelp", version="0.1.0", lifespan=lifespan)
app.include_router(router)
app.include_router(kb_router)
app.include_router(context_router)


@app.get("/")
def index() -> FileResponse:
    """聊天页面(星露谷风,对接 /chat SSE)。"""
    return FileResponse("static/index.html")


@app.get("/kb")
def kb_console() -> FileResponse:
    """知识库运维台(§4 六区块;静态页 T7 落盘)。"""
    return FileResponse("static/kb.html")
