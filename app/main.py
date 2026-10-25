"""喵帮忙 · 电商智能客服(Ch01 纯对话)FastAPI 入口。"""
from fastapi import FastAPI

from app.api.chat import router

app = FastAPI(title="mewhelp", version="0.1.0")
app.include_router(router)
