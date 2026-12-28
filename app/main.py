"""知客 · 电商智能客服(Ch01 纯对话)FastAPI 入口。"""
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import FileResponse

from app.api.chat import router
from app.api.kb import router as kb_router
from app.api.context import router as context_router
from app.api.tools_api import router as tools_router
from app.api.csat import router as csat_router
from app.api.flywheel_api import router as flywheel_router
from app.api.observability_api import router as observability_router
from app.api.topics_api import router as topics_router
from app.api.rag_eval_api import router as rag_eval_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """生产 checkpointer + Ch08 注册中心/MCP 初始化。

    测试不触发(lifespan 未跑时 /chat 内 fallback InMemorySaver)。
    """
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    # Ch08: 注册中心 + MCP 动态发现
    from app.tools.registry import ToolRegistry, init_global_registry
    from app.tools.ecommerce import query_order, query_product
    from app.tools.faq import query_faq
    from app.tools.ticket import make_create_ticket_tool

    registry = ToolRegistry()
    # Ch08: query_logistics 下线,物流查询由 mcp:logistics Server 接管(spec §9)
    for t in (query_order, query_product, query_faq):
        registry.register(t, source="builtin")
    registry.register_factory(
        "create_ticket", lambda cid: make_create_ticket_tool(cid or 0), source="builtin"
    )
    app.state.registry = registry
    init_global_registry(registry)  # H3: 节点函数无 Request,用全局单例

    # MCP 动态发现(连不上的 Server 优雅跳过)
    from app.api.mcp_client import McpManager
    mgr = McpManager()
    app.state.mcp_mgr = mgr
    if mgr._servers:
        await mgr.discover_and_register(registry)

    # 预热对话模型客户端:ChatOpenAI 首构 ~30s(transformers 懒加载 + httpx
    # 客户端构造),在首个 /chat 的事件循环里做会冻结全服务(2026-12-28 排障)。
    # 只热身不缓存实例,get_llm() 仍每次现读 Settings()(评审约定)。
    import asyncio

    from app.core.llm import get_llm

    try:
        await asyncio.to_thread(get_llm)
    except Exception:  # noqa: BLE001 —— fail-open:模型起不来让首个请求自己报错
        pass

    # 预热 DB 连接池:首个 MySQL 连接过代理要 ~30s,在启动期付掉,
    # 首个 /tickets、/chat 直接复用池中连接(2026-12-28 排障)。
    from app.db.session import engine

    try:
        await asyncio.to_thread(lambda: engine.connect().close())
    except Exception:  # noqa: BLE001 —— fail-open:DB 起不来让调用方自己降级
        pass

    async with AsyncSqliteSaver.from_conn_string("data/checkpoints.db") as saver:
        await saver.setup()
        app.state.checkpointer = saver
        yield
    app.state.checkpointer = None
    app.state.registry = None
    app.state.mcp_mgr = None


app = FastAPI(title="zhike-cs", version="0.1.0", lifespan=lifespan)
app.include_router(router)
app.include_router(kb_router)
app.include_router(context_router)
app.include_router(tools_router)
app.include_router(csat_router)
app.include_router(flywheel_router)
app.include_router(observability_router)
app.include_router(topics_router)
app.include_router(rag_eval_router)


@app.get("/")
def index() -> FileResponse:
    """聊天页面(星露谷风,对接 /chat SSE)。"""
    return FileResponse("static/index.html")


@app.get("/admin")
def admin_console() -> FileResponse:
    """后台首页:各模块卡片总览(并行 fetch 各模块 stats,fail-open)。"""
    return FileResponse("static/admin.html")


@app.get("/kb")
def kb_console() -> FileResponse:
    """知识库运维台(§4 六区块;静态页 T7 落盘)。"""
    return FileResponse("static/kb.html")


@app.get("/review")
def review_console() -> FileResponse:
    """Ch09 飞轮待审队列后台页。"""
    return FileResponse("static/review.html")


@app.get("/observability")
def observability_console() -> FileResponse:
    """Ch09 观测与成本页。"""
    return FileResponse("static/observability.html")


@app.get("/rag-eval")
def rag_eval_console() -> FileResponse:
    """RAG 评估后台页(Ch04 四策略对照/证据覆盖/端到端)。"""
    return FileResponse("static/rag_eval.html")


@app.get("/topics")
def topics_console() -> FileResponse:
    """Ch10 主题分布页(17 类问题量,哪类堆得多一眼看出)。"""
    return FileResponse("static/topics.html")


@app.get("/topics/questions")
def topics_questions_console() -> FileResponse:
    """Ch10 类目问题列表页(按 label 过滤)。"""
    return FileResponse("static/topics_questions.html")


@app.get("/acceptance/eval")
def acceptance_eval_console() -> FileResponse:
    """分类器验收 · 评测详情(F1 报告 + 训练曲线)。"""
    return FileResponse("static/acceptance_eval.html")


@app.get("/acceptance/data")
def acceptance_data_console() -> FileResponse:
    """分类器验收 · 数据产物(三份 split 概览 + 样例)。"""
    return FileResponse("static/acceptance_data.html")


@app.get("/acceptance/errors")
def acceptance_errors_console() -> FileResponse:
    """分类器验收 · 错例复核(逐样本 预测vs真实)。"""
    return FileResponse("static/acceptance_errors.html")
