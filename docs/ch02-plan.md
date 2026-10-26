# Ch02 · Function Calling 工具调用 实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 给 mewhelp 客服 `/chat` 装上 Function Calling:模型单轮自选五个工具(查订单/商品/物流/FAQ/建工单),结果回灌收敛,流式回答带工具状态帧,聊天记录落 MySQL。

**Architecture:** 拍板见 `docs/ch02-spec.md` §4——多轮历史仍以内存 `SessionStore` 为准(`messages` 表只落痕);工具编排手写单轮(`bind_tools` 第一枪 → 执行+状态帧 → `ToolMessage` 回灌 → 第二枪 `astream` 收敛),不用 AgentExecutor;`create_ticket` 用闭包工厂注入 `conversation_id`,写工具不重试。

**Tech Stack:** Python 3 / FastAPI / SQLAlchemy 2.x + PyMySQL / MySQL 8 (docker compose) / LangChain `@tool` + `bind_tools` / pytest(asyncio_mode=auto)。

**Spec:** `docs/ch02-spec.md`(计划从 spec 出发,执行者须同时读它)

## Global Constraints

- 技术栈定死:FastAPI + SQLAlchemy + MySQL + LangChain `@tool`;不得换(用户工作要求 4)
- 模型层沿用 Ch01:`get_llm()` 现读 `Settings()`,勿加缓存(`app/core/llm.py` 不动)
- SSE 帧协议:保留 `{"content": ...}` 与 `data: [DONE]\n\n`;新增 `{"type":"tool","name":...,"args":{...}}` 状态帧、`{"type":"error","message":...}` 错误帧(spec §7)
- 单轮保证:第二枪再带 tool_calls 一律忽略;content 为空时推兜底文本"抱歉,这个问题我暂时处理不了,已为您记录,建议转人工客服"(spec §7)
- 超时 5s、重试 1 次**仅限只读工具**;`create_ticket` 不重试(spec §8)
- `order_id` 防编造两层护栏(引导 SystemMessage + 原文子串校验)是 Ch01 资产,`/extract` 路径不动
- 涉及 SQLAlchemy 2.x / LangChain API 写法,该任务实现前先 Context7 查最新文档(用户工作要求 3)
- 每任务完成即 commit;`.env` 不入库
- Task 8(聊天页)走 Vibe Coding:不套 TDD/review,用户描述效果直接改(用户工作要求 1 的例外)

## Review Focus

1. **第一枪混合输出**:模型边发工具申请边吐文本("我帮您查一下…")→ 文本须先流式吐出再推状态帧,且该文本落 `messages.content`、tool_calls 落 JSON 列,两不丢。测试见 Task 6。
2. **第二枪空 content + 再带 tool_calls**:忽略工具后若无文本可吐,必须推兜底文本帧,保证响应必有终止输出。测试见 Task 6。
3. **DB 不可用**:`/chat` 不得 500——降级纯对话 + error 帧;依赖 DB 的工具失败走错误文本回灌。测试见 Task 6。
4. **写工具重复建单**:`create_ticket` 超时后重试会建两张单——超时不重试,错误文本回灌。测试见 Task 5。
5. **tool 消息落库完整性**:assistant(tool_calls) 与 tool(tool_call_id) 两条都必须落,role 枚举 user/assistant/tool。测试见 Task 2、Task 6。

---

### Task 1: DB 基建——docker MySQL + 四张表模型 + 会话连接

**Files:**
- Create: `docker-compose.yml`
- Create: `app/db/__init__.py`、`app/db/models.py`、`app/db/session.py`
- Modify: `app/core/config.py`(增 `db_url` 字段)、`.env.example`(增 `DB_URL` 行)、`requirements.txt`(增 `sqlalchemy`、`pymysql`,版本 pip freeze 锁定)
- Test: `tests/test_db.py`

**Interfaces:**
- Consumes: `app/core/config.py` 的 `Settings`(pydantic-settings,现读)
- Produces: `Base`(`app/db/models.py`,declarative base);模型类 `Conversation`/`Message`/`Faq`/`Ticket`;`app.db.session.get_engine() -> Engine`、`SessionLocal = sessionmaker(bind=get_engine())`。`DB_URL` 环境变量可覆盖(测试用 `sqlite:///:memory:` / `sqlite:///tmp.db`)。

表结构照 spec §5 原文(字段名、枚举值、主外键逐字采用):`faq(id,question,answer,category)`、`conversations(id,session_id UNIQUE,user,status ENUM('open','handled'),created_at)`、`messages(id,conversation_id FK,role ENUM('user','assistant','tool'),content TEXT,tool_calls JSON NULL,tool_call_id VARCHAR NULL,created_at)`、`tickets(ticket_no PK 自增,conversation_id FK,description,ticket_type,status ENUM('open','processing','resolved'),created_at)`。

- [ ] **Step 1: Context7 查 SQLAlchemy 2.x Declarative + Enum + JSON 列写法**
- [ ] **Step 2: 写失败测试** `tests/test_db.py`:`DB_URL=sqlite:///` 下 `Base.metadata.create_all` 建表;用 SessionLocal 插一条 Conversation + Message(role='tool',tool_call_id='c1')+ Ticket + Faq,回读断言字段与枚举;断言 `tickets.ticket_no` 自增主键
- [ ] **Step 3: 跑测试确认失败**:`pytest tests/test_db.py -v` → FAIL(模块不存在)
- [ ] **Step 4: 实现** `docker-compose.yml`(mysql:8,3306,库 mewhelp,root/root,utf8mb4)、`models.py`、`session.py`、config/env/requirements 增量
- [ ] **Step 5: 跑测试确认通过** `pytest tests/test_db.py -v` → PASS;全量 `pytest` → 原有 19 例不回归
- [ ] **Step 6: Commit** `feat(ch02): db foundation - mysql via docker, four tables`

### Task 2: 灌数脚本 + 落痕写入器

**Files:**
- Create: `app/db/seed.py`(幂等灌 `faq` 测试数据;**必须含"退货政策"条目、故意不含任何"邮费"条目**——验收 3 依赖)
- Create: `app/db/log.py`(落痕写入器:供 Task 6 的 `/chat` 调)
- Test: `tests/test_db_log.py`

**Interfaces:**
- Consumes: Task 1 的 `SessionLocal`、模型类
- Produces:
  - `app/db/seed.py`:`python -m app.db.seed` 可执行,幂等(faq 表已有数据则跳过)
  - `app/db/log.py`:
    - `ensure_conversation(session_id: str, user: str) -> int`(返回 conversation.id,存在即复用)
    - `append_message(conversation_id: int, role: str, content: str, tool_calls: list|None = None, tool_call_id: str|None = None) -> None`(同步追加,自行 commit;DB 异常不向上抛,记日志吞掉——落痕不应打断对话)
    - `mark_handled(conversation_id: int) -> None`(create_ticket 成功后调,status='handled')

- [ ] **Step 1: 写失败测试**:seed 幂等(跑两次 faq 条数不变、含"退货"、不含"邮费");append_message 落 tool 角色消息带 tool_call_id;DB 故意指向不可用 URL 时 append_message 不抛异常
- [ ] **Step 2: 跑测试确认失败** `pytest tests/test_db_log.py -v` → FAIL
- [ ] **Step 3: 实现 seed.py 与 log.py**
- [ ] **Step 4: 跑测试确认通过**;全量 `pytest` 无回归
- [ ] **Step 5: Commit** `feat(ch02): seed script + audit-trail writer`

### Task 3: 随机数据工具(query_order / query_product / query_logistics)

**Files:**
- Create: `app/tools/__init__.py`、`app/tools/ecommerce.py`
- Test: `tests/test_tools_ecommerce.py`

**Interfaces:**
- Consumes: 无(纯函数,不接真实 API 不建表)
- Produces: LangChain `@tool` 三个:`query_order(order_id: str) -> str`、`query_product(keyword: str) -> str`、`query_logistics(order_id: str) -> str`,返回**结构化 JSON 字符串**(ensure_ascii=False)。固定演示单号:`1001` 订单(状态"已发货");其他单号随机生成;物流含物流公司+轨迹两条。

- [ ] **Step 1: Context7 查 LangChain `@tool` 装饰器(1.x)参数 schema 推导写法**
- [ ] **Step 2: 写失败测试**:每个工具可 invoke 返回可 `json.loads` 的 str;`query_order("1001")` 含订单号"1001";三个工具 `.name` 分别正确;`.args_schema` 必填字段存在
- [ ] **Step 3: 跑测试确认失败** `pytest tests/test_tools_ecommerce.py -v` → FAIL
- [ ] **Step 4: 实现三个工具**
- [ ] **Step 5: 跑测试确认通过**;全量无回归
- [ ] **Step 6: Commit** `feat(ch02): demo ecommerce tools with random data`

### Task 4: DB 工具(query_faq / create_ticket)

**Files:**
- Create: `app/tools/faq.py`、`app/tools/ticket.py`
- Test: `tests/test_tools_db.py`

**Interfaces:**
- Consumes: Task 1 `SessionLocal`/`Faq`/`Ticket`、Task 2 `seed`
- Produces:
  - `@tool query_faq(keyword: str) -> str`:SQL LIKE `%keyword%` 查 `faq.question`,命中多条取前 3 条拼 JSON;未命中返回 `{"found": false}` JSON(返回文本,不抛)
  - `make_create_ticket_tool(conversation_id: int) -> BaseTool`:**闭包工厂**,返回 `@tool create_ticket(description: str, ticket_type: str) -> str`,写 `tickets` 表(默认 status='open')并调 `mark_handled`,返回含 `ticket_no` 的 JSON 字符串;`conversation_id` 不在 args_schema 中(模型不可见,spec §8)

- [ ] **Step 1: 写失败测试**(SQLite):seed 后 `query_faq("退货")` 命中;`query_faq("邮费")` 返回 found=false;`make_create_ticket_tool(1)` 产物 ticket_no 为非空、tickets 表多一行、conversations.status 变 'handled';其 args_schema 无 conversation_id
- [ ] **Step 2: 跑测试确认失败** → FAIL
- [ ] **Step 3: 实现两个工具**
- [ ] **Step 4: 跑测试确认通过**;全量无回归
- [ ] **Step 5: Commit** `feat(ch02): faq & ticket db tools`

### Task 5: 工具基础设施(registry:注册、超时、重试、错误处理)

**Files:**
- Create: `app/tools/registry.py`
- Test: `tests/test_registry.py`

**Interfaces:**
- Consumes: Task 3/4 的全部工具
- Produces:
  - `TOOLS: list[BaseTool]`——模块级只读工具注册表(query_order/query_product/query_logistics/query_faq)
  - `build_request_tools(conversation_id: int) -> list[BaseTool]`——`TOOLS + [make_create_ticket_tool(conversation_id)]`
  - `async run_tool(tool: BaseTool, args: dict) -> str`——`asyncio.wait_for(tool.ainvoke(args), timeout=5)`;只读工具超时/失败重试 1 次,`create_ticket` 不重试;任何异常返回错误 JSON 文本 `{"tool_error": "..."}`(不抛穿,SPEC §8)

- [ ] **Step 1: 写失败测试**:TOOLS 恰含 4 个只读工具;`run_tool` 对超时桩(async sleep 10s 的假工具)返回 tool_error 文本且只读重试后仍错误、不抛;写工具桩超时只执行 1 次;异常桩返回 tool_error
- [ ] **Step 2: 跑测试确认失败** → FAIL
- [ ] **Step 3: 实现 registry.py**
- [ ] **Step 4: 跑测试确认通过**;全量无回归
- [ ] **Step 5: Commit** `feat(ch02): tool registry with timeout/retry/error handling`

### Task 6: /chat 单轮编排改造 + SessionStore 扩展

**Files:**
- Modify: `app/context/session.py`(append 扩展:支持直接追加 `AIMessage`/`ToolMessage`;token 估算对 content 非 str 的消息按 0 处理,不再假设 str)
- Modify: `app/api/chat.py`(chat() 编排;SSE 帧;`ChatRequest` 增 `client_id: str = ""`)
- Modify: `app/prompts/system.py`(System Prompt 追加工具使用引导:数据类问题选工具,拿不准不硬调)
- Test: `tests/test_chat_tools.py`(FakeLLM 桩,沿用 Ch01 测试桩手法,桩必须是 async)

**Interfaces:**
- Consumes: Task 2 `ensure_conversation`/`append_message`/`mark_handled`、Task 5 `build_request_tools`/`run_tool`、Ch01 `SessionStore`/`trim_to_budget`/`get_llm`/`get_system_message`
- Produces: 改造后的 `POST /chat`(流程照 spec §7 七步原文:第一枪 bind_tools astream → 纯文本直吐 / 有 tool_calls 则推 tool 状态帧 → run_tool → 落两条消息 → 回灌 ToolMessage → 第二枪 astream → 落库 + 内存历史含工具交换);新 SSE 帧 `{"type":"tool",...}`、`{"type":"error",...}`;`extract_after_sales`/`/extract`/`/health` 不动

- [ ] **Step 1: 写失败测试**(FakeLLM 桩,全部 async):
  1. 无工具意图 → 行为与 Ch01 相同(content 流式、[DONE])
  2. 第一枪返回 AIMessage(tool_calls=[{name:'query_faq',args:{...}}]) → 收到 `type:tool` 状态帧 → 第二枪收到 ToolMessage(桩断言入参含 tool 消息)→ content 流式 → 落库含 assistant(tool_calls)+tool 两条 role
  3. 第一枪混合输出(文本+tool_calls)→ 文本先于状态帧出现
  4. 第二枪再带 tool_calls 且 content 空 → 收到兜底文本帧
  5. `DB_URL` 指向不可用库 → 不 500,收到 error 帧,回答照常流式
  6. create_ticket 场景 → conversations.status='handled'
- [ ] **Step 2: 跑测试确认失败** `pytest tests/test_chat_tools.py -v` → FAIL
- [ ] **Step 3: 实现 session.py 扩展 + chat.py 编排 + system prompt 增量**
- [ ] **Step 4: 跑测试确认通过**;全量 `pytest` 无回归(Ch01 19 例 + 本章新增)
- [ ] **Step 5: Commit** `feat(ch02): single-shot tool orchestration in /chat with SSE tool frames`

### Task 7: 工具选择评估集(替代 TDD 的评估验证)

**Files:**
- Create: `evals/tool_call_samples.json`(标注样例:问句 → 期望工具名或期望不调工具;**必须含**验收三条原文问句:「订单 1001 的物流到哪了」→ query_logistics、「退货政策是什么」→ query_faq、「邮费是多少」→ 期望 query_faq 未命中即 found=false 的漏召回复核)
- Modify: `evals/run_eval.py`(增 `run_tool_selection()`:走与 `/chat` 同一编排入口——第一枪 tool_calls 与期望比对,统计命中率;纯 Prompt 类无新样例则不重复跑)

**Interfaces:**
- Consumes: Task 5 `build_request_tools`/`TOOLS`、`get_llm`、`get_system_message`
- Produces: `python evals/run_eval.py` 输出工具选择命中率;漏召回("邮费")复核结果记入 dev-notes

- [ ] **Step 1: 编写标注样例(≥8 条:三条验收问句 + 订单/商品各一 + 不该调工具的寒暄 2 条)**
- [ ] **Step 2: 实现 run_tool_selection()(需 `.env` 真实端点)**
- [ ] **Step 3: 跑 `python evals/run_eval.py`**,记录命中率与"邮费"漏召回结果到 dev-notes(漏召回是预期,验收 3)
- [ ] **Step 4: Commit** `feat(ch02): tool-selection eval set`

### Task 8: 聊天页工具徽章(Vibe Coding 例外,不套 TDD/review)

**Files:**
- Modify: `static/index.html`

**Interfaces:**
- Consumes: Task 6 的新 SSE 帧(`type:tool` 状态帧渲染徽章,`type:error` 兼容渲染;`{"content"}`/`[DONE]` 原逻辑不动)
- Produces: 气泡内工具轨迹小徽章(工具名中文标签,如"🔍 查物流");请求体带 `client_id`(首次加载生成随机串存 localStorage,spec 拍板 2)

- [ ] **Step 1: 用户描述效果,直接改**(不写测试、不走评审;改完起服务请用户浏览器验收三条问句)

### Task 9: 终验与交付

- [ ] **Step 1: 全量 `pytest`** → 全绿
- [ ] **Step 2: 端到端演示**:`docker compose up -d` → `python -m app.db.seed` → `uvicorn app.main:app --port 8000` → 浏览器跑验收三条问句
- [ ] **Step 3: 整分支终审(Superpowers code review;Task 8 页面改动除外)**
- [ ] **Step 4: dev-notes/ch02.md 补齐各阶段;交付演示命令+测试结果+文档路径**
