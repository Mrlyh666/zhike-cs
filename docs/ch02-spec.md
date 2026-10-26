# Ch02 · 给客服系统装上查数据的能力（Function Calling）— 设计规格

- 状态:草案,待用户评审
- 日期:2026-10-26
- 上游需求:`docs/ch02-requirements.md`
- 前置:Ch01 纯对话内核(`docs/ch01-spec.md`),已合入 main
- 流程:Superpowers(brainstorm 定稿 → writing-plans → 逐任务实现)

## 1. 意图与为什么

在 Ch01 纯对话内核之上,让模型通过 Function Calling 自己决定调什么工具(查订单/商品/物流/FAQ/建工单),把客服从"只能聊"升级为"能查数据、能办事";同时把项目基建从纯应用升级为正式分层骨架(FastAPI + SQLAlchemy + MySQL),为后续章节打地基。验证「模型定工具 → 执行 → 回灌收敛」的单轮工具链路。

## 2. 目标 / 非目标 / 反目标

**目标**
- G1 基建正式化:FastAPI + SQLAlchemy 分层骨架;Docker 起 MySQL;四张表(`faq`/`conversations`/`messages`/`tickets`)并灌测试数据
- G2 用 LangChain `@tool` 定义五个业务工具:`query_order`/`query_product`/`query_logistics`(工具内部随机生成数据,不接真实 API 不建表)、`query_faq`(SQL LIKE 查表)、`create_ticket`(写表)
- G3 工具基础设施:注册管理、参数 Schema 校验(由 @tool 的 Pydantic schema 承担)、执行错误处理、超时重试;工具结果回灌模型组织回答
- G4 工具链接入 `/chat`:「模型定工具 → 执行 → 回灌收敛」单轮;最终回答 token 流式;工具执行段推 SSE 状态帧;聊天页气泡显示工具轨迹徽章
- G5 聊天记录(含工具调用与结果)落 `conversations`/`messages` 表

**非目标(本章不做)**
- 多轮自动循环的 Agent Loop(只单轮:模型调一次工具就收敛)
- 向量检索、RAG
- 工具接真实外部 API;登录/鉴权;会话持久化多轮历史(见 §4 拍板 1)

**反目标(技术可行也不做)**
- 不引入 AgentExecutor(见 §4 拍板 3)
- 不做工具结果的缓存/复用

## 3. 约束

- 技术栈定死:FastAPI + SQLAlchemy + MySQL(Docker) + LangChain `@tool`;不得自行更换
- 模型层沿用 Ch01:统一 OpenAI 协议,`.env` 可换后端;要求所用模型支持 function calling(当前 qwen3.8-max 支持)
- 涉及 FastAPI / SQLAlchemy / LangChain API 的写法,实现前一律先用 Context7 查最新文档
- 聊天页改造走 Vibe Coding(不套 brainstorm/TDD/review);其余走 Superpowers 全流程,不可单测的纯数据/标注类任务用评估集验证替代 TDD
- 过程留痕:`dev-notes/ch02.md` 随阶段滚动追记

## 4. 拍板与取舍

**拍板 1 · 多轮历史以内存为准(B)**(用户已选)
- 多轮对话历史继续走 Ch01 内存 `SessionStore` + `trim_to_budget` 裁剪,`messages` 表只做**追加落痕**(审计/留痕),两套并存。
- **工具交换计入内存历史**(builder check 拍板,我的 call):含工具的轮次把 `AIMessage(tool_calls=…)` + `ToolMessage` 也追加进内存历史,下一轮模型能记得查过什么;为此 `context/session.py` 需小幅扩展(append 支持 AIMessage/ToolMessage,token 估算对 content 非 str 的消息跳过),不是"原样沿用"。
- 考虑过并放弃:MySQL 为准(历史从 DB 读)——更统一,但要重做 Ch01 会话模块与裁剪逻辑,超出本章"装查数据能力"的主旨 → 留后续章节。

**拍板 2 · 用户标识 = 匿名 client_id(A)**(用户已选)
- 聊天页首次加载生成随机串存 localStorage,每个请求携带,`conversations.user` 落它;后续接登录时替换生成逻辑。不引入登录体系。

**拍板 3 · 工具编排 = 手写单轮(B)**(用户已选)
- `llm.bind_tools(tools)` 发第一枪 → 返回带 `tool_calls` 就执行工具、推状态帧、落库 → 拼上 `ToolMessage` 回灌 → 第二枪 `astream` 流式收敛。
- 考虑过并放弃:`create_tool_calling_agent` + `AgentExecutor(max_iterations=1)`——Executor 是为多轮循环设计的,工具状态帧、逐条消息落库时机、错误路径都被封装难控制,单轮场景是负资产。
- LangChain 只用 `@tool` 与 `bind_tools` 两个原语;Ch01 的 `event_stream` 结构平滑演化。

## 5. 数据库设计(MySQL 8,Docker)

`docker-compose.yml` 起 `mysql:8`,端口 3306,库 `mewhelp`,开发凭据 root/root(仅演示,不入生产)。建表用 SQLAlchemy 模型 + `create_all`(演示规模,不引 Alembic);灌数据脚本独立可重跑。

```
faq            id PK 自增 | question VARCHAR | answer TEXT | category VARCHAR
conversations  id PK 自增 | session_id VARCHAR UNIQUE | user VARCHAR | status ENUM('open','handled') | created_at DATETIME
messages       id PK 自增 | conversation_id FK→conversations.id | role ENUM('user','assistant','tool')
               | content TEXT | tool_calls JSON NULL | tool_call_id VARCHAR NULL | created_at DATETIME
tickets        ticket_no PK 自增 | conversation_id FK→conversations.id | description TEXT
               | ticket_type VARCHAR | status ENUM('open','processing','resolved') | created_at DATETIME
```

- `messages.tool_calls` 存 assistant 消息的原始 tool_calls 数组(模型申请);`tool_call_id` 供 role=tool 的结果消息关联申请。
- 灌测试数据:`faq` 若干条(必须含"退货政策"类条目;**故意不含"邮费"**,验收 3 的漏召回是预期);`tickets` 初始为空由运行时产生;订单/商品/物流不建表(工具内随机生成)。

## 6. 架构 / 模块结构

在 Ch01 结构上增量:

```
app/
├─ api/chat.py        # /chat 编排改造:第一枪 → 工具? → 执行+状态帧 → 回灌 → astream 收敛;/extract、/health 不动
├─ core/              # config.py / llm.py 原样沿用(get_llm 现读 Settings)
├─ db/                # 新增
│  ├─ models.py       # 四张表 SQLAlchemy 模型
│  ├─ session.py      # engine + SessionLocal
│  └─ seed.py         # 灌 faq 测试数据(幂等)
├─ context/session.py # SessionStore / trim_to_budget 沿用,小幅扩展以记工具消息(拍板 1)
├─ tools/             # 新增
│  ├─ registry.py     # 工具注册表:注册、按名取、Schema、错误处理、超时重试包装
│  ├─ ecommerce.py    # query_order / query_product / query_logistics(随机数据)
│  ├─ faq.py          # query_faq(SQL LIKE)
│  └─ ticket.py       # create_ticket(写 tickets 表)
├─ prompts/system.py  # 追加工具使用引导(有数据类问题选工具,拿不准不硬调)
└─ schemas/chat.py    # ChatRequest 增 client_id 字段
static/index.html     # Vibe Coding:气泡工具徽章 + SSE 状态帧渲染
docker-compose.yml    # 新增:MySQL
requirements.txt      # 增 sqlalchemy、pymysql、docker-compose 无需 py 依赖
```

## 7. /chat 编排流程(核心)

```
POST /chat {session_id?, client_id, message}
1. 内存历史 + system + 本轮 user → trim_to_budget → llm.bind_tools(TOOLS)
2. 第一枪 astream:
   - 纯文本回复(无工具意图)→ 直接流式吐给客户端,流程同 Ch01
   - 返回 tool_calls → 纯工具调用帧无 content;混合文本先流式吐出再推状态帧
3. 有工具调用时:
   a. 推 SSE 状态帧 {type:"tool", name, args}(客户端渲染徽章)
   b. registry 执行(超时 5s、重试 1 次,失败返回错误文本 ToolMessage 不中断会话)
   c. 落库:assistant(tool_calls) + tool(tool_call_id) 两条消息
   d. 消息序列拼 [system, 历史, user, assistant(tool_calls), ToolMessage] → 第二枪 astream
4. 第二枪逐 token 吐 {content} 帧;结束 [DONE];assistant 最终回答 + 本轮 user 落库
5. conversations:首次见 session_id 建行,之后更新 handled 状态由 create_ticket 触发
```

- SSE 帧协议:现有 `{"content": "..."}` 与 `[DONE]` 不变;新增 `{"type":"tool","name":"query_logistics","args":{...}}` 状态帧与 `{"type":"error","message":...}` 错误帧(取代 Ch01 的裸 error 对象,前端需兼容两种)。
- 单轮保证:第二枪返回若再带 tool_calls,直接忽略工具、按文本收敛(本章不做循环);若第二枪只有 tool_calls 而 content 为空(builder check 补充,我的 call),推固定兜底文本帧"抱歉,这个问题我暂时处理不了,已为您记录,建议转人工客服"并照常落库,保证循环必有终止输出。
- 第一枪混合输出(builder check 补充,我的 call):模型在发起工具调用的同时吐了文本(如"我帮您查一下…")→ 文本先照常流式吐出,随后再推工具状态帧;该文本存入对应 assistant 消息的 `content` 列,`tool_calls` 存 JSON 列,两不冲突。
- DB 故障降级(builder check 补充,我的 call):`conversations` 行在流开始前惰性创建;MySQL 不可用时 `/chat` 不硬 500,降级为 Ch01 纯对话行为——推 error 帧、不调工具、回答照常流式;依赖 DB 的工具(query_faq/create_ticket)执行失败则按工具错误路径把错误文本回灌模型。
- 客户端断连:同 Ch01,不入库半截回答。

## 8. 工具基础设施(tools/registry.py)

- 注册表:`list[BaseTool]` 单一来源,`/chat` 从注册表取 `bind_tools`;新工具只加文件 + 注册,不改编排代码。
- **会话上下文注入**(builder check 补充,我的 call):`create_ticket` 需要 `conversation_id`,但该值不进模型可见的参数 Schema——工具用闭包工厂(每个请求构造绑定了当前 conversation_id 的工具实例)注入;registry 的注册表保持模块级单一来源,请求期只做实例绑定,不重建注册表。
- **重试幂等**(builder check 补充,我的 call):超时 5s、重试 1 次只适用于**只读工具**(query_*);`create_ticket` 是 DB 写,超时后**不重试**(避免重复建单),超时按错误文本回灌模型。
- Schema 校验:LangChain `@tool` 自带 args Pydantic schema,`bind_tools` 下发模型;执行前 `tool.invoke` 已按 schema 校验,非法参数走错误处理路径。
- 错误处理:工具内部 try/except,失败返回结构化错误文本(不抛穿 SSE);超时/失败均以错误文本 ToolMessage 回灌模型,让模型向用户致歉/建议转人工。
- 随机数据工具:固定几个演示单号(如订单 1001),其余随机;返回结构化 JSON 字符串。

## 9. 验证策略

- **可单测部分**:db 模型/CRUD、query_faq LIKE 语义、create_ticket 写表、registry 注册/超时/重试/错误处理、SSE 帧格式——pytest,MySQL 依赖用 SQLite 内存库替换 engine(模型层不写 MySQL 方言特性)。
- **评估集替代 TDD 的部分**:「模型会不会选对工具」——`evals/tool_call_samples.json` 标注样例(问句 → 期望工具名/期望不调工具),跑真实模型统计命中率;含验收 1/2/3 对应问句与"邮费"漏召回复核。
- **验收(需求原文)**:浏览器演示三条问句(物流/退货政策/邮费),徽章可见、漏召回记录在案留升级。

## 10. 交付

- 演示命令:`docker compose up -d` → `python -m app.db.seed` → `uvicorn app.main:app --port 8000 --reload` → 浏览器问三条验收问句
- 全量 pytest 结果 + 评估集命中率;`dev-notes/ch02.md` 过程留痕路径

## 11. 留给实现者的裁量(我的 call,评审时可复核)

- MySQL 容器凭据/库名/端口取值(§5 给了默认)
- 随机数据的具体形态(字段名、演示单号集合)
- faq 测试数据条数与文案
- 重试间隔取值(默认立即重试 1 次)
- SQLite 替换 engine 的 fixture 写法

## 12. 已知留白(记录不阻塞)

- 验收 3「邮费」漏召回是 LIKE 查表的预期局限,记入 dev-notes,留给下一步升级(向量检索/RAG 章节兜)
- messages 与内存历史双份存储会漂移(拍板 1 的已知代价),后续接"DB 为准"章节统一
