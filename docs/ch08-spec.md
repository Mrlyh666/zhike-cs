# Ch08 Spec · 即插即用工具系统(注册中心 + 执行引擎 + MCP 接入 + 建单确认流)

## 1. 意图与背景

当前工具层是"写死的内置清单":`app/tools/registry.py` 的 `TOOLS` 模块级列表固定四个工具(create_ticket 走 `build_request_tools` 单独绑定),超时/只读判定是散落的私有函数。本章把它升级成正经的即插即用工具系统:

- **注册中心**:内置 + MCP 来的工具一律带齐(工具名、用途描述、JSON Schema 参数定义)三样登记进同一份工具表;新工具注册即被 Agent 用上,不改核心代码、不重启服务
- **执行引擎**:所有工具调用走同一处——统一参数校验、权限把门、超时/重试、错误三分类、结果净化、审计留痕
- **MCP 接入**:自建物流/售后两个业务 MCP Server(独立进程,mock 数据),客服系统作 MCP Client 经 MultiServerMCPClient 动态发现,与内置清单合成一份;`query_logistics` 下线由物流 Server 接管
- **建单确认流**:客户明确要求才建单;信息缺必填项先追问;凑齐后 LangGraph interrupt 推工单预览卡片,前端「确认提交」resume 放行落库,「取消」按权限拒绝落审计;Ch05 投诉流程前端按钮建单保持不动(点按钮即用户确认)

## 2. 目标 / 非目标 / 反目标

**目标**:
1. 统一注册中心:内置启动时登记,MCP 连上动态发现、现问现拿;新工具注册即用(验收 1/3)
2. 参数校验:执行前按 JSON Schema 统一校验,类型/必填/取值越界拦下,错误说明包成工具结果回灌模型(不抛异常了事)
3. 权限控制:只读/写两类;写仅 create_ticket,真正执行等前端确认(interrupt);MCP 工具用途声明不可信,权限只认本侧规则,不让模型临场判断
4. 执行引擎:统一超时/重试/错误处理/结果格式化;重试只给暂时性故障,业务空结果不重试,写操作默认不自动重试;错误按「参数不合法/查询落空/真故障」三分类如实回模型;结果只挑有用字段、枚举码翻人话、JSON 中文不转义
5. 审计留痕:tool_audit_logs 表,每次调用落一条(含被拒/被拦的);审计不挂外键,写审计失败不拦工具执行
6. MCP 接入:物流/售后两个自建 Server(Streamable HTTP),Client 端动态发现合成清单;query_logistics 从清单下线,不留重名
7. 建单确认流:追问补齐 → interrupt 推预览卡片 → 确认 resume 放行落 tickets 表带工单号;取消不执行、审计记「权限拒绝」

**非目标(本章不做)**:
- Skill 机制(生态概念,不落代码)
- 仓储等更多外部系统(两个业务 MCP 足够)

**反目标**:
- 让模型临场判断工具能不能调(权限只认本侧规则)
- 写操作自动重试(超时未必没执行,重复执行比失败更糟)
- 校验拦截直接抛异常(要包成工具结果回灌,让模型能追问/重组织)
- 审计写失败反过来拦工具执行(审计 fail-open)
- 保留 query_logistics 与物流 MCP 工具重名共存
- 绕过前端确认直接建单(引擎把门,模型无路可绕)

## 3. 约束

- **技术选型定死**:MCP Server 用 MCP 官方 Python SDK(Streamable HTTP 传输);MCP Client 用 LangChain 官方 langchain-mcp-adapters 的 MultiServerMCPClient。实现中发现矛盾或走不通,停下来问用户,不自行换方案
- Ch06 订单选择器实际是「前端新请求 + resume 入参」协议,不是 interrupt;本章建单确认流按用户拍板**真用 LangGraph interrupt**(`langgraph.types.interrupt` + checkpointer 暂停/恢复),前端交互样式照订单卡片风格
- Ch05 投诉流程前端按钮建单那条路保持不动(点按钮本身就是用户确认,不走本章确认流)
- MCP Server 内部照 Ch02 工具做法随机生成 mock 数据,不接真实系统、不建表
- Server 配置走 .env(`MCP_LOGISTICS_URL` / `MCP_AFTERSALES_URL`,模板进 .env.example);未配置/连不上的 Server 优雅跳过,不影响内置工具
- 涉及 MCP SDK / langchain-mcp-adapters / LangGraph interrupt / FastAPI / SQLAlchemy 用法,动手前先用 Context7 查最新文档
- 前端(工单预览卡片)按 Vibe Coding 直接做,不套 brainstorm/TDD/code review
- 纯 Prompt/数据类产出用标注样例或评估集验证代替 TDD

## 4. 工具注册中心

**形态:** `app/tools/registry.py` 重写为注册中心,核心是 `ToolEntry` + `ToolRegistry`:

```python
@dataclass
class ToolEntry:
    tool: BaseTool          # LangChain 工具对象(内置) 或 StructuredTool(MCP 动态转换)
    name: str               # 全局唯一;MCP 工具名冲突 → 丢弃并记审计/日志,不覆盖
    source: str             # "builtin" 或 f"mcp:{server}"(如 "mcp:logistics")
    permission: str         # "read" / "write";只认本侧登记,不看对方声明
    args_schema: dict       # JSON Schema(MCP 工具从其 inputSchema 取)

class ToolRegistry:
    def register(entry) -> None                     # 重复名拒绝(日志+返回 False)
    def get(name) -> ToolEntry | None
    def list_entries() -> list[ToolEntry]           # 合成清单,Agent 绑定用
    def as_langchain_tools() -> list[BaseTool]      # 给 bind_tools 的最终形态
```

- **内置注册:** 服务启动时(lifespan)把 query_order / query_product / query_faq / create_ticket 逐个 `register`;每个工具模块声明自己的 entry(名/描述/schema/权限),registry 只管登记,不知道工具细节——这就是「新工具不改核心代码」的机制(验收 1:新增一个模块 + 一行 register 调用即用)
- **MCP 动态发现:** lifespan 里按 .env 配置逐个连 MultiServerMCPClient,list_tools 拿回 (name/description/inputSchema),转 StructuredTool 后 register(source="mcp:{server}");连不上的 Server 优雅跳过(日志记原因,不影响启动)。MCP 工具默认登记为 read;若 MCP 侧未来出现写工具,须在本侧权限表显式登记 write 才放行——**声明不可信,只认本侧登记**
- **query_logistics 下线:** 内置清单不再登记它;物流查询由 `mcp:logistics` 的工具接管。注册中心对重名一律拒绝(MCP 工具与内置重名 → MCP 侧丢弃并告警),保证清单里无重名
- **不重启加 MCP 工具(验收 3):** 提供 `GET /api/tools` 查看当前清单 + `POST /api/tools/refresh` 触发 MCP 重发现(重新 list_tools 并 register 新工具);Agent 每轮 `as_langchain_tools()` 现拿现绑,不缓存清单
- **Agent 绑定:** agent_node 里 `bind_tools(registry.as_langchain_tools())`——清单变化下一轮生效,无需重启

## 5. 参数校验

- 校验器:`jsonschema` 库,对 entry.args_schema 校验调用参数(jsonschema 是纯校验库,新增依赖进 requirements.txt)
- **拦截不抛异常:** 校验失败 → 构造一条工具结果字符串回灌模型:
  `{"error":"invalid_params","message":"参数 order_id 必填但缺失;类型应为 string"}`——模型看到后可追问用户或重新组织调用
- 校验通过的调用才进权限判定和真正执行
- 内置工具现有 pydantic args_schema 直接 `.model_json_schema()` 转成 JSON Schema 登记;MCP 工具用 Server 声明的 inputSchema

## 6. 权限控制

- 分类:entry.permission ∈ {"read","write"};**本系统写操作仅 create_ticket 一个**,登记时写死
- **把门在执行引擎,不在模型:** 模型每次 tool_call 进引擎后按 entry.permission 判定——write 且未携带「前端确认凭据」→ 直接拒绝,返回
  `{"error":"permission_denied","message":"建工单需要用户在页面上确认后才能执行"}` 包成工具结果回灌;模型无任何途径绕过(引擎是唯一执行入口)
- **确认凭据:** create_ticket 的放行不是模型给的,是确认流(interrupt)走完后由图状态携带(§10);普通 ReAct 循环里模型调 create_ticket 永远拿到 permission_denied
- MCP 工具的 description 是对方写的,仅作给模型看的用途说明;权限、超时、审计属性全部以本侧 ToolEntry 登记为准
- Ch05 投诉流程前端按钮建单:该路径直接调 `build_request_tools` 的既有建单链路,不经本章确认流(点按钮=用户确认),保持不动

## 7. 执行引擎

**形态:** `app/tools/executor.py` 的 `execute_tool(entry, args, tool_call_id, conversation_id) -> ToolResult`——所有工具调用的唯一入口(agent_loop / 投诉建单路径 / MCP 工具全走它)。

**管线(顺序):**

```
① 参数校验(§5)         ─ 拦下 → 状态 invalid_params,结果回灌
② 权限判定(§6)         ─ 拒绝 → 状态 permission_denied,结果回灌
③ 执行(带超时)          ─ asyncio.wait_for(entry.tool.ainvoke(args), timeout)
④ 失败分诊              ─ 见下
⑤ 结果净化 + 格式化
⑥ 审计落库(fail-open)
```

**超时:** 每工具可配(ToolEntry.timeout,默认 10s;MCP 默认 15s)。超时 → 状态 timeout。

**重试(只给暂时性故障):**

| 故障 | 重试 | 说明 |
|---|---|---|
| 超时 / 连接错误(网络抖动) | 最多 2 次,间隔 0.5s | 暂时性 |
| 业务空结果(查无此单等) | **不重试** | 重试也不会有 |
| 写操作(仅 create_ticket) | **默认 0 次** | 超时未必没执行,重复执行更糟 |
| 参数不合法 / 权限拒绝 | 不进执行,无重试 | |

**错误三分类(如实回模型):**

| 分类 | 判定 | 回灌形态 |
|---|---|---|
| invalid_params | §5 拦下 | `{"error":"invalid_params","message":...}` |
| not_found | 工具返回空/未命中(工具内部约定返回 `{"found":false}` 类结构) | 原样透传 found:false,提示可换关键词 |
| tool_failure | 真故障(超时耗尽/连接失败/未知异常) | `{"error":"tool_failure","message":"查询暂时不可用,请稍后重试"}`——坏消息如实,不编造成功 |

**结果净化(`_format_result`):**
- 只挑回答用得上的字段(各工具声明 keep_fields;MCP 工具全量透传但截断超长)
- 内部枚举码翻人话(如 status: "2" → "已签收",映射表放工具模块内)
- `json.dumps(ensure_ascii=False)`——中文不转义(沿用 Ch02 约定)

**审计挂接:** 管线出口统一落一条(§8);审计失败不抛(fail-open)。

## 8. 审计留痕

**DDL(用户 DDL 惯例,新增 `migrations/ch08_tool_audit.sql`;表由 SQLAlchemy create_all 生成,DDL 文件存档对齐用):**

```sql
CREATE TABLE IF NOT EXISTS tool_audit_logs (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  conversation_id BIGINT NULL COMMENT '所属会话;匿名/不可得为 NULL',
  tool_call_id VARCHAR(64) NULL COMMENT '模型 tool_call id',
  tool_name VARCHAR(128) NOT NULL,
  source VARCHAR(64) NOT NULL COMMENT 'builtin 或 mcp:{server}',
  arguments JSON NULL COMMENT '调用参数',
  result_summary TEXT NULL COMMENT '结果摘要(截断)',
  status VARCHAR(32) NOT NULL COMMENT 'success/failed/timeout/invalid_params/permission_denied',
  error_message TEXT NULL COMMENT '错误说明',
  retry_count INT NOT NULL DEFAULT 0,
  duration_ms INT NOT NULL DEFAULT 0,
  created_at DATETIME DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='Ch08 工具调用审计';
```

- **不挂外键**(conversation_id 无 FK)——审计是旁路记录,工具/会话表的生命周期不牵连它
- **fail-open:** 落审计异常 → 日志记一条 warning,工具执行结果不受影响
- 被权限拒、被校验拦的调用同样落(status 区分);result_summary 截断防超长
- models.py 照 DDL 逐列对齐加 `ToolAuditLog` 模型

## 9. MCP 接入

**两个自建业务 Server(独立进程,`mcp_servers/` 目录):**

| Server | 文件 | 工具 | mock 数据 |
|---|---|---|---|
| 物流 | `mcp_servers/logistics_server.py` | `get_logistics_trace(order_id)` | 随机 3-5 段轨迹节点(揽收/转运/派送),固定单号 1001 返回「已发货」状态 |
| 售后 | `mcp_servers/aftersales_server.py` | `check_warranty(product, order_id)` / `get_refund_progress(order_id)` | 随机在保状态与天数 / 随机退货进度节点 |

- MCP 官方 Python SDK 的 FastMCP 起 Streamable HTTP(`mcp.run(transport="streamable-http")`,各监听独立端口如 8901/8902);Server 内部照 Ch02 工具做法随机生成 mock,**不接真实系统、不建表**
- **启动方式:** 独立 python 进程(`python -m mcp_servers.logistics_server`),README 写清楚;客服系统不负责拉起 Server
- **Client 端:** `langchain-mcp-adapters` 的 `MultiServerMCPClient`,.env 配 `MCP_LOGISTICS_URL` / `MCP_AFTERSALES_URL`;lifespan 里 `client.get_tools()` 拿回工具转 ToolEntry 登记(source="mcp:logistics"/"mcp:aftersales",权限 read,inputSchema 照抄)
- **验收 3 机制:** Server 侧加新工具只重启该 Server → `POST /api/tools/refresh` 重新 get_tools + register(已存在同名跳过),客服系统代码不动、服务不重启
- **query_logistics 下线:** 从内置登记清单移除;数据库/faq 表不动(Ch02 契约)。物流问题由模型经 `mcp:logistics` 的 get_logistics_trace 查询

## 10. 建工单确认流(LangGraph interrupt)

**触发条件(必须都满足):** ① 用户明确要求建工单(意图/语义判断,复用现有 intent 分流);② 必填信息齐——**问题描述必填**,缺了 Agent 先追问用户补齐,不许编造(沿用 Ch07 防编造边界精神)

**流程:**

```
用户明确建单 → Agent 核对必填(缺 → 追问,循环) → 齐
  → 新节点 ticket_confirm_node:构造工单预览(工单类型、问题描述)
  → langgraph.types.interrupt({"type":"ticket_preview","ticket_type":...,"description":...})
  [图暂停,checkpointer 落盘;/chat 流里推 ticket_preview 帧]
前端渲染预览卡片:
  ├─ 「确认提交」 → /chat 带 resume_ticket="confirm" 重新进入
  │    图从 interrupt 点恢复 → execute_tool(create_ticket) 真正执行
  │    → 落 tickets 表 → 回复工单号(审计 status=success)
  └─ 「取消」 → /chat 带 resume_ticket="cancel"
       恢复后引擎直接拒绝 → 审计 status=permission_denied → 回复「已取消」
```

- **引擎把门:** create_ticket 只有在「interrupt 恢复 + resume_ticket=confirm」路径上才获得放行凭据;普通 ReAct 循环里的 create_ticket 调用一律 permission_denied(模型无路可绕)
- **checkpointer:** 生产 lifespan 已是 AsyncSqliteSaver(Ch05),interrupt 持久化天然可用;测试用 InMemorySaver
- **interruptCommand 恢复:** LangGraph ainvoke 传 `Command(resume=...)` 从中断点继续——具体 API 动手前 Context7 查最新签名
- **前端(Vibe Coding):** 预览卡片照订单卡片风格——工单类型 + 问题描述 + 两按钮;确认/取消各发一次带 `resume_ticket` 的 /chat 请求;SSE 收到 `ticket_preview` 帧时渲染
- **Ch05 投诉按钮建单不动:** handoff 按钮路径维持现状

## 11. 验收映射

| # | 验收标准 | 验证方式 |
|---|---|---|
| 1 | 新工具只做注册即被 Agent 用上 | 集成测试:新增 demo 工具(如 query_promo 查优惠)仅 register,不碰核心文件;对话中问优惠 → Agent 调到它 |
| 2 | 两个 MCP Server 单独起进程,物流经 MCP 查到并回答 | 起 logistics_server.py 进程,.env 指向;对话问物流轨迹 → Agent 调 get_logistics_trace;审计里 source=mcp:logistics |
| 3 | Server 侧加工具只重启 Server,客服侧不动 | 手工演示+refresh 接口测试:Server 加 check_warranty 类新工具 → 重启 Server → POST /api/tools/refresh → 清单含新工具 |
| 4 | 「帮我建个工单」信息不齐先追问;齐后预览卡片,确认落 tickets 表带工单号 | 集成测试:interrupt 断言预览帧;resume=confirm 后 tickets 表新增 + 回复含工单号;前端人工演示 |
| 5 | 预览后取消:工单没建,审计 status=permission_denied | 集成测试:resume=cancel → tickets 表无新增 + tool_audit_logs 该条 status=permission_denied |
| 6 | 工具超时看重试与兜底;写操作超时不自动重试 | 单测:桩工具 sleep 超时 → 审计 retry_count=2/status=timeout;写工具超时 → retry_count=0 |

## 12. 实现裁定

- **校验库用 jsonschema**:纯校验、贴需求字面(JSON Schema);内置工具 pydantic schema 用 model_json_schema() 转
- **MCP 工具转 StructuredTool**:langchain-mcp-adapters 返回的已是 BaseTool,直接包 ToolEntry(权限本侧定 read)
- **执行引擎是唯一入口**:agent_loop 里 run_tool 调用替换为 execute_tool;投诉建单路径同样走(带放行凭据)
- **审计落库放线程池**:审计写 MySQL 不阻塞工具结果返回(async to_thread + fail-open)
- **确认流状态字段**:State 加 `ticket_preview: dict | None`、`resume_ticket: str | None`;ticket_confirm_node 在 agent 节点后按意图进入,与退款三节点同级并行分支
- **/chat 入参**:请求体加 `resume_ticket: str | None`(confirm/cancel),与既有 resume_* 并列
- **MCP 连接放 lifespan**:Client 实例挂 app.state;/api/tools/refresh 复用同一 Client 重新 get_tools
- **中文 token 折算、json 不转义等既有约定沿用**

## 13. builder check 裁定(2026-11-05,8 问全裁定)

1. **进确认流的路径 = 确定性分支**:intent 分流加「建工单」类 → route="ticket" 确定性进入 ticket 确认子流程(与 Ch06 退款三节点同构);模型 ReAct 清单**始终不绑 create_ticket**,普通循环调它没有入口——「模型无路可绕」由构造保证,不靠拦截。「Agent 核对/追问」由子流程内的 LLM 核对节点完成(信息缺 → 生成追问文本,循环;齐 → interrupt)
2. **确认凭据 = execute_tool 的 `allow_write: bool = False` 参数**:普通路径 False;ticket_confirm_node 在 interrupt 恢复且 resume_ticket=="confirm" 时传 True——凭据在图代码里,模型上下文不含它。create_ticket 的会话耦合:registry 登记时以 factory 形式登记(`factory(conversation_id) -> BaseTool`),execute_tool 执行时注入 conversation_id
3. **resume 协议 = Command(resume=...) + 同 thread_id**:`/chat` 分支——resume_ticket 非空时 `astream(Command(resume={"action": "confirm"|"cancel"}), thread_id)`,message 改可空;start_next 加 guard(resume_ticket 存在 → 不进 coref/intent);SSE 推恢复后的建单结果;resume 轮 logging 只落建单结果消息,不重复落原消息
4. **"不改核心代码"的边界**:验收 1 指新增工具不改 registry/agent_loop/chat 等框架文件;agent_loop 改从 registry 取工具本就是本章工作。**refresh 语义 = 全量替换**(drop 全部 mcp:* 条目再 register)——避免 Server 侧改定义后 stale
5. **MCP Client 生命周期**:refresh 时 aclose 旧 Client 重建并重读 .env(Server 重启后旧会话已死,重建才保验收 3 成立)
6. **重试 2 次 = 共 3 次尝试**(对齐验收 6 retry_count=2);瞬时故障判定 = TimeoutError + httpx/aiohttp 连接类异常,未知异常保守按瞬时重试;not_found/业务空结果不重试
7. **not_found 约定**:内置工具统一补 `{"found": false}` 结构(本章允许改 Ch02 工具文件);MCP 空结果启发式:None/空 dict/空 list → not_found
8. **测试策略**:沿用仓库约定——图级用例桩 LLM(test_ch05 模式,需要在 agent_node 留 LLM 注入点);验收 4 拆「图机制桩测」+「前端人工演示」;验收 2/3 的 MCP 真进程用例标注为需要起 Server 的集成测试,桩环境跳过
