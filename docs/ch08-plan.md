# Ch08 Implementation Plan · 即插即用工具系统

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把写死的内置工具清单升级为即插即用工具系统——注册中心(内置+MCP 统一登记)、JSON Schema 校验拦截回灌、写权限把门、统一执行引擎(超时/分诊重试/净化/审计)、两个自建 MCP Server 接入、create_ticket LangGraph interrupt 确认流。

**Architecture:** ToolRegistry(ToolEntry: tool/name/source/permission/args_schema)是唯一工具清单;execute_tool 六段管线(校验→权限→超时执行→分诊重试→净化→审计 fail-open)是唯一执行入口;MCP 经 MultiServerMCPClient 动态发现转 ToolEntry;建单走 intent 确定性分支 → LLM 核对追问 → interrupt → Command(resume) 放行。

**Tech Stack:** MCP 官方 Python SDK(FastMCP, Streamable HTTP)、langchain-mcp-adapters(MultiServerMCPClient)、jsonschema、LangGraph interrupt/Command、SQLAlchemy、FastAPI。

**Spec:** `docs/ch08-spec.md`(13 节:注册中心/校验/权限/引擎/审计/MCP/确认流/验收/裁定)。计划存 `docs/ch08-plan.md`(项目惯例)。

## Global Constraints

- 技术选型定死:MCP Server = 官方 SDK FastMCP + `transport="streamable-http"`;Client = MultiServerMCPClient。走不通停下来问,不换方案
- 模型 ReAct 清单**始终不绑 create_ticket**(C9 语义延续);写放行凭据 `allow_write: bool = False` 只在图代码里,模型上下文不含
- 重试:瞬时故障最多 2 次(共 3 次尝试,间隔 0.5s);not_found/业务空结果不重试;写操作 0 次
- 错误三分类回灌格式:`{"error":"invalid_params"|"tool_failure",...}` / `{"found":false}` 原样透传
- 审计 fail-open:落审计失败只记 warning,不影响工具结果;tool_audit_logs 不挂外键
- `json.dumps(ensure_ascii=False)`;MCP 工具权限本侧定 read,description 不可信
- query_logistics 从内置清单移除;重名注册一律拒绝(MCP 与内置重名 → MCP 侧丢弃告警)
- refresh = aclose 旧 Client 重建 + 重读 .env + 全量替换 mcp:* 条目
- MCP Server 不建表、随机 mock;`.env`: `MCP_LOGISTICS_URL` / `MCP_AFTERSALES_URL`
- 涉及 MCP SDK / langchain-mcp-adapters / LangGraph interrupt / FastAPI / SQLAlchemy 用法,动手前 Context7 查最新文档
- 前端预览卡片 Vibe Coding 豁免 TDD;纯 Prompt(核对追问提示词)用标注样例验证代替 TDD
- 单测隔离:conftest sqlite://;图级用例桩 LLM + autouse 建表 fixture

## Review Focus

spec 隐含但任务测试未直接覆盖、最易咬人的五个输入,每条钉到所属任务:

1. **写操作重复执行**:create_ticket 超时后若被重试可能落两张工单——写操作 retry=0 必须由引擎保证而非调用方自觉 → 钉 **T3**(桩写工具必超时,断言 retry_count==0、tickets 仅 1 条)
2. **MCP 断连拖死启动**:Server 进程没起时 lifespan 连接失败 → 必须优雅跳过不影响内置工具 → 钉 **T6**(MILVUS_URI 式假地址,断言启动成功、清单只有内置)
3. **重名工具覆盖**:MCP 侧出现与内置同名工具时静默覆盖会换掉实现 → register 拒绝重名 → 钉 **T1**(同 name 二次注册断言返回 False 且清单不变)
4. **审计泄参数**:arguments 原样落库可能含手机号——本章不做脱敏但 result_summary 必须截断 → 钉 **T3**(超长结果断言 result_summary 长度 ≤ 500)
5. **resume 轮重复落历史**:Command(resume) 进入后 logging_node 再落一次原始消息 → 双写历史 → 钉 **T7**(resume 轮断言消息表不新增原始消息行)

## File Structure

```
app/tools/registry.py        # Rewrite: ToolEntry/ToolRegistry 注册中心(重名拒绝/清单/转换)
app/tools/executor.py        # New:   execute_tool 六段管线 + _format_result 净化 + 审计 fail-open
app/tools/validate.py        # New:   jsonschema 参数校验(拦截回灌格式)
app/tools/ecommerce.py       # Mod:   query_logistics 移除登记用;query_order/product 补 found:false 约定
app/tools/ticket.py          # Mod:   create_ticket 改 factory 形态 factory(cid) -> BaseTool
app/db/models.py             # Mod:   +ToolAuditLog(照 DDL);State +ticket_preview/resume_ticket
migrations/ch08_tool_audit.sql  # New: 审计表 DDL 存档
mcp_servers/__init__.py      # New
mcp_servers/logistics_server.py    # New: FastMCP 物流 Server(get_logistics_trace)
mcp_servers/aftersales_server.py   # New: FastMCP 售后 Server(check_warranty/get_refund_progress)
app/api/mcp_client.py        # New:   Client 生命周期(lifespan 建/refresh 重建重读 .env)
app/api/tools_api.py         # New:   GET /api/tools + POST /api/tools/refresh
app/agent/agent_loop.py      # Mod:   run_tool 调用替换 execute_tool;工具从入参 registry 清单取
app/agent/nodes.py           # Mod:   agent_node 绑定 registry 清单;+ticket 核对/确认节点
app/agent/workflow.py        # Mod:   route 加 "ticket" 分支 → ticket 子流程两节点
app/prompts/ticket_confirm.py # New:  信息核对/追问提示词(标注样例验证)
app/api/chat.py              # Mod:   +resume_ticket 入参;Command(resume) 分支;message 可空
static/index.html            # Mod:   工单预览卡片(Vibe)
tests/test_ch08_registry.py  # New
tests/test_ch08_validate.py  # New
tests/test_ch08_executor.py  # New
tests/test_ch08_mcp.py       # New
tests/test_ch08_ticket_flow.py # New
tests/test_ch08_e2e.py       # New
docs/ch08-plan.md            # 本计划
dev-notes/ch08.md            # 追记
```

---

### Task 0: ToolAuditLog 模型 + DDL + State 字段

**Files:**
- Create: `migrations/ch08_tool_audit.sql`
- Modify: `app/db/models.py`
- Modify: `app/agent/state.py`(State +`ticket_preview: dict | None`、`resume_ticket: str | None`)
- Create: `tests/test_ch08_registry.py`(先放模型/State 断言,后续任务追加)

**Interfaces:**
- Produces: `ToolAuditLog` 模型(列照 spec §8 DDL: id/conversation_id 无FK/tool_call_id/tool_name/source/arguments(JSON)/result_summary/status(Enum success,failed,timeout,invalid_params,permission_denied)/error_message/retry_count/duration_ms/created_at);State 两个字段

- [ ] **Step 1: 失败测试**——`test_tool_audit_log_model`:列集合与 DDL 对齐、status 枚举五值、conversation_id 无 ForeignKey 约束;`test_state_ticket_fields`:annotations 含 ticket_preview/resume_ticket
- [ ] **Step 2: 跑 RED**(ImportError/列缺失)
- [ ] **Step 3: 实现**——DDL 文件照 spec §8 存档;models.py 加 ToolAuditLog(`_BIGINT` 主键、JSON 列通用 MySQL/sqlite);State 加两字段
- [ ] **Step 4: 跑 GREEN**(2 passed)
- [ ] **Step 5: Commit** `feat(ch08): T0 audit model + state fields`

### Task 1: ToolRegistry 注册中心

**Files:**
- Rewrite: `app/tools/registry.py`(保留 `_is_read_only`/`_timeout_for` 迁入 executor 用;TOOLS 常量删除,改 `builtin_entries()`)
- Modify: `app/tools/ecommerce.py`(query_order/query_product 返回值补 `found` 字段约定;query_logistics 函数保留但不再产生 entry)
- Modify: `app/tools/ticket.py`(create_ticket 改 `make_create_ticket_entry()` factory 形态)
- Modify: `app/tools/faq.py`(如引 registry 需同步)
- Test: `tests/test_ch08_registry.py`

**Interfaces:**
- Produces:
  ```python
  @dataclass
  class ToolEntry:
      tool: BaseTool; name: str; source: str; permission: str
      args_schema: dict; timeout: float = 10.0
      is_factory: bool = False   # True=执行时需 conversation_id 构造(仅 create_ticket)

  class ToolRegistry:
      def register(self, entry: ToolEntry) -> bool        # 重名 → False + 日志
      def get(self, name: str) -> ToolEntry | None
      def list_entries(self) -> list[ToolEntry]
      def replace_source(self, source_prefix: str, entries: list[ToolEntry]) -> None  # refresh 全量替换
      def as_langchain_tools(self) -> list[BaseTool]      # factory 不进 bind 清单

  def builtin_entries() -> list[ToolEntry]   # 四只读+create_ticket(factory, write)
  ```

- [ ] **Step 1: 失败测试**——重名注册返回 False 且清单不变;replace_source 全量替换 mcp: 前缀;as_langchain_tools 不含 factory 工具;builtin_entries 五条(query_order/product/faq 读,create_ticket 写+factory,无 query_logistics);args_schema 均为 dict 且 properties 非空
- [ ] **Step 2: 跑 RED**
- [ ] **Step 3: 实现** registry.py 重写 + 三工具文件适配(found 约定仅返回结构加键,不动查询逻辑)
- [ ] **Step 4: 跑 GREEN**
- [ ] **Step 5: Commit** `feat(ch08): T1 tool registry + builtin entries`

### Task 2: jsonschema 参数校验

**Files:**
- Create: `app/tools/validate.py`
- Test: `tests/test_ch08_validate.py`

**Interfaces:**
- Consumes: ToolEntry.args_schema(T1)
- Produces: `validate_args(entry: ToolEntry, args: dict) -> str | None`——None=通过;否则返回回灌字符串 `'{"error":"invalid_params","message":"参数 order_id ..."}'`(jsonschema.ValidationError 首 ERROR 提炼,中文字段名)

- [ ] **Step 1: 失败测试**——缺必填/类型错/取值越界(minimum)三种拦下且回灌 JSON 可解析;合法参数返回 None;args_schema 为空 dict 时跳过校验返回 None
- [ ] **Step 2: 跑 RED**
- [ ] **Step 3: 实现**(jsonschema.validate 包 try,json.dumps(ensure_ascii=False) 拼回灌)
- [ ] **Step 4: 跑 GREEN**
- [ ] **Step 5: Commit** `feat(ch08): T2 jsonschema arg validation`

### Task 3: 执行引擎 execute_tool

**Files:**
- Create: `app/tools/executor.py`
- Test: `tests/test_ch08_executor.py`

**Interfaces:**
- Consumes: ToolRegistry/ToolEntry(T1)、validate_args(T2)
- Produces:
  ```python
  @dataclass
  class ToolResult:
      text: str            # 回灌模型的工具结果字符串
      status: str          # success/failed/timeout/invalid_params/permission_denied
      retry_count: int
      duration_ms: int

  async def execute_tool(entry, args: dict, *, tool_call_id: str = "",
                   conversation_id: int | None = None,
                   allow_write: bool = False) -> ToolResult
  ```
  管线:validate → permission(write 且非 allow_write → permission_denied) → resolve( factory 用 conversation_id 构造) → wait_for(ainvoke, entry.timeout) → 分诊重试(TimeoutError/httpx.ConnectError 类:最多 2 次间隔 0.5s;写操作 0 次) → not_found 判定(返回含 `"found": false` 或 None/空 dict/空 list → 透传不重试) → _format_result → 审计(fail-open, to_thread)

- [ ] **Step 1: 失败测试**(全部桩工具,async def 桩)
  - 桩只读超时 → status=timeout, retry_count=2, 共 3 次尝试(桩计数器)
  - 桩写工具 create_ticket 形态必超时 → retry_count==0
  - 无 allow_write 调写 entry → status=permission_denied, 0ms 级不执行(执行计数器 0),审计落库
  - 参数不合法 → invalid_params,不执行
  - 返回 `{"found": false}` → 透传文本,status=success,retry 0
  - 返回正常 dict → _format_result 输出 ensure_ascii=False JSON(result_summary 截断 ≤500 断言)
  - 审计 fail-open:monkeypatch 落库抛异常 → 工具结果不受影响
  - 审计行字段齐:conversation_id/tool_call_id/tool_name/source/arguments/status/retry_count/duration_ms
- [ ] **Step 2: 跑 RED**
- [ ] **Step 3: 实现**(管线顺序照 Interfaces;重试循环仅 transient 集合;审计 append_audit() 内 try/except)
- [ ] **Step 4: 跑 GREEN**
- [ ] **Step 5: Commit** `feat(ch08): T3 unified executor + audit`

### Task 4: agent_loop 接执行引擎 + registry 清单绑定

**Files:**
- Modify: `app/agent/agent_loop.py`(run_tool 调用 → execute_tool;`_timeout_for` 等迁除)
- Modify: `app/agent/nodes.py`(agent_node: `registry.as_langchain_tools()` 替换 TOOLS 常量;**加 LLM 注入点** `get_llm_fn=get_llm` 参数便于桩测;`conv_id` 传入 execute_tool)
- Test: `tests/test_ch08_executor.py` 追加

**Interfaces:**
- Consumes: execute_tool(T3)、ToolRegistry 单例 `get_registry()`(T1,app.state 挂载,测试可重置)
- Produces: run_agent_loop 新签名 `*, llm_fn=None`(None=get_llm);工具执行经引擎回灌(模型看到 invalid_params/permission_denied 文本)

- [ ] **Step 1: 失败测试**——桩 LLM 发 tool_calls(name=不存在工具)→ 回灌 tool_failure 文本非异常;桩 LLM 发 create_ticket 调用 → 回灌 permission_denied 文本(写把门在引擎);agent_node 产出 response_messages 的 ToolMessage 内容与 ToolResult.text 一致
- [ ] **Step 2: 跑 RED**
- [ ] **Step 3: 实现**(agent_loop: `entries = registry.list_entries()` 绑定;循环内 `execute_tool(entry, tc["args"], tool_call_id=tc["id"], conversation_id=conv_id)` 替换 run_tool;nodes.py agent_node 同步)
- [ ] **Step 4: 跑受影响测试**(test_ch02_agent/test_ch05/test_ch06/test_ch07 全绿——回归重点)
- [ ] **Step 5: Commit** `feat(ch08): T4 agent loop via executor + registry bind`

### Task 5: MCP Server ×2 + Client 接入 + refresh

**Files:**
- Create: `mcp_servers/__init__.py`、`mcp_servers/logistics_server.py`、`mcp_servers/aftersales_server.py`
- Create: `app/api/mcp_client.py`、`app/api/tools_api.py`
- Modify: `app/main.py`(lifespan 建 Client+登记 mcp entries 挂 app.state;include tools_api)
- Modify: `.env.example`(+MCP_LOGISTICS_URL/MCP_AFTERSALES_URL)、`requirements.txt`(+mcp、langchain-mcp-adapters、jsonschema)
- Test: `tests/test_ch08_mcp.py`

**Interfaces:**
- Consumes: ToolRegistry.replace_source(T1)
- Produces:
  ```python
  class McpManager:                    # app.state.mcp
      async def discover_and_register(self, registry) -> list[str]  # 返回成功 server 名
      async def refresh(self, registry) -> list[str]                # aclose 重建重读 .env + 全量替换

  # tools_api: GET /api/tools → [{name,source,permission,description}]
  #            POST /api/tools/refresh → {"servers":[...],"tools":[...names]}
  ```
  Server 骨架(两文件同构):`FastMCP("logistics")` + `@mcp.tool` 函数(随机 mock:轨迹 3-5 段/在保状态+天数/退货进度节点,固定单号 1001 稳定值)+ `if __name__ == "__main__": mcp.run(transport="streamable-http")`

- [ ] **Step 1: 失败测试**——McpManager 指向不可达地址 discover 返回空列表不抛(优雅跳过);replace_source 后清单含 mcp: 前缀条目;GET /api/tools 200 返回 list;POST /api/tools/refresh 200(桩 McpManager);**Server 真进程集成用例**(pytest.mark.skipif 无 SERVER 进程/独立跑):subprocess 起 logistics_server.py → Client get_tools 含 get_logistics_trace → 调用返回含轨迹字段
- [ ] **Step 2: 跑 RED**
- [ ] **Step 3: 实现**(动手前 Context7 查 FastMCP streamable-http 与 MultiServerMCPClient 当前签名;Client 生命周期见 spec §13.5)
- [ ] **Step 4: 跑 GREEN**(集成用例按标记跳过/单独跑)
- [ ] **Step 5: Commit** `feat(ch08): T5 mcp servers + client + refresh api`

### Task 6: 建单确认流(intent 分支 + 核对追问 + interrupt)

**Files:**
- Create: `app/prompts/ticket_confirm.py`(核对/追问提示词——纯 Prompt,标注样例验证代替 TDD)
- Modify: `app/agent/nodes.py`(+`ticket_check_node`:LLM 判必填齐/缺,缺→追问文本返 fallback 路径;齐→构造 preview → `interrupt({...})`;+`ticket_execute_node`:Command 恢复后 resume 动作 confirm→execute_tool(allow_write=True)落库带工单号 / cancel→审计 permission_denied+回复已取消)
- Modify: `app/agent/workflow.py`(route_next 加 "ticket" → ticket_check → ticket_execute;agent 后条件边)
- Modify: `app/agent/state.py`(如需 `ticket_resume_action`)
- Modify: `app/api/chat.py`(ChatRequest.message 可空 + `resume_ticket: str | None`;resume_ticket 非空 → `astream(Command(resume={"action": req.resume_ticket}), thread_id)` 同 thread_id;SSE 透传 ticket_preview 帧——interrupt 值经 custom writer 或 __interrupt__ 事件取,动手前 Context7 查 astream 中断事件取法)
- Create: `evals/ch08_ticket_check_samples.json`(≥5 条:齐/缺描述/缺类型/模糊诉求/闲聊)
- Test: `tests/test_ch08_ticket_flow.py`

**Interfaces:**
- Consumes: execute_tool(allow_write,T3)、settings/intent(T4)
- Produces: State 流转——ticket_check_node 输出 `{ticket_preview: {...}, __interrupt__ 由 LangGraph 管理}`;preview 帧格式 `{"type":"ticket_preview","ticket_type":...,"description":...}`(SSE);resume 轮 guard:workflow start_next 见 resume_ticket → 直入恢复路径不跑 coref/intent(T7 联动)

- [ ] **Step 1: 标注样集**——evals JSON 写好(纯数据,人工审一遍结构)
- [ ] **Step 2: 失败测试**(桩 LLM)
  - intent="建工单" + 描述缺 → ticket_check 返追问文本,State 无 preview,图正常结束(不 interrupt)
  - 信息齐 → 图执行停在 interrupt:astream 产出含 ticket_preview 帧,run 未到 ticket_execute(执行计数器 0)
  - resume=confirm(Command 同 thread_id)→ tickets 表 +1,回复含工单号,审计 success
  - resume=cancel → tickets 表不变,审计 permission_denied,回复「已取消」
  - **resume 轮消息表不重复落原始用户消息**(Review Focus 5)
  - 普通 ReAct 轮模型桩发 create_ticket → permission_denied(T4 已钉,此处防回归)
- [ ] **Step 3: 实现**(节点+拓扑+chat 分支;interrupt 语义照 spec §10)
- [ ] **Step 4: 跑 GREEN**
- [ ] **Step 5: Commit** `feat(ch08): T6 ticket confirm flow with interrupt`

### Task 7: 前端工单预览卡片(Vibe Coding,豁免 TDD)

**Files:**
- Modify: `static/index.html`(SSE 处理 `ticket_preview` 帧 → 渲染卡片:工单类型/问题描述/两按钮;「确认提交」「取消」→ 带 `resume_ticket` POST /chat(message 空);工单号回复气泡照常渲染)

- [ ] **Step 1: 实现**(照 Ch06 订单卡片/handoff 按钮既有样式与 resume 发送模式)
- [ ] **Step 2: Commit** `feat(ch08): T7 ticket preview card (vibe)`

### Task 8: 验收集成测试 + 收尾

**Files:**
- Create: `tests/test_ch08_e2e.py`(验收 1:demo 工具 query_promo 仅在测试里 register → 对话桩测 Agent 绑定清单含它;验收 4/5 图机制部分 T6 已钉,此处串完整链:问建单→追问→补齐→preview→confirm/cancel 断言)
- Modify: `dev-notes/ch08.md`(逐阶段追记)

- [ ] **Step 1: 验收 1 测试**(新文件 tools/demo_promo.py 模拟"用户新工具":构造 entry → registry.register → as_langchain_tools 含 query_promo → 桩 LLM 轮调到它)——验收 1 的"不改核心代码"= 该测试不改 T1-T4 任何文件
- [ ] **Step 2: 验收 6 桩测**(T3 已有超时/写重试用例,此处补审计字段完整性串测)
- [ ] **Step 3: 跑全量** `pytest -q` 全绿
- [ ] **Step 4: Commit** `feat(ch08): T8 acceptance e2e`
- [ ] **Step 5: 人工演示清单写进 dev-notes**(验收 2/3 真进程、4/5 前端、6 写超时观测)

## Self-Review

**1. Spec coverage:** §4 注册中心→T1;§5 校验→T2;§6 权限→T3/T6(allow_write);§7 引擎→T3;§8 审计→T0/T3;§9 MCP→T5;§10 确认流→T6/T7;§11 验收1→T8、2/3→T5 集成、4/5→T6/T7、6→T3/T8;§12/§13 裁定分布于对应任务。无缺口。

**2. Step scan:** 每 step 单一动作;测试给名与断言,实现给签名与文件,无 TBD。

**3. Type consistency:** execute_tool(entry, args, *, tool_call_id, conversation_id, allow_write) → ToolResult(text/status/retry_count/duration_ms) 全任务一致;ToolEntry 六字段与 T5/T6 用法一致;replace_source/refresh 语义(T1 定义、T5 使用)一致。

**4. Review Focus:** 五条全钉(写重试 T3、MCP 断连 T5、重名 T1、summary 截断 T3、resume 双写 T6)。

**5. Proportion:** 计划约 spec 的 1.5 倍,代码块仅签名与测试断言,无实现转录。
