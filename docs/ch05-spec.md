# Ch05 Spec · Workflow 确定性编排 + 主力 Agent 节点

> 需求原文:`docs/ch05-requirements.md`。本 spec 记录拍板(用户 2026-11-02 五轮全选推荐)
> 与实现设计。偏离本 spec 即偏离用户批准,须停下问。

## 1. 意图与背景

把客服系统从"单一 /chat 管线"升级为**确定性骨架 + 智能内核**:LangGraph 图做七节点
Workflow(分流规则写死),主力 Agent 作为骨架核心节点以 ReAct 子循环承载全部自主决策。
本章教学目标是祛魅:先手写裸循环(T0),再用 LangGraph 重构,看清"Agent 就是个带工具的循环"。

## 2. 目标 / 非目标 / 反目标

**目标**
- 七节点图:指代消解 → 意图识别 → 按意图分流 → 知识检索 → 置信度闸 → 主力 Agent → 日志记录
- 七类意图归四出口(见 5.3 路由表),分流规则写死在代码里
- 主力 Agent ReAct:一步收敛 / 多步 / 缺信息追问;停止条件 + token 控制
- State 贯穿 + checkpointer 持久化(SQLite,自带)
- 转人工 / 建工单:前端自选、后端不自动执行、两者互不绑定
- 验收 5 条(需求原文)

**非目标(本章不做,需求点名)**
- 意图识别 / 指代消解正式版(下一步的事)
- 上下文管理策略升级、MCP 接入、飞轮入库
- 意图识别与指代消解的正式版 → 留给后续章节

**反目标(做成即失败)**
- Agent 自己决定"转人工/建工单"后端直接动作(需求:交用户自选)
- 闲聊/投诉出口花主力 Agent 的模型调用(闲聊出口必须纯代码)
- 业务数据类预检索(需求:不预检索,直进 Agent 自调工具)

## 3. 约束

- 技术栈定死:LangGraph(StateGraph + State + checkpointer);前端原生 HTML/CSS/JS 只加双按钮
- 工具复用 Ch02 五件套(`TOOLS` + `build_request_tools` + `run_tool` 防护),本章不新写业务工具
- 检索复用 Ch03/Ch04(`hybrid_search` + `query_faq` + `rerank`)
- 单测永不触真实外部服务(conftest 覆盖);非可单测任务用标注样例/评估集验证
- 表由 SQLAlchemy create_all 生成;DDL 权威源是用户给的(本章 trace 表为自建,见 9.1)

## 4. 拍板(2026-11-02,五轮全选推荐)

| # | 议题 | 拍板 |
|---|---|---|
| ① | ReAct 形态 | **节点内部子循环**:主力 Agent 节点内部 while 循环调 LLM/工具;骨架直线七节点,checkpointer 存轮级快照。Agent 是图上一个节点,不拆散成图循环 |
| ② | 闸机制 | **事前闸为主,Ch04 自评退役**:证据弱在进 Agent 前拦下(兜底话术 + 问题入池);Ch04 的 useful 事后自评退役,refuse 帧砍掉;citations 角标与证据块注入保留 |
| ③ | 节点留痕 | **新建 conversation_traces 表**:节点级轨迹落库(轮次 + 节点 + 关键产出 + 耗时),验收 1 机器可查 |
| ④ | 意图兜底 | **直进 Agent 兜底**:意图 JSON 畸形 / 判不出七类 → route=fallback → 主力 Agent(其工具箱自带 query_faq,fail-open 不堵用户) |
| ⑤ | 选项来源 | **标记解析**:Agent 文本带【转人工】【建工单】标记,答完扫描 → handoff 帧 → 前端渲染独立按钮;流式不受影响 |

Controller 裁定(写进本 spec,实现者照做,非用户拍板项):
- C1:闲聊/投诉出口的话术由 route 节点纯代码生成(不花模型调用),经 SSE 吐出
- C2:gate 证据强弱最简版 = 检索得分阈值(复用 `kb_min_score`);证据覆盖度留给可观测章
- C3:agent 节点内工具帧与 token 流走图 custom stream(`get_stream_writer`),前端帧协议与现状兼容
- C4:T0 裸循环产出 `app/agent/naive_loop.py`(教学物,不进主链路,带最小 FakeChatModel 测试钉住循环语义)
- C5:`/tickets` 新端点(POST)调 `make_create_ticket_tool` 写 tickets 表;前端确认框带默认描述;**端点挂在 chat router(/tickets 前缀)**
- C6:logging 节点统一把本轮消息序列 append 进 State.messages(reducer add),checkpointer 持久化;断连半截回复不存(Ch01 行为不变);agent 子循环内部消息只在子循环局部变量里,不写 State,断连语义才成立
- C7(builder check Q1):trace 落库单一路径——各节点只把轨迹行**缓冲进 State.trace**(Annotated[add] reducer),由 logging 节点统一 flush 落库;节点不直写 DB(避免节点内注入 DB 依赖与双写矛盾)
- C8(builder check Q2):`conversation_id: int | None` 进 State 输入字段,由 chat.py 前置调 `ensure_conversation` 注入(图内节点不自调);匿名会话为 None,trace 行 conversation_id 写 NULL
- C9(builder check Q3):agent 节点只绑**只读工具 `TOOLS`**(query_order/query_product/query_logistics/query_faq),**不绑 create_ticket**——create_ticket 只存在于 /tickets 端点,Agent 无法自行建单(反目标的行为防护)
- C10(builder check Q4):State 显式声明 `messages: Annotated[list[BaseMessage], add]`;logging 节点消费 `response_messages` 落库 + append 进 `messages`
- C11(builder check Q6):intent 节点用 `get_llm()`(与主模型同端点,最简不引入第二模型);JSON 解析容错:剥离 markdown ```json 代码块包裹、取首个 {...} 片段后再 parse;畸形 → None → fallback
- C12(builder check Q8):`judge_usefulness` 函数删除、refuse 帧退役;`app/schemas/self_check.py` 模块保留不动(仅 /chat 不再引用);test_chat_qc.py 中 refuse 相关用例删除,其余 Ch04 用例全部保留(回归口径:只砍 refuse 分支)
- C13(builder check Q9):弱证据路径(gate 拦截)不发 citations 帧——证据没过闸,展示角标自相矛盾
- C14(builder check Q10):handoff 标记文本保留在用户可见回答里(气泡原文照常显示【转人工】字样),前端按钮区另渲染独立按钮(不替换原文)
- C15(弱证据 handoff,拍板②延伸):gate 弱证据兜底话术同样附 handoff 帧(前端行为一致),话术含"建议转人工"
- C16(builder check Q7):`langgraph-checkpoint-sqlite` 可装性已验证(2026-11-02,pip 可下载 3.1.3 wheel),API 兼容性开工首任务装包后烟测确认

## 5. 整体架构

### 5.1 七节点图(直线 + 条件边)

```
START → coref → intent → route ─┬─(chitchat/complaint)→ logging → END(话术+选项)
                               ├─(knowledge)→ retrieval → gate ─┬─(证据够)→ agent → logging → END
                               │                             └─(证据弱)→ logging → END(兜底话术+入池)
                               └─(business/fallback)→ agent → logging → END
```

- 闲聊 / 投诉出口不进 agent,话术在 route 节点产出;**出口统一过 logging**——
  checkpointer 跨轮持久化 trace/messages,直连 END 会让这些出口的 trace 永不 flush、
  历史断档(实现裁定,T2 Ruling,替代原直连 END 的简化图示)
- gate 弱证据出口同样过 logging(同上)
- 固定话术出口与弱证据出口同样产 response_messages,保证历史连续
- 条件边函数读 `state["route"]` 返回下一节点名(纯代码,写死)
- 投诉出口话术带【转人工】【建工单】标记 → emit handoff 帧(同 ⑤ 标记解析,不过模型)

### 5.2 State schema(app/agent/state.py)

```python
class AgentState(TypedDict, total=False):
    conversation_id: int | None  # 会话行 id(chat.py 前置 ensure_conversation 注入,C8)
    raw_message: str            # 本轮用户原文(输入)
    resolved_query: str         # 指代消解后(本章=原文透传)
    intent: str | None          # 七类之一;None=解析失败
    intent_confidence: float | None
    route: str | None           # chitchat/complaint/knowledge/business/fallback
    fixed_response: str | None  # 闲聊/投诉固定话术(route 产出)
    evidence: list[dict]        # 知识类检索命中(复用 hybrid_search 行结构)
    evidence_score: float | None # 闸用:max(score)
    gate_passed: bool
    response_messages: list[BaseMessage]  # 本轮该记入历史的消息序列(logging 消费)
    agent_text: str | None      # Agent 最终回答(agent 产出)
    agent_steps: list[dict]     # 每步 {tool,args,summary},trace 用
    handoff_options: list[str] # ["human","ticket"] 子集,handoff 帧用
    messages: Annotated[list[BaseMessage], add]  # 历史(C10),checkpointer 持久化
    trace: Annotated[list[dict], add]  # 节点轨迹缓冲,logging 统一 flush 落库(C7)
```

`messages` 历史:invoke 输入 `{raw_message, conversation_id}`,thread_id = session_id;
agent 节点读 state["messages"] 拼上下文,logging 节点每轮 append response_messages;
子循环中间消息不写 State(C6),断连半截回复才不存。

### 5.3 分流路由表(写死在代码,route 节点 + 条件边)

| 意图(七类) | route | 出口行为 |
|---|---|---|
| 物流 / 订单 / 售后 | business | 不预检索 → agent 自调工具 |
| 商品咨询 / 退款退货 | knowledge | 强制检索(retrieval)→ 闸(gate)→ agent;退款退货先检索政策,Agent 仍可调订单工具 |
| 投诉 | complaint | 安抚话术 + handoff 帧,不进 Agent,后端不动作 |
| 闲聊 | chitchat | 固定话术(纯代码),不进 Agent |
| 解析失败/未知 | fallback | 直进 agent(工具箱自带 query_faq) |

## 6. 各节点详细设计

### 6.1 coref(指代消解,最简)
原样透传:`resolved_query = raw_message`。留接口,正式版后做。trace 记 payload={"mode":"passthrough"}。

### 6.2 intent(意图识别,最简)
- Prompt 判七类:物流/订单/商品咨询/退款退货/售后/投诉/闲聊,输出 JSON `{"intent": "...", "confidence": 0.0-1.0}`
- Prompt 在 `app/prompts/intent.py`(PromptTemplate 管理,同 Ch04 惯例)
- 解析:JSON 畸形 / intent 不在七类 → intent=None(→ route=fallback,拍板 ④)
- 行为正确性用标注样例验证:`evals/ch05_intent_samples.json`(七类各 ≥4 条) + `evals/run_ch05_intent_eval.py`(需真实端点,缺则 SKIP,Ch03 先例);单测只测解析/兜底逻辑(FakeChatModel 桩)
- trace 记 payload={"intent","confidence"}

### 6.3 route(分流,纯代码)
按 5.3 路由表定 route:
- chitchat → fixed_response=CHITCHAT_TEXT(固定闲聊话术常量,文案草稿:"喵~我在喵帮忙,关于商品、订单、售后都可以问我哦!";不花模型调用)
- complaint → fixed_response=COMPLAINT_TEXT(安抚话术,含【转人工】【建工单】标记;文案草稿:"非常抱歉给您带来不愉快的体验。您可以选择【转人工】让人工客服跟进,或【建工单】留下问题,我们会尽快处理。");扫描标记 → handoff_options=["human","ticket"]
- knowledge/business/fallback → 不产出话术
条件边:chitchat/complaint → END;knowledge → retrieval;business/fallback → agent。
trace 记 payload={"route"}。

### 6.4 retrieval(知识检索,仅 knowledge 出口走到)
- `hybrid_search(resolved_query, rerank_fn=rerank)`(复用 Ch04 检索器,含改写)
- 检索失败(RetrievalUnavailable)→ 空证据 + 异常降级说明(闸会拦,兜底话术)
- **rerank 降级(任一行 `score_is_rrf=True`)→ RRF 分与 `kb_min_score` 不同尺度,按检索不可用处理(证据清空)**——与 Ch04 query_faq 判据对齐(终审 I3 裁定)
- **不在本节点发 citations 帧**——帧发出无法收回,改由 gate 判定通过后发(实现裁定,替代原"retrieval 节点产出 citations 帧")
- trace 记 payload={"hits": 命中数, "max_score", "degraded"}

### 6.5 gate(置信度闸,仅 knowledge 出口)
- 证据够(非空 且 max_score ≥ `kb_min_score`,拍板 C2)→ gate_passed=True → agent
- 证据弱 → gate_passed=False → END:兜底话术(_FALLBACK_TEXT 语义;C15:同样附 handoff 帧,前端行为一致) + `add_low_confidence_question` 入池;**不发 citations 帧(C13)**——证据没过闸,展示角标自相矛盾
- trace 记 payload={"passed","max_score","threshold"}

### 6.6 agent(主力 Agent,ReAct 子循环)
内部 while 循环(拍板 ①),见 §7 详规。**工具箱 = 只读 `TOOLS`,不绑 create_ticket(C9)**——create_ticket 只存在于 /tickets 端点,Agent 无法自行建单(反目标的行为防护)。产出 agent_text / agent_steps / handoff_options(标记扫描)/ response_messages(本轮完整消息序列);子循环中间消息不写 State(C6)。

### 6.7 logging(日志记录)
- 落库:messages 表(本轮 user + 完整交换序列 + 最终回答)、trace 表(各节点已缓冲的行 + summary 行,payload 含 turn/intent/route/final/handoff)
- append State.messages(reducer add,C6)
- turn = 该会话已有 assistant 消息数 + 1
- trace 落库在节点内 fail-silent(DB 故障不阻塞对话,同 ensure_conversation 降级)

## 7. 主力 Agent ReAct 子循环(详规)

```
messages = [system, *history, HumanMessage(resolved_query)]
若 evidence(knowledge 出口):追加 SystemMessage(_REPLY_RULES + 证据块)
tools = TOOLS  # 只读四件套(C9:不绑 create_ticket,Agent 无法自行建单)
steps = 0; 累计输出 token 估算 = 0
while True:
    if steps >= MAX_STEPS(.env max_agent_steps,默认5):收敛(带已生成文本)
    resp = llm.bind_tools(tools).astream(messages) 聚合
    text += content(跳过空 content——Ch01 坑:思考模型推理 chunk)
    聚合 tool_calls(_normalize_tool_calls,AIMessageChunk 相加重组)
    若无 tool_calls 或 累计输出超 max_agent_output_tokens:收敛,break
    执行工具(run_tool 防护:超时/重试/错误折叠)
    emit tool 帧;append AIMessage(tool_calls)+ToolMessage 到 messages;记录 steps
收敛:
    最终文本=text(空→兜底文案)
    扫描【转人工】【建工单】标记 → handoff_options,标记文本保留在回答里
    emit content 帧(流式已在循环内吐)
```

- 停止条件:无 tool_calls(收敛)/ 达 MAX_STEPS / 累计输出 token 超限
- token 控制:每步 `trim_to_budget(messages, max_context_tokens)`(复用) + 累计输出估算 `len(text)//4` 超限强制收敛
- 缺信息追问:模型自然生成追问文本(无 tool_calls 即收敛),不做特殊机制
- 工具帧:emit {"type":"tool","name","args"}(复用现状协议)
- evidence 注入路径保留 citations(_REPLY_RULES + 证据块,Ch04 前端已验收)

## 8. 转人工 / 建工单(后端不自动执行)

- 后端只产出 handoff 帧 `{"type":"handoff","options":["human","ticket"]}`;后端不调任何动作
- 前端(static/index.html,原生 JS):
  - handoff 帧 → 气泡下渲染两个独立按钮(转人工 / 建工单)
  - 点转人工 → 前端展示「已转接人工客服」+ 客服小猫问候气泡(模拟,不接真人系统)
  - 点建工单 → 确认框(描述默认最近一轮用户消息,可编辑)→ POST /tickets → 显示 ticket_no
  - 都不点 → 继续发消息走正常对话,无任何后端动作
- /tickets 端点(POST {session_id, description, ticket_type}):ensure_conversation 拿 id → make_create_ticket_tool(id) 执行 → {"ticket_no", "status"};DB 故障 → 500 给前端显示

## 9. 数据资产

### 9.1 conversation_traces(新建,SQLAlchemy ORM 进 app/db/models.py)

```sql
CREATE TABLE conversation_traces (
  id INT PRIMARY KEY AUTO_INCREMENT,
  conversation_id INT NULL,           -- conversations.id,匿名会话为 NULL
  node VARCHAR(64) NOT NULL,          -- coref/intent/route/retrieval/gate/agent/logging/summary
  payload TEXT NULL,                  -- 关键产出 JSON
  duration_ms INT NULL,
  created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);
```

节点行由 logging 节点统一 flush(各节点只把轨迹行缓冲进 State.trace,C7);logging 节点自己的行与 summary 行一并落库(终审 I4 裁定:logging 是最后节点,自己追加的行不在 flush 序列就永不落库)。无 turn 列——轮次由 summary 行承载,节点行按 created_at 还原。

### 9.2 checkpointer
- 运行时:`AsyncSqliteSaver.from_conn_string("data/checkpoints.db")`,FastAPI lifespan 管理(async with),存 app.state.checkpointer
- 测试:InMemorySaver 注入(conftest / 测试直传)
- 新依赖 `langgraph-checkpoint-sqlite` 进 requirements.txt;langgraph 1.2.0 已在环境
- data/checkpoints.db 不入库(.gitignore)

## 10. SSE 帧协议(变化对照)

| 帧 | 现状 | Ch05 |
|---|---|---|
| content | 两枪管线 | 保留(闲聊话术 / 兜底话术 / Agent 流式) |
| tool | Ch02 工具帧 | 保留(agent 子循环内 emit) |
| citations | Ch04 证据帧 | 保留(gate 节点判定通过后发,非 retrieval——终审 I4 前裁定) |
| refuse | Ch04 事后自评帧 | **砍掉**(自评退役,拍板 ②) |
| handoff | 无 | **新增**(转人工/建工单选项) |
| error / [DONE] | 保留 | 保留 |

所有帧走图 custom stream(get_stream_writer),chat.py 只做透传 + done/error 收尾。

## 11. 前端改动(static/index.html,原生 JS)

- SSE 消费:加 handoff 帧分发;refuse 分支删除(帧已不存在)
- 气泡下 handoff 按钮区:两个独立按钮,不绑定;点完即锁定该轮(同 Ch04 feedback 一次性)
- 建工单确认框:description 默认最近用户消息,可编辑;POST /tickets 后显示 ticket_no
- 转人工模拟:固定文案 + 小猫问候气泡
- 引用角标/反馈保留不动

## 12. 与既有代码的复用 / 退役

**复用**:`TOOLS`/`build_request_tools`/`run_tool`(工具防护)、`hybrid_search`/`query_faq`/`rerank`、`build_evidence_block`(citations)、`_normalize_tool_calls`(tool_calls 聚合)、`_REPLY_RULES`+证据注入、`add_low_confidence_question`、`trim_to_budget`、前端 citations/反馈/SSE 框架

**退役**:/chat 两枪管线主体(被图管线替换);`judge_usefulness` 函数删除、refuse 帧退役(拍板 ② / C12);`app/schemas/self_check.py` 模块保留不动(仅 /chat 不再引用);test_chat_qc.py 只砍 refuse 相关用例,其余 Ch04 用例全部保留——回归口径:只砍 refuse 分支,200 个 Ch04 用例其余不动

**保留不动**:/extract 与 extract_after_sales(Ch03 契约)、/kb 运维台、SessionStore(内存历史由 checkpointer 接管后可留作兼容,但 /chat 历史改读 State——SessionStore 在 /chat 不再使用,KB 控制台不受影响)

## 13. 验收映射

| 需求验收 | 验证方式 |
|---|---|
| 1. 政策类问题,日志可见强制检索节点 | trace 表查询:node='retrieval' 行 + payload.hits>0(可机器验收) |
| 2. "订单 1001 的物流" Agent 自调工具 | agent_steps 含 query_logistics;trace agent 行 |
| 3. 投诉双按钮 + 各自行为 | handoff 帧 options 含两者;点转人工前端模拟;点建工单 tickets 表新增行;都不点无动作(前端过页 + 接口测试) |
| 4. 闲聊固定话术 | route=chitchat 话术常量匹配,无 agent 调用(trace 无 agent 行) |
| 5. 先查订单再查物流,ReAct 多步 | agent_steps ≥ 2 步且序列为 query_order→query_logistics;trace summary |
| 回归 | 全量 pytest(Ch04 的 200 个用例只砍 refuse 相关) |
| 意图识别 | evals/ch05_intent_samples.json 评估集跑一遍(真实端点,缺 SKIP) |

## 14. 模块结构

```
app/agent/
  __init__.py
  naive_loop.py     # T0 教学物:裸循环,不进主链路(拍板 C4)
  state.py          # AgentState
  workflow.py       # 图定义:build_workflow(checkpointer) → compiled graph
  nodes.py          # 七节点实现(coref/intent/route/retrieval/gate/agent/logging)
  agent_loop.py     # 主力 Agent ReAct 子循环(§7)
app/api/chat.py     # /chat 改造为图管线 + 新增 /tickets
app/prompts/intent.py  # 意图识别 Prompt
app/db/models.py    # + ConversationTrace
evals/ch05_intent_samples.json  # 意图标注样例
evals/run_ch05_intent_eval.py   # 意图评估脚本
static/index.html   # 双按钮 + 确认交互
```
