# Ch06 Spec · 分流器正式版(指代消解 + Query 改写/扩写 + 意图识别 + 退款子流程)

## 1. 意图与背景

Ch05 落地了七节点 Workflow,分流器由三个"最简"节点构成:coref(指代消解,
原样透传桩)、intent(七类意图 prompt + JSON 解析)、route(纯代码路由表)。
退款退货走普通 knowledge 检索路径,售后走纯 agent 路径,都没有确定性子流程。
本章把分流器做成正式版,它是 Workflow 里最关键的节点——分流错了,下游
agent/检索再强也答非所问。

本章基于 Ch05 图管线(app/agent/workflow.py 七节点)扩展,不重写:coref/intent
节点实装升级、新增退款三节点(order_inject→policy_search→agent_refund)、State 扩展字段、/chat 增加 resume 入参。

## 2. 目标 / 非目标 / 反目标

**目标**:
1. 指代消解:LLM 结合对话历史把「它能退吗」补全成不依赖上下文的完整问题;
   问题本身完整则原样透传
2. Query 改写:口语模糊问法归一成标准问法,与指代消解一并处理(一次 LLM 调用)
3. Query 扩写:退款退货/售后出口,把问题泛化成多条侧重不同的检索查询
   (强制 JSON,字段仅 queries 数组),多查询检索后去重合并;只对退款退货/售后
   做,简单 FAQ 不扩;扩写放检索侧现查现用,知识库只存一份
4. 意图识别 prompt 四件套:七类枚举成选择题 + 强制 JSON(intent/confidence)
   + few-shot 边界样例 + 「其他」兜底类
5. 退款退货/售后走确定性子流程:先拿订单数据 → Query 扩写强制检索政策条款 →
   只把「这一单能不能退」交给主力 Agent 判断
6. 槽位处理:缺订单号不猜,弹订单选择器用户点选回填;退款原因不追问,
   表单固定类目下拉自选;需求澄清留在主力 Agent,意图识别只判「要干什么」
7. 前端配套:订单选择器(聊天流里可点选的订单卡片)、退款表单(原因固定类目下拉)

**非目标(本章不做)**:
- 微调小模型 / BERT 做意图分类
- 跨会话记忆(会话内历史沿用 checkpointer,跨会话不做)

**反目标(做了就是失败)**:
- 把需求澄清塞进意图识别(意图节点只判「要干什么」,「具体是哪单/什么情况」
  留主力 Agent 或槽位处理)
- 让模型猜订单号(缺订单号必须走选择器回填,不许模型编)
- 让模型决定退款原因(固定类目,用户自选)
- 在入库侧拆存多份扩写知识(扩写只发生在检索侧,现查现用)
- 对简单 FAQ 做扩写(扩大延迟与成本,无收益)
- 推翻 Ch05 图管线重写(本章是扩展:coref/intent 实装、子图插入、
  State/路由扩展,logging/trace/frame 协议全部复用)

## 3. 约束

- 技术栈:无新增组件,延用现有聊天上游(FastAPI + LangGraph + LangChain);
  意图识别默认配够格大模型把准确率做上去,成本吃紧时走降级路:小模型给
  判断和置信度,置信度低才升级大模型重判一次
- 规格沿用:Ch05 spec 的 C7(trace 缓冲统一 flush)、C9(agent 只绑只读 TOOLS)、
  C13(citations 帧由 gate 发)、C14(handoff 标记保留原文)、C15(弱证据只转人工)
  全部不变;Ch05 的 /chat SSE 帧协议(content/tool/citations/handoff/error/DONE)
  新增 order_select 帧
- 单测隔离:conftest 覆盖 DB_URL=sqlite:// 与外部服务(SILICONFLOW_API_KEY=""、
  MILVUS_URI=http://127.0.0.1:1);需要"已配置"场景的用例各自 fixture 覆盖;
  所有 LLM 调用走 get_llm() 或双层模型入口,测试桩替换
- 库用法:FastAPI / LangGraph / LangChain API 动手前用 Context7 查最新文档
- 前端豁免:前端(订单卡片/退款表单)按用户 Vibe Coding 要求直接做,不套
  brainstorm/TDD/code review 流程;后端/prompt/数据走全流程
- 纯 Prompt/数据类产出(评估集、prompt)不写实现代码,用标注样例/评估集跑
  一遍验证代替 TDD

## 4. 关键裁定(2026-11-03,用户确认 + 实现裁定)

**用户确认(brainstorm 对话)**:
- **R1**:暂停-恢复机制——缺订单号时发 order_select 帧列出候选订单、本轮
  正常结束;用户点选后前端把选择作为新请求送回(带 resume 标记),图靠
  START 条件边直达 order_inject 续上退款流程,不重跑全管线。认可。
- **R2**:候选订单来源用演示版 query_recent_orders(list_recent_orders 普通
  函数),无别的想法。

**实现裁定(写进本 spec,实现者照做,非用户拍板项)**:
- **R3**:八类标签 = 七类 + 「其他」。路由表:「其他」与解析失败(None)
  都走 fallback → 主力 Agent(需求澄清留在 Agent)。「其他」在 trace/intent
  字段有标签,None 无,路由结果相同。
- **R4**:coref 与改写合一(coref 节点一次 LLM 调用,输入 = 最近 N 轮历史 +
  本轮原文;输出 JSON {resolved_query, rewritten_query}:resolved 补全指代、
  rewritten 口语归一;问题已完整则两字段同原文)。LLM 异常/JSON 非法 →
  降级原样透传(resolved=rewritten=raw,不阻塞)。
- **R5**:Query 扩写放检索侧(policy_search 节点做):
  一次 LLM 调用输出 {queries: [...]},上限 3 条(含原查询);多查询各跑
  hybrid_search,按 chunk_id 去重合并,max_score 取合并结果最高 rerank 分。
  LLM 异常/JSON 非法 → 单查询降级(rewritten_query 继续),不抛。
- **R6**:退款三节点(order_inject→policy_search→agent_refund):order_inject(拿订单数据)→
  policy_search(扩写检索政策条款)→ agent_refund(只把「这一单能不能退」
  +订单+政策交给主力 Agent)。售后(after_sales)复用同一子流程,区别只在
  policy_search 检索的是售后条款。
- **R7**:order_inject 订单号来源优先级:① 用户点选回填(resume_order)②
  resolved_query 正则提取(收紧规则见 §6.4——SO\d{8,} 或 6–12 位纯数字
  且排除年份/价格/数量语境,防撞「2025年」「59元」「2包」误判成订单号);
  提取不到 → needs_order_select=True、发 order_select 帧、本轮结束
  (assistant 引导话术 + response_messages)。**模型不猜订单号**。
- **R8**:resume 协议:/chat 请求体加 resume_intent(refund/after_sales)、
  resume_order(订单号)、resume_query(原问题原文,前端从历史取);
  START 条件边:resume_intent ∈ {refund, after_sales} → 直达 order_inject,
  否则 → coref。退款流程全程用 resume_query 作上下文,不重跑 coref/intent。
- **R9**:双层模型(仅意图识别):Settings 加 intent_model(可选,默认空)、
  intent_confidence_threshold(默认 0.7)。intent_model 空 → 单次调用(主模型)。
  配置后:主模型 ainvoke → 解析 → conf < 阈值 → intent_model 同 prompt
  二次 ainvoke 重判,以重判结果为准;重判再失败 → 重判输出解析失败则
  归 (None, None) → fallback。coref/扩写不走双层(coref 用主模型,扩写
  用主模型;成本控制只针对意图识别,用户明确)。
- **R10**:coref 输入历史:checkpointer 持久化的 state["messages"](最近
  6 条,纯文本化),加上本轮原文。
- **R11**:agent_refund 用 run_agent_loop(复用 Ch05 主力 Agent):tools=TOOLS
  (只读四件套,C9),evidence=政策条款,query 固定为「订单 {order_id}(商品
  {product})状态 {status},用户问:能不能退。请根据政策条款判断这一单能不能
  退,给出可否结论与操作指引」;policy_search 的合并结果走既有 gate 语义吗?
  不——退款子流程不走 gate 置信度闸(政策条款是「强制检索」,拿不到就是
  空证据,由 agent_refund 直接把空证据透传给 Agent,Agent 自己说拿不准会
  建议人工;避免退款场景被阈值误拦)。
- **R12**:候选订单 = list_recent_orders() 演示数据,固定返回 3 单
  (含 1001 演示单)。
- **R13**:退款表单提交 → 复用 /tickets 端点(ticket_type=refund,
  description=「订单 {order_id} 退款申请:{原因}」),不新增表、不新增端点。
- **R14**:退款原因固定类目:质量问题 / 尺寸不符 / 不喜欢 / 发错货 / 其他
  (前端下拉,单选)。
- **R15**:验收 1/2 双轨:标注评估集(真实端点跑,evals/ch06_*_samples.json +
  脚本,缺 key 优雅 SKIP)钉真实准确率 + 单测桩钉管线语义(标注输出喂桩,
  验证 route/resolved 注入/子流程进入正确)。
- **R16**:验收 3 单测:桩 LLM coref 输出 resolved=「冻干鸡肉粒 1001 能不能
  退」、intent=退款退货 → trace 全链路 coref/intent/route/order_inject/
  policy_search/agent_refund/logging,refund_order/refund_policy 非空。
- **R17**:验收 4 单测:TestClient 缺订单号退款 → order_select 帧(含 3 单)
  → resume 请求 → 子流程走完(refund_order 注入、policy 检索、agent 输出)。
- **R18**:order_select 帧带 intent 字段(前端点选后回传 resume_intent)。

## 5. 整体架构

### 5.1 新拓扑(对 Ch05 的扩展,不改既有节点语义)

```
                       ┌──────────────────────────────────────────┐
                       │ resume_intent ∈ {refund, after_sales}    │
START ─┬─ (否)───► coref ─► intent ─► route ─┬─ chitchat ──────────► logging ─► END
       └─ (是)───► order_inject ────────────┤  complaint ─────────► logging ─► END
                                            ├─ refund ─────────────► order_inject
                                            │  after_sales ────────► order_inject
                                            ├─ knowledge ─► retrieval ─► gate ─┬─ 过 ─► agent
                                            │                                 └─ 弱 ─► logging
                                            └─ business/其他/fallback ─► agent ─► logging

退款三节点扁平注册进主图(不嵌套编译子图——builder check 裁定:嵌套子图
的 trace/帧传播依赖 LangGraph 版本行为,主图扁平注册则 trace 缓冲天然
在主图 State、帧直接发,更稳),edge 用条件边:
order_inject ─► policy_search ─► agent_refund ─► logging

order_inject:
  resume_order 有 → query_order(resume_order) → refund_order
  无 + resolved_query 正则提取到 → query_order(提取号) → refund_order
  无 + 提取不到 → needs_order_select=True,发 order_select 帧,本轮结束
policy_search:
  expansion: LLM 扩写 queries(≤3) → 各查询 hybrid_search → chunk_id 去重合并
  → refund_policy;空则原样继续(不闸、不拦截)
agent_refund:
  run_agent_loop(tools=TOOLS, evidence=refund_policy, query=「这一单能不能退」)
  → agent_text/response_messages
```

### 5.2 路由表(route 节点,写死)

| intent | route |
|---|---|
| 物流 / 订单 | business(Ch05 不变) |
| 商品咨询 | knowledge(Ch05 不变) |
| 退款退货 | refund(新)→ order_inject |
| 售后 | after_sales(新)→ order_inject |
| 投诉 | complaint |
| 闲聊 | chitchat |
| 其他 / None | fallback → agent(需求澄清留在 Agent) |

### 5.3 帧协议扩展(Ch05 基础上新增)

| 帧 | 节点 | 结构 |
|---|---|---|
| order_select | order_inject | {type, route, orders:[{order_id,product,amount,status}]}——route=refund/after_sales,前端原样回传 resume_intent(R8) |
| (其余 content/tool/citations/handoff/error/DONE 全不变) | | |

### 5.4 State schema 扩展(app/agent/state.py)

新增字段(已有字段语义不变):
- rewritten_query: str | None——口语归一(coref 产出)
- expansion_queries: list[str] | None——扩写结果(policy_search 产出,trace 用)
- needs_order_select: bool | None——缺订单号等待选择(order_inject 产出)
- resume_intent / resume_order / resume_query——/chat 入参注入,START 条件边用
- refund_order: dict | None——订单数据(order_inject 产出)
- refund_policy: list[dict] | None——政策条款证据(policy_search 产出)

## 6. 各节点设计(本章实装/新增)

### 6.1 coref(实装升级:指代消解 + 改写合一)
- 输入:state["messages"] 最近 6 条(纯文本化:role + content)+ 本轮 raw_message
- LLM 调用(主模型 get_llm().ainvoke):CORE_PROMPT 要求输出
  {"resolved_query","rewritten_query"};resolved 补全指代成完整问题,
  rewritten 口语归一成标准问法;问题已完整则两字段同原文(不许改写)
- 容错:解析失败/LLM 异常 → resolved=rewritten=raw_message,trace 记降级
- trace:{mode: "llm"|"passthrough", resolved_len, rewritten}

### 6.2 intent(实装升级:八类 + 双层模型)
- INTENT_PROMPT 四件套:七类 + 其他枚举成选择题;强制 JSON
  {"intent","confidence"};few-shot 边界样例(退款 vs 售后、投诉 vs 闲聊、
  物流 vs 订单、商品咨询 vs 闲聊、拿不准 → 其他);输出纪律「拿不准就归
  其他,别硬塞进业务意图」
- 双层(R9,builder check 裁定:**解析失败不触发升级**——主模型输出连 JSON
  都解析不了,是输出格式崩溃而非置信度低,重判大概率也崩,省一次调用):
  intent_model 配置时,主模型 conf 解析成功 且 < intent_confidence_threshold
  → intent_model 同 prompt 二次 ainvoke,以重判为准;重判解析失败 → (None,None)
- 解析容错沿用 parse_intent_response(Ch05),八类校验(七类 + 其他);
  解析成功但不在八类 → 归「其他」(比 None 语义更准);None(解析失败)
  → fallback
- trace:{intent, confidence, escalated(是否二次重判)}

### 6.3 route(纯代码,路由表扩展,§5.2)

### 6.4 order_inject(新节点,退款路径入口)
- resume 路径归一(builder check 裁定:resume 不重跑 coref/intent,
  order_inject 负责把 resume 输入归一进图字段):
  - resolved_query = resume_query or raw_message
  - intent = refund→退款退货 / after_sales→售后(归一成标签,trace 与
    policy_search 都用它)
  - route = refund / after_sales
- 订单号来源:resume_order(点选回填)优先,否则 resolved_query 正则提取。
  提取规则(收紧,builder check 裁定):① `SO\d{8,}`;② 4–12 位纯数字,
  且出现位置不紧邻「元/块/包/件/年/月/折/券/次」(防撞
  「59元」「2025年」「2包」;长度下限 4 而非 6 是兼容演示单 1001)——
  正则先行,命中后再用排除语境复核,两者都过才采纳;提取到 →
  refund_order = query_order 解析结果(JSON)
- 提取不到 → needs_order_select=True;发 order_select 帧(候选 =
  list_recent_orders(),R12);assistant 引导话术(「请选择要退款的订单」)
  + response_messages(user + assistant);agent_text 设引导话术
  (logging summary 的 final 取 agent_text,不会落到 FALLBACK,
  builder check 裁定);本轮经 logging 落库后结束(普通对话出口语义,
  与 chitchat 同)
- trace:{mode: "resume"|"extracted"|"selector", order_id?}

### 6.5 policy_search(新节点,扩写检索)
- 政策类型选择(builder check 裁定:退款/售后区别由 intent 驱动——
  order_inject 已把 resume_intent 归一成 intent 标签):
  intent=退款退货 → 扩写 focus 退款政策条款(退款条件/时效/流程/例外);
  intent=售后 → 扩写 focus 售后条款(保修/维修/质量问题处理)。
  用 state["intent"] 判,不用 resume_intent 原值
- 扩写输入:state["rewritten_query"] or resolved_query(resume 路径
  order_inject 已归一 resolved_query;rewritten_query 在 resume 路径为
  None,policy_search 读 resolved_query 兜底)
- 扩写:QUERY_EXPAND_PROMPT 输出 {queries:[...]},≤3 条(含原查询);
  LLM 异常/解析失败 → 单查询降级
- 检索:各查询跑 hybrid_search(top_k=3, rerank_fn=rerank);
  RetrievalUnavailable → 该查询跳过(空证据,不抛);
  合并去重:按 chunk_id 优先(id 次之),保留首次出现顺序;
  max_score = 合并结果最高 rerank 分(I3 修复口径:score_is_rrf 行不参与)
- 空结果:原样继续(不闸、不拦截,agent_refund 直接拿空证据)
- trace:{queries, merged, max_score}

### 6.6 agent_refund(新节点,主力 Agent 收口)
- run_agent_loop(tools=TOOLS, history=state["messages"],
  evidence=refund_policy, query=R11 固定问法);max_steps/预算沿用 Settings
- handoff 标记扫描沿用 _scan_handoff(Agent 说拿不准会带【转人工】)
- trace:{steps}

### 6.7 logging(Ch05 不变):全部出口统一 flush + 落库

## 7. Prompt 设计(app/prompts/ch06.py)

### CORE_PROMPT(coref)
- 角色:电商客服指代消解 + 问法归一
- 任务:结合对话历史把本轮问题补全成不依赖上下文的完整问题;口语模糊问法
  归一成标准问法;问题已完整则原样,不强行改写
- few-shot:「它能退吗」+ 历史「买了冻干鸡肉粒 1001」→ resolved=
  「冻干鸡肉粒订单 1001 能不能退」;「多少钱」+ 历史「猫条多少钱」→
  resolved=「猫条多少钱」(完整原样)
- 输出:{"resolved_query","rewritten_query"}

### INTENT_PROMPT(升级,八类 + 其他)
- 七类定义沿用 Ch05,增加「其他:拿不准、或与购物无关、或意图不明确的话」
- few-shot 边界样例(新增):
  - 「猫粮坏了能换吗」→ 售后(质量问题换货,非退款流程)
  - 「怎么退货」→ 退款退货
  - 「我要投诉你们客服」→ 投诉(不满表达,非售后)
  - 「这款猫粮多少钱」→ 商品咨询(问价,非闲聊)
  - 「今天天气怎么样」→ 其他
  - 「嗯嗯好的」→ 其他(无信息量的回应)
- 输出:{"intent","confidence"};纪律:拿不准就归其他,别硬塞进业务意图

### QUERY_EXPAND_PROMPT(扩写)
- 角色:电商客服检索查询扩写器
- 任务:把用户问题泛化成多条侧重点不同的检索查询(政策条款角度:
  退款条件 / 时效 / 流程 / 例外情形)
- 约束:最多 3 条,含原查询;只输出 {"queries":[...]};扩写只做检索用,
  不改写用户问题
- few-shot:「1001 能退吗」→ queries=["订单 1001 退款政策","订单 1001 退款条件 时效","退款流程 申请步骤"]

## 8. 槽位暂停-恢复机制(R1/R7/R8/R18)

**发起**:order_inject 缺订单号 → needs_order_select=True → 发 order_select 帧
(含 intent)→ 本轮经 logging 正常结束(用户原文 + 引导话术落库)。

**恢复**:前端点选订单卡片 → POST /chat:
```json
{"session_id": "...", "message": "已选择订单 1001",
 "resume_intent": "refund", "resume_order": "1001",
 "resume_query": "冻干鸡肉粒 1001 能不能退"}
```
START 条件边:resume_intent ∈ {refund, after_sales} → 直达 order_inject;
退款流程用 resume_query 作上下文(不重跑 coref/intent)。

**checkpointer 语义**:resume 请求与原请求同 thread_id(session_id),
history 跨请求累积。selector 轮 logging 已把「原问题 + 引导话术」落库,
resume 轮 agent_refund 的 history 含前序对话;resume 消息本身(点选动作)
作为本轮 raw_message 走图,agent_refund 的固定问法自带订单数据,不依赖
点选动作原文进入模型上下文。

## 9. 前端配套(Vibe Coding 豁免流程,直接做)

- **订单卡片**:收到 order_select 帧 → 聊天流渲染订单卡片(订单号/商品/
  金额/状态),点击 → 发 resume 请求(带 resume_intent/resume_order/
  resume_query);点选后卡片锁定不可重复点
- **退款表单**:agent_refund 输出含退款结论与指引;用户可点「申请退款」
  按钮 → 弹出表单:订单号(选定的,只读)、退款原因(固定类目下拉,
  R14)、确认 → POST /tickets(ticket_type=refund, description 拼装)→
  回「退款申请已提交,工单号 #N」
- 与 Ch05 双按钮并存(handoff 帧不变)

## 10. 双层模型配置(app/core/config.py)

```python
intent_model: str = ""            # 空 = 单次调用(主模型);配置后低置信度触发重判
intent_confidence_threshold: float = 0.7
```
.env.example 同步注释。get_llm() 语义不变(主模型);intent_node 内按 R9
逻辑组装:主模型 → 低 conf → intent_model 重判。

## 11. 数据资产与工具

- list_recent_orders():app/tools/ecommerce.py 普通函数(非 @tool,不进
  TOOLS),固定返回 3 单(含 1001 演示单:冻干鸡肉粒 100g 已发货)
- 评估集:
  - evals/ch06_multi_turn_samples.json——验收 1:物流→退款→物流多轮
    标注(每轮 intent + resolved 期望)
  - evals/ch06_intent_edge_samples.json——验收 2:边界/怪问题 → 其他/
    七类标注
  - evals/run_ch06_intent_eval.py——真实端点跑,缺 key 优雅 SKIP,
    输出准确率报告
- 政策知识库:data/knowledge 现有政策类 chunk(退款政策/售后政策条款,
  Ch03 建库时已入)——policy_search 检索的就是这些;若无政策 chunk,
  用 Ch03 builder 幂等重跑补齐(验收演示前置)

## 12. 验收映射

| # | 验收 | 验证方式 |
|---|---|---|
| 1 | 物流→退款→物流多轮,每轮意图判对、指代补全对 | 标注评估集(真实端点,R15)+ 单测桩钉管线语义 |
| 2 | 意图 JSON 稳定可解析,怪问题落「其他」 | 标注评估集(R15)+ 单测(桩返其他 → fallback→agent;parse 容错用例) |
| 3 | 问「这个能退吗」→ 先补全指代、再走子流程拿订单和政策 | 单测 R16:trace 全链路 + refund_order/refund_policy 非空。**测试桩口径**(builder check 裁定:conftest MILVUS 不可用,hybrid_search 真跑必空——单测内桩掉 nodes.hybrid_search 返假政策 chunk,非空断言成立;真实检索质量由评估集钉) |
| 4 | 不带订单号问退款 → 浏览器弹出订单选择器,点选后走完 | 单测 R17:TestClient order_select 帧(含 3 单)+ resume 请求走完子流程(同样桩 hybrid_search);前端人工演示 |

## 13. 计划级预检(写计划前钉死的接口事实)

- LangGraph START 条件边:`builder.add_conditional_edges(START, fn, ...)`
  ——fn 读 state,resume_intent 判断;需 Context7 确认 START 条件边形态
- run_agent_loop 的 evidence 注入与 max_steps:沿用 Ch05 agent_loop.py
  签名,不改
- hybrid_search 多查询循环:同步调用(线程内串行,每查询 15s 级超时,
  3 查询 ≤ 45s 级;演示可接受;串行避免并发限流)
- /chat ChatRequest 扩展:resume_intent/resume_order/resume_query 可选字段
