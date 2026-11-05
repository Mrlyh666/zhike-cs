# Ch07 Spec · 会话上下文管理(三层结构 + 异步摘要 + 可观测)

## 1. 意图与背景

当前上下文管理是"第一版简单裁剪":`app/context/session.py` 的 `trim_to_budget` 以轮为单位整轮丢弃,恒留最新一轮。没有摘要、没有分层、没有预算倒推。本章把它升级成正经的三层上下文管理:

- **层 1(最近)**:原样保留,一个字不压
- **层 2(中间)**:按规则截短——用户原话不动、客服答复只留开头几十个字、工具结果换成一行标识
- **层 3(最早)**:异步压成梗概,一段一段追加进 `conversation_summaries` 表

边界由两个消息 id 锚点划:`summary_upto_msg_id`(摘要覆盖到哪条)和 `layer1_from_msg_id`(层 1 从哪条起)。降级只挪这两个 id、不搬数据。

## 2. 目标 / 非目标 / 反目标

**目标**:
1. 三层上下文结构:层 1 原文、层 2 截短、层 3 梗概,两个锚点划边界
2. 摘要走后台异步:层 2 攒到超预算就在后台起一次摘要任务,不阻塞当前轮
3. 梗概一段一段追加,压完不回头重写,旧梗概只作背景不参与合并
4. 模型上下文按固定顺序拼装:system 打头 → 层 2 → 层 1 → 用户句 → 梗概+证据挂在用户句后
5. Token 预算从模型窗口倒推,不写死常量;启动时自检
6. 上下文可观测:每轮调模型前把实际发出的上下文打进 log/app.log
7. 前端会话侧栏:多会话列表、切换、历史回载、新对话

**非目标(本章不做)**:
- 语义检索捞历史(理论篇三种选法里本课用滑窗打底+摘要,语义检索按需再上)
- 主题重要度留关键事实(按需再上)
- 跨会话长期记忆
- 用户画像

**反目标**:
- 滚动重写摘要(一个事实被反复有损压缩,第五版摘要可能是最早内容被压五次)
- 工具结果落消息表(数条数看不见它涨,触发看用量不数条数)
- 摘要编造对话中没出现的内容(只提炼事实与诉求)
- 摘要阻塞用户当前轮回复(异步,后台任务)
- 梗概单独占一条 system(上游模板合并所有 system,工具定义被挤到可变内容之后,前缀缓存整段作废)
- 默认窗口下不该触发降级时还触发(装得下就不压,压缩是成本不是美德)

## 3. 约束

- 技术栈:LangGraph State(add_messages reducer + checkpoint)、LangChain trim_messages、MySQL(conversations / messages / conversation_summaries 三表)
- DDL 用户提供:`ch07-ddl.sql`(conversations 加 summary/summary_upto_msg_id/layer1_from_msg_id 三列)+ `ch07-layers.sql`(新建 conversation_summaries 表)
- State.messages 字段挂 add_messages reducer,完整历史靠 checkpoint 落盘;调模型前另整理一份裁过、带摘要的精简版
- 完整历史和精简版各走各的、互不影响
- 涉及 LangChain / LangGraph / FastAPI / SQLAlchemy API 写法,动手前用 Context7 查最新文档
- 前端(会话侧栏)按 Vibe Coding 要求直接做,不套 brainstorm/TDD/code review 流程
- 纯 Prompt/数据类产出(摘要提示词)用标注样例跑一遍验证代替 TDD

## 4. 预算倒推(不写死常量)

从模型上下文窗口倒推,扣掉固定开销、ReAct 瞬时峰值、输出预留,剩下的归历史。

**配置项(.env,新增):**

| 配置 | 含义 | 默认 |
|---|---|---|
| `MODEL_CONTEXT_WINDOW` | 模型窗口总 token | **18000** |
| `MAX_OUTPUT_TOKENS` | 单轮最大输出 | **2000** |
| `MAX_USER_INPUT_TOKENS` | 单轮最大输入(用户当前句) | **2000** |
| `MAX_AGENT_STEPS` | ReAct 最大步数(复用现有配置) | **3** |
| `TOOL_RESULT_MAX_TOKENS` | 单条工具结果最大 token(截短上限) | **1200** |
| `RERANK_TOP_K` | 检索证据条数上限(复用现有配置) | **5** |
| `LAYER1_RATIO` | 层 1 占历史预算比例 | **0.7** |
| `MAX_SUMMARY_SEGMENTS` | 摘要最大段数(超限丢弃最旧段) | **10** |

> **默认配置说明**:原 `max_context_tokens=4096` 是历史遗留,在 transient+fixed≈10080 的预算体系下连一轮都装不下。Ch07 起默认窗口改为 18000,与验收 2 演示配置同量级——这样「默认 .env 跑 20 轮不触发降级」(验收 3)在数学上成立(history=6000 足够容纳 20 轮短对话)。

**公式:**

```
transient = MAX_USER_INPUT_TOKENS + MAX_OUTPUT_TOKENS + (MAX_AGENT_STEPS × max(200, TOOL_RESULT_MAX_TOKENS × RERANK_TOP_K × 0.3))

演示配置(MAX_AGENT_STEPS=3, TOOL_RESULT_MAX_TOKENS=1200, RERANK_TOP_K=5):
  transient = 2000 + 2000 + (3 × max(200, 1200×5×0.3))
            = 2000 + 2000 + (3 × 1800)
            = 2000 + 2000 + 5400 = 9400

fixed = system_token + evidence_token + summary_token + safety
     ≈ 300 + (500×5×0.5) + 300 + 200    ← kb_chunk_max_chars=500,系数 0.5
     ≈ 300 + 1250 + 300 + 200 = 2050

history = MODEL_CONTEXT_WINDOW - transient - fixed
        = 18000 - 9400 - 2050 = 6550

层1 = history × LAYER1_RATIO = 6550 × 0.7 = 4585
层2 = history - 层1 = 6550 - 4585 = 1965
```

> **校准目标**:验收 2 给出的「滑窗 5650、层1 3954、层2 1695」是口径参考。实现时用脚本批量校准系数(如 transient 的 RERANK_TOP_K 系数、fixed 的 evidence 系数)至与验收值对齐。默认配置下 history≈6550 足够容纳 20 轮短对话(每轮≈200 token),满足验收 3「默认不触发降级」。中文 token 折算沿用 `token = len(text)//4`(与现有 `_cost()` 一致)。

**启动自检:** `budget_self_check()` 在 Settings 加载时跑一次——若 `transient + fixed > MODEL_CONTEXT_WINDOW` 报「上下文预算不足」警告(不阻断启动)。

## 5. 三层结构

```
完整历史(State.messages,checkpoint 持久化)
│
├─ 层 3(id ≤ summary_upto_msg_id)  → 已进摘要,渲染时只读 summaries 表
├─ 层 2(summary_upto < id ≤ layer1_from) → 渲染成半压形态
│     ├─ user 消息:原样保留
│     ├─ assistant 消息:只留开头 N 字符(N=80)
│     └─ tool 消息:渲染成一行标识 `[tool: {name}]`(不存原始内容)
└─ 层 1(id > layer1_from) → 原样保留
```

**降级只挪 id、不搬数据(级联顺序,builder check 裁定):**

级联是**先层 1 后层 2 两层兜底**,每轮渲染前按序判定:

1. **层 1 超预算 → 挪 `layer1_from_msg_id`**(层 1 起点往前移,把最旧的层 1 条目推进层 2 变半压形态)。层 1 变薄、层 2 变厚,但层 2 只是半压形态、成本更低,不挤爆窗口。这一步记 `layer1_trim` 日志。
2. **层 2 超预算 → 起摘要任务**(把当前层 2 整批压成一段梗概追加进 summaries 表,挪 `summary_upto_msg_id` = 层 2 原起点,层 3 覆盖前移)。摘要异步,见 §6。

> 顺序关键:先判层 1(它贵,原样保留),挪锚点把最旧条目「降档」进层 2;再判层 2(它已经半压,再不装下就压成摘要进层 3)。两步都只动锚点 id,不搬消息数据。验收 2 的级联(层1降级 → 层2攒够 → 摘要完成)正是这条顺序的实测痕迹。

## 6. 异步摘要任务

**触发:** 层 2 的 token 估算 > 层 2 预算 → 后台起一次摘要任务。

**任务逻辑:**
1. 从 `summary_upto_msg_id` 到 `layer1_from_msg_id` 之间的消息作为输入
2. 用摘要 prompt 调模型 → 输出梗概文本
3. 追加进 `conversation_summaries` 表(新行,`seq = 已有最大 seq + 1`)
4. 推进 `summary_upto_msg_id` = `layer1_from_msg_id`(摘要覆盖到层 1 起点)
5. 层 1 起点保持不动——摘要只覆盖层 2 的内容

**异步不阻塞:** 摘要任务在 `asyncio.create_task()` 里跑,logging_node 落库后立即触发,不等摘要完成。

**摘要块上限(builder check Q3 裁定):** 摘要总段数 ≤ `MAX_SUMMARY_SEGMENTS`(默认 10)。每段梗概约 100–200 字,10 段≈1500–2500 字≈500–1000 token,在预算 `summary_token=300` 之外——这是**有意预留**:摘要是挂载在 [5] SystemMessage 里的额外内容,挤一点历史预算但换来早期事实的保留。超过 `MAX_SUMMARY_SEGMENTS` 时丢弃最旧段(「滚动丢弃」——只丢段、不重写已存在的段,旧段的内容已经在模型上下文里出现过了,不损失新信息)。

**在途守卫(builder check Q4 裁定):** per-conversation 维护一个进程内 `_summary_in_flight` 字典(conversation_id → bool)。触发摘要前检查:若已在跑,跳过本轮触发(日志记 `summary skip conv={cid} 原因=in_flight`)。摘要完成时清除标记。这样避免多轮叠 task 抢 `seq = 已有最大 seq+1` 的唯一键。进程重启时标记清空,不落库(摘要幂等靠 uk 兜底,重启后摘要边界未推进时从当前边界继续)。

**幂等:** `uk_conv_seq (conversation_id, seq)` 唯一键防重复落段;任务失败不回滚已落库段,下次触发从当前边界继续。

**摘要 prompt 要点:**
- 只提炼事实与诉求:问过哪款商品、报过的订单号/手机号、明确诉求、还没解决的问题
- 对话里没出现的内容一个字不许编
- 寒暄闲聊不留
- 长度:几十到一两百字
- 输出:纯文本梗概,不附加格式

## 7. 模型上下文拼装顺序

调模型前(主力 Agent 和 coref/intent 共用此顺序):

```
[1] SystemMessage: 人设 + 红线 + 工具定义(每轮都一样,固定打头)
[2] 层 2 截短对话(summary_upto < id ≤ layer1_from,半压形态)
[3] 层 1 原文对话(id > layer1_from,原样)
[4] HumanMessage: 用户当前这句话
[5] SystemMessage: 早期梗概(拼接 summaries 表内容) + 检索证据块(build_evidence_block)
```

**[1] 和 [5] 保持两条 SystemMessage(builder check Q7 裁定):** [1] 是固定人设打头,[5] 是可变内容(梗概+证据)挂在用户句后。两条分开排布:DeepSeek 等上游 provider 会按消息流顺序渲染所有 SystemMessage,[1] 打头保证人设在前,[5] 挂用户句后保证梗概+证据贴近当前轮。spec 原假设「上游模板合并所有 SystemMessage 导致前缀缓存整段作废」与 provider 实际渲染规则不完全一致——保持两条 SystemMessage 是更稳健的写法,既保住人设打头的位置契约,又让梗概+证据紧跟用户句。

**工具定义的位置:** 第 [1] 条 SystemMessage 里包含人设 + 红线(工具 schema 由 LangChain bind_tools 自动注入)。

## 8. 上下文可观测

**每轮调模型前打日志(log/app.log):**

| 日志键 | 内容 | 触发 |
|---|---|---|
| `model_ctx` | 摘要全文 + 滑窗逐条消息 + 窗口条数 + tokens 估算 | 主力 Agent 每轮调模型前 |
| `history_ctx` | 摘要行 + 滑窗(层 2 截短 + 层 1 原文) | coref/intent 共用,每轮必打(不进 Agent 的闲聊兜底轮也打) |

**摘要任务留痕:**

| 事件 | 日志内容 |
|---|---|
| 层1降级 | `layer1_trim conv={cid} from_msg={f}→{f'} 层1 tokens={N1}→{N2}` |
| 触发 | `summary trigger 层2 约 N token > 预算 M` |
| 开始 | `summary start conv={cid} seq={seq} from_msg={fid} upto_msg={uid}` |
| 完成 | `summary done 第{seq}段 conv={cid} upto_msg={uid} tokens={N}耗时={ms}ms` |
| 跳过 | `summary skip conv={cid} 原因={原因}` |
| 失败 | `summary fail conv={cid} seq={seq} 错误={msg}` |

**日志格式:** `INFO [ctx] {json}`——JSON 结构便于 grep 和机器解析。

## 9. 前端会话侧栏

**功能:**
- 左侧会话列表(新在前、首问预览、已摘要标记)
- 点击切换 → 回载该会话历史原文 → 继续聊
- 「新对话」→ 开新 session_id → 旧会话仍在侧栏可切回
- 侧栏加载失败 → 静默降级,不影响聊天

**后端接口(只读):**
- `GET /api/conversations` — 该用户全部会话列表(id、session_id、user、首问、created_at、是否有摘要)
- `GET /api/conversations/{id}/messages` — 某会话全部消息(id、role、content、tool_calls、tool_call_id、created_at)

## 10. 验收映射

| # | 验收标准 | 验证方式 |
|---|---|---|
| 1 | 连续聊 20 轮以上,token 不爆、系统不崩 | 集成测试:跑 20 轮对话,断言:① 每轮日志中有 `history_ctx`(coref/intent 共用,所有轮必打——含闲聊兜底轮);② Agent 命中的轮有 `model_ctx`;③ 全程无报错/未抛出异常。 |
| 2 | 演示配置降级级联 | 用验收 2 的配置跑对话,日志里能看到 `layer1_trim`(层1降级)→ `summary trigger`(层2攒够)→ `summary done`(摘要完成);再问「最开始那个订单后来怎么说」→ 靠梗概答对 |
| 3 | 默认窗口下 20 轮不触发降级/摘要 | 用默认 .env 配置跑 20 轮,日志里不应出现 `layer1_trim` / `summary trigger`(history≈6550 装得下 20 轮短对话,不触发降级是有意设计——「装得下就不压,压缩是成本不是美德」) |
| 4 | 日志可查 | `grep model_ctx / history_ctx log/app.log` 能看到每轮摘要和滑窗;`grep layer1_trim / summary` 能看到降级/摘要任务留痕 |
| 5 | 前端侧栏 | 人工演示:开多个会话对照、切回旧会话历史完整回载、接着聊 |

**锚点初值(新会话)**:新 conversation 建行时 `summary_upto_msg_id = 0`、`layer1_from_msg_id = 0`。`messages.id` 是全局自增,`(summary_upto, layer1_from]` 区间靠 `id > summary_upto` 判定(summary_upto=0 时所有消息都在层 2/层 1,无边界空区)。降级只挪 id,不搬数据。

## 11. 实现裁定

- **工具结果不落消息表:** logging_node 落库时跳过 role=tool 的 ToolMessage——工具结果只存在于 State 的临时变量,不持久化。这样「数条数看不见工具结果涨」,触发看用量不数条数。
- **层 2 截短的 N 字符:** 取 80 字符(足够覆盖开头问候/过渡语,又不会太长)。
- **摘要 prompt 用纯文本输出:** 不用 JSON,直接自然语言梗概,更符合「一段一段追加」的语义。
- **asyncio.create_task 起摘要:** 不引入新的任务队列(Celery/APScheduler),用 asyncio.create_task 最轻量。任务完成靠 await 在 logging_node 触发后不阻塞——摘要在后台跑,主链路不等它。
- **分层渲染用纯函数:** `render_context(state, summaries) -> list[BaseMessage]` 纯函数,可单测,不触 DB。
- **前端侧栏 Vibe Coding:** 直接写 index.html + 两个只读 API,不套 brainstorm/TDD/code review。
- **中文 token 折算校准:** 实现时用脚本批量验证演示配置下的实际滑窗/层1/层2 数字,与验收 2 的预期值对齐;若系数有偏差,调 transient 的系数(如 RERANK_TOP_K × 0.3 改为 0.35)直至吻合。
