# Ch09 Spec · Langfuse 可观测性与数据飞轮

> 用户拍板(2026-11-06):Langfuse 自部署选**本地 Windows Docker**(方案 A);评估定时触发走 Windows 计划任务 + `make eval`。DDL 由用户定稿(review_queue / eval_runs / low_confidence_questions 加两列),本 spec 照抄不改动。

## 1. 意图与背景

给客服系统装上眼睛、把答不上的问题变成改进燃料:① 接 Langfuse 全链路 trace(每个节点的 prompt、工具调用、检索结果、token 消耗、耗时),界面铺开看;② 意图识别结果进 trace 元数据,按意图维度统计 token 花销;③ 三入口把答不上的问题送进 ch04 问题池(带召回片段快照),标准化查重后进 review_queue 待审队列,人工审核通过走 ch03 落库——飞轮闭环;④ 复用 ch04 评估集定期跑,分数落 eval_runs 连趋势。

## 2. 现状核对(2026-11-06 探索结论)

| 项 | 现状 |
|---|---|
| Langfuse | 零集成;回调挂点 `workflow.py:87` `builder.compile(checkpointer=...)`;无 Makefile |
| 意图信号 | `intent_node` 已产 intent+confidence(State 有),未进 trace |
| 问题池 | `pool.py add_low_confidence_question` 仅 self_check 入口、reason 固定、无快照参数;gate 拦下已落池 |
| 置信度闸 | gate_node 单信号(evidence_score vs kb_min_score);精排分数原料齐(evidence 列表项含 score,Top1 已取 max) |
| 反馈入口 | **现状偏差**:CSAT 章节(合 main 的姊妹功能 ch09a)已把 👍/👎 接了后端状态机——需求书写作时"纯前端"假设过时;user_feedback 落池直接挂新链路 |
| ch03 落库 | `builder.py` 仅 build_from_dir 目录批量,**缺单条入库函数**(审核通过写回用) |
| 评估 | run_eval.py 的 Recall@K/MRR 纯函数可复用;Faithfulness 走 ch04 faith_cases;无落表无定时 |
| 前端先例 | kb.html 运维台(静态页 + fetch API),/review 照此模式 |

## 3. 目标 / 非目标 / 反目标

**目标**:
1. `make langfuse-up` 起 Langfuse+Postgres,`make dev` 起应用;任意请求 trace 树在 :3000 铺开(节点级 prompt/工具调用/检索结果/token/耗时)
2. 意图写进 trace 元数据;提供按意图聚合的 token 花销统计(验收 5)
3. 三入口落池,各带 `source` 标注与召回快照:检索置信度低(evidence_confidence 正式化,阈值拿 ch04 评估集校准)、模型自评不足(ch04 已有)、用户反馈未解决(CSAT 👎 链路挂接)
4. 飞轮流水线:标准化改写(配示例答案)→ 与待审队列查重(命中累加 occurrence_count、原话记 matched_review_id)→ 人工通过 → ch03 单条落库写回知识库
5. `make eval` 跑评估,分数落 eval_runs;提供趋势对比接口/页面区块
6. `/review` 后台管理页:列表(标准化问题/次数/示例答案)+ 详情(归并原话+召回片段)+ 通过/驳回

**非目标**:低置信度问题按主题归类的微调分类器;Langfuse 的 SaaS 版;仓储类更多外部系统。

**反目标**:
- trace 挂接阻塞或搞挂对话主链路(Langfuse 不可用时对话必须照常)
- 阈值拍脑袋(必须拿 ch04 评估集校准并记录校准过程)
- 查重新建行而不合并(飞轮变成重复问题垃圾场)
- 审核页看不到召回快照(没有依据的审核是瞎审)

## 4. Langfuse 接入

**部署(docker-compose.langfuse.yml,新建):**
- `langfuse/langfuse:2` + `postgres:16-alpine` 两个服务,映射 3000;资源占用小,适合本地 Windows Docker(用户拍板方案 A)
- 环境变量走 .env:`LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` / `LANGFUSE_HOST`(默认 http://localhost:3000);**未配置 → LangfuseCallbackHandler 不创建,对话照常**(fail-open)
- `make langfuse-up`(docker compose -f docker-compose.langfuse.yml up -d)、`make dev`(uvicorn)、`make eval`(评估流水线)——新建 Makefile

**挂接(代码侧):**
- `langfuse.langchain.CallbackHandler` 在 `build_workflow(..., langfuse_handler=None)` 编译时经 `config={"callbacks": [handler]}` 挂一次(具体 API 动手前 Context7 查 langfuse-langchain 最新签名)
- trace 树要求:每个节点一个 span,prompt/工具调用/检索结果/token/耗时都进对应 span 属性——LangChain 回调自动覆盖 LLM/Tool 调用,节点级用 `handler` 的自定义 metadata 或 per-node `RunnableConfig` 补
- **fail-open 铁律**:handler 创建失败/Langfuse 不可达 → 记 warning 继续,零阻塞

## 5. Cost Control

- intent_node 产出后,把 `{"intent": ..., "confidence": ...}` 写进 trace metadata(节点 span 的 metadata 字段)
- 统计口径:Langfuse UI 自带按 metadata 过滤的 token 聚合;另提供 `/api/observability/cost-by-intent` 从 Langfuse API 拉取按意图聚合的 token 花销(供 /observability 页展示)——拉取失败返回空表不阻塞
- trace_id 与会话关联:handler 设 session_id = conversation_id 或 sessionId,Langfuse 界面按会话筛选

## 6. 数据飞轮三入口

统一落池函数改造:`add_low_confidence_question(raw_question, reason, conversation_id, source, retrieved_chunks=None)`——source 由调用方给,快照参数新增;失败仍 fail-open。

**入口 1 · 检索置信度低(闸升级,位置不动:检索后、Agent 前):**
- `evidence_confidence` 由三个信号合成:精排 Top1 相关性分、有效证据条数(score≥kb_min_score 的条数)、Top1-Top2 分差
- 信号权重与阈值拿 **ch04 评估集校准**:跑评估集统计命中/未命中样本的证据分布,选能把低置信样本拦住、同时误杀率可接受的工作点;校准过程与结论记 dev-notes
- 拦下 → 兜底话术 + 落池(source="retrieval_low_conf") + **快照回捞**(见下) + handoff(照旧)

**入口 2 · 模型自评不足:** ch04 已在(self_check),只补快照参数(自评发生在生成段,当轮若走过检索则回捞,否则空)

**入口 3 · 用户反馈未解决:** 挂 CSAT 链路——`POST /api/csat/survey` 提交 score≤3 时(或 👎 点击时),把该轮用户问题落池(source="user_feedback",快照同上尽力回捞);与 csat_surveys 表并存不双写冲突

**快照尽力回捞:** 落池时查该会话当轮是否有检索结果——gate/retrieval 节点把 evidence(Top 几条的 chunk 原文与得分)写进 State 新字段 `retrieval_snapshot`;落池函数从 State 或按 conversation 最新 trace 取;没走检索(闲聊/业务数据类)存 NULL

## 7. 飞轮流水线

```
low_confidence_questions(原话+快照)
  → 标准化(LLM:口语原话 → FAQ 式问题 + 示例答案)   [纯 Prompt,标注样例验证]
  → 查重(LLM:与 review_queue 待审行逐条判同义;命中 → 累加 occurrence_count,
         原话行记 matched_review_id;未命中 → 新建缺口行)
  → review_queue 待审
  → 人工 /review 页审核:通过(补核准答案)→ ch03 单条落库写回知识库;驳回 → 标记
```

- **ch03 补单条落库:** builder 加 `add_single_knowledge(question, answer, milvus, embed)`——走既有 chunk→embed→MySQL+Milvus 双写链路,幂等(内容判重沿用 ch03 应用层判重)
- 标准化/查重 Prompt 放 `app/prompts/flywheel.py`;查重比对范围 = 全部待审行(数量小,逐条 LLM 判;已通过历史不做比对库——知识库本身已有判重,重复入会落空)

## 8. 评估流水线与前端

**eval_runs 落表:** `make eval` → 复用 ch04 评估集跑检索段(Recall@K/MRR 纯函数)+ 生成段(Faithfulness)→ 一行落 eval_runs(triggered_by=手动/定时, metrics JSON)→ `GET /api/eval/trend` 返回按时间序列(前端画简表/趋势对比块)

**定时:** Windows 计划任务(用户拍板)每日跑 `make eval`(triggered_by=定时);手动触发 = `make eval` 带 flag 或 API

**/review 后台页(Vibe 豁免 TDD):** 静态页 `static/review.html` + 路由 `/review`——照 kb.html 运维台模式;列表列:标准化问题/出现次数/示例答案/状态;详情弹层:归并原话列表(low_confidence_questions WHERE matched_review_id)+ 召回片段快照(原文与得分);操作:通过(填核准答案→落知识库→状态=通过)/驳回(状态=驳回)

**/observability 页(Vibe):** 静态页 `static/observability.html` + 路由 `/observability`——成本按意图聚合表(调 §5 API)+ 评估趋势对比(调 §8 API);Langfuse 链接跳 :3000

## 9. 验收映射

| # | 验收 | 验证 |
|---|---|---|
| 1 | Langfuse 点开任意请求看完整链路 | 起栈后手工:发一请求 → :3000 铺开 trace 树 |
| 2 | 问知识库没有的问题 → 兜底话术 + 问题进待审队列;审核页可见原话+快照 | 集成测试(落池+快照断言)+ 手工 |
| 3 | 审核通过 → 同问题再问能答对 | 集成测试(单条落库 + 检索命中)|
| 4 | 聊天页点 👎 → 问题落池 → 标准化查重后出现在待审队列 | 集成测试 |
| 5 | 按意图汇总 token 花销,哪类意图最烧钱可见 | 手工(/observability)+ API 测试 |
| 6 | 评估至少跑两轮,指标趋势对比可见 | 测试(两行 eval_runs + trend 接口)+ 手工 |

## 10. 实现裁定

- Langfuse SDK 依赖:`langfuse` + `langfuse-langchain`(动手前 Context7 查与 langchain 1.x 的兼容版本)
- trace 挂接只动 `build_workflow` 签名(lifespan 建 handler 传入),节点内部零改动优先
- 快照截断:Top 5 条、每条原文截 200 字,防 JSON 膨胀
- review_queue 查重用 LLM 判同义(不做 embedding 相似度——待审行数量小,LLM 判断更准且免索引)
- /review、/observability 两页共用 kb.html 的静态页风格;不鉴权(项目现状)
- CSAT 与飞轮并存:👎 落池不写 csat_surveys,问卷提交(score≤3)也落池——两个时点可能双落同一问题,查重合并消化,可接受
