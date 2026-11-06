# Ch09 Langfuse 可观测性与数据飞轮 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Langfuse 全链路 trace + 按意图 token 统计 + 三入口问题落池(带召回快照)→ 标准化查重 → review_queue 待审 → 人工审核写回知识库;评估定期跑落 eval_runs 看趋势;/review 与 /observability 两个后台页。

**Architecture:** Langfuse 经 CallbackHandler 在 build_workflow 编译点挂接(fail-open);飞轮 = pool.py 统一落池函数(source+快照参数)→ flywheel.py 流水线(标准化/查重 Prompt + 归并服务)→ ch03 builder 补单条落库;评估复用 ch04 纯函数落 eval_runs;前端两静态页照 kb.html 模式。

**Tech Stack:** langfuse + langfuse-langchain(动手前 Context7 查兼容版本)、docker compose(langfuse:2+postgres:16)、FastAPI/SQLAlchemy、Windows 计划任务。

**Spec:** `docs/ch09-spec.md`(10 节;DDL 用户定稿照抄)。

## Global Constraints

- **fail-open 铁律**:Langfuse 不可达/未配置 → 对话照常,只记 warning;落池失败同理(既有约定)
- DDL 照用户定稿逐字落仓(`migrations/ch09_observability.sql`),不改列不加列
- evidence_confidence 阈值必须产出校准记录(dev-notes 记评估集分布与选点过程),禁止直接写死未校准值
- 快照截断:Top 5 条、每条原文 200 字
- 查重 = LLM 判同义(不用 embedding 相似度);比对范围 = review_queue 全部待审行
- 纯 Prompt 类产出用标注样例/评估集验证代替 TDD;前端两页 Vibe 豁免 TDD
- 单测隔离:conftest sqlite://;新表 create_all 生成
- 涉及 langfuse/langfuse-langchain API 动手前 Context7 查最新文档

## Review Focus

spec 隐含但任务测试未直接覆盖、最易咬人的五个输入:

1. **Langfuse 超时/不可达拖挂对话主链路** → handler 创建失败或 aflush 阻塞时请求必须照常返回 → 钉 **T5**(monkeypatch handler 抛错,断言对话结果不受影响)
2. **查重把同义问题建成两行** → 命中必须累加 occurrence_count 且原话行记 matched_review_id → 钉 **T4**(两次落池同义句断言 1 行 count=2)
3. **召回快照把超长原文/全量条目塞进 JSON** → 截断 Top5×200 字 → 钉 **T2**(超长 mock 断言截断)
4. **校准阈值直接拍脑袋写死** → 无校准记录 = 未完成 → 钉 **T2**(校准脚本断言输出阈值与依据)
5. **metrics JSON 结构漂移导致 trend 接口崩** → trend 对缺键/旧结构容错 → 钉 **T6**(畸形 metrics 行断言容错返回)

## File Structure

```
docker-compose.langfuse.yml  # New: langfuse:2 + postgres:16-alpine(:3000)
Makefile                     # New: langfuse-up / dev / eval / eval-cron
requirements.txt             # Mod: +langfuse +langfuse-langchain
migrations/ch09_observability.sql  # New: 用户 DDL 照抄
app/db/models.py             # Mod: +ReviewQueue +EvalRun;LowConfidenceQuestion +2 列
app/db/pool.py               # Mod: 落池函数 +source/retrieved_chunks 参数
app/agent/nodes.py           # Mod: gate_node 闸升级 + retrieval_snapshot 写 State
app/agent/workflow.py        # Mod: build_workflow callbacks 参数
app/agent/state.py           # Mod: +retrieval_snapshot
app/core/config.py           # Mod: +langfuse 三配置/evidence_confidence 阈值
app/prompts/flywheel.py      # New: 标准化/查重 Prompt
app/flywheel/pipeline.py     # New: 标准化→查重→归并服务
app/knowledge/builder.py     # Mod: +add_single_knowledge 单条落库
app/api/flywheel_api.py      # New: review 列表/详情/通过/驳回
app/api/observability_api.py # New: cost-by-intent + eval trend
app/api/csat.py              # Mod: survey 提交 score<=3 落池(user_feedback)
evals/run_ch09_eval.py       # New: 评估流水线入口(落 eval_runs)
evals/calibrate_gate.py      # New: 阈值校准脚本(产物记 dev-notes)
static/review.html           # New(Vibe)
static/observability.html    # New(Vibe)
app/main.py                  # Mod: +2 路由 +2 页面
docs/ch09-plan.md            # 本计划
dev-notes/ch09.md            # 追记
tests/test_ch09_*.py         # models/pool_gate/flywheel/eval/api
```

---

### Task 0: Langfuse 基础设施 + Makefile

**Files:**
- Create: `docker-compose.langfuse.yml`、`Makefile`
- Modify: `requirements.txt`(+langfuse +langfuse-langchain,版本 Context7 查后定)
- Modify: `.env.example`(+LANGFUSE_PUBLIC_KEY/SECRET_KEY/HOST,注释:空=不挂 trace)

**Interfaces:**
- Produces: `make langfuse-up` 起 :3000;`make dev` 起 uvicorn;`make eval` 跑评估入口(T6 实装,Makefile 先占位 `python -m evals.run_ch09_eval`)

- [ ] **Step 1: 写 docker-compose.langfuse.yml**(langfuse:2 依赖 postgres:16-alpine,端口 3000:3000,LANGFUSE_* 最小环境组)+ Makefile 四目标
- [ ] **Step 2: 验证** `make langfuse-up` 后 `curl -s -o /dev/null -w "%{http_code}" http://localhost:3000` 返回 200(手工;CI 不依赖)
- [ ] **Step 3: Commit** `feat(ch09): T0 langfuse stack + makefile`

### Task 1: 数据层——两张新表 + 问题池加列

**Files:**
- Create: `migrations/ch09_observability.sql`(用户 DDL 照抄)
- Modify: `app/db/models.py`(+ReviewQueue +EvalRun;LowConfidenceQuestion +retrieved_chunks JSON/matched_review_id)
- Test: `tests/test_ch09_models.py`

**Interfaces:**
- Produces: `ReviewQueue`(normalized_question/ai_suggested_answer/occurrence_count/review_status Enum('待审','通过','驳回')/approved_answer);`EvalRun`(triggered_by Enum('定时','手动')/dataset_size/metrics JSON);`LowConfidenceQuestion.retrieved_chunks: JSON|None`、`.matched_review_id: int|None`

- [ ] **Step 1: 失败测试**——列集合断言 ×3(照 T0 测试模式);JSON 列类型断言(MYSQL JSON ↔ sqlite 兼容,沿用 ToolAuditLog payload 先例)
- [ ] **Step 2: 跑 RED** → **Step 3: 实现**(models 三处 + DDL 照抄落仓) → **Step 4: 跑 GREEN** → **Step 5: Commit** `feat(ch09): T1 review_queue/eval_runs models + lcq columns`

### Task 2: 落池改造 + 闸升级 + 阈值校准

**Files:**
- Modify: `app/db/pool.py`(签名扩展)、`app/agent/state.py`(+retrieval_snapshot)、`app/agent/nodes.py`(gate_node)、`app/core/config.py`(+evidence_confidence_threshold)
- Create: `evals/calibrate_gate.py`
- Test: `tests/test_ch09_pool_gate.py`

**Interfaces:**
- Consumes: ch04 评估集 `evals/ch04_evalset.json`(校准数据)
- Produces:
  - `add_low_confidence_question(raw_question, reason, conversation_id=None, source="self_check", retrieved_chunks=None)`——retrieved_chunks 传 dict 列表落 JSON,截断 Top5×200 字
  - `compute_evidence_confidence(evidence: list[dict]) -> float`——三信号合成:Top1 分(归一化)、有效条数(score≥kb_min_score)、Top1-Top2 分差;权重 T2 校准定稿后写 config
  - State `retrieval_snapshot: list[dict]|None`;gate_node 通过/拦截都写快照
  - 校准脚本:跑 ch04 评估集检索段 → 输出命中/未命中样本的 evidence_confidence 分布 → 给出建议阈值与误杀率

- [ ] **Step 1: 失败测试**——落池 source/快照落列断言;快照截断断言(Review Focus 3);compute_evidence_confidence 三信号单调性(证据越好分越高);gate 拦截路径断言 retrieved_chunks 非空、闲聊路径为 NULL
- [ ] **Step 2: 跑 RED** → **Step 3: 实现**(pool/节点/合成函数) → **Step 4: 校准脚本跑评估集**(纯数据任务:输出写 dev-notes;阈值定稿进 config) → **Step 5: 跑 GREEN** → **Step 6: Commit** `feat(ch09): T2 pool+gate upgrade + calibrated threshold`

### Task 3: user_feedback 入口(CSAT 挂接)

**Files:**
- Modify: `app/api/csat.py`(survey 提交 score<=3 落池 + 👎 点击落池择一——裁定:问卷提交时落池,携带该轮快照)
- Test: `tests/test_ch09_api.py` 追加

**Interfaces:**
- Consumes: T2 落池函数;快照从 retrieval_snapshot(经会话当轮)尽力回捞
- Produces: 问卷提交 score≤3 → low_confidence_questions +1 行(source="user_feedback")

- [ ] **Step 1: 失败测试**(score=2 提交 → 断言问题池新行 source=user_feedback;score=4 → 不落) → **Step 2: RED** → **Step 3: 实现** → **Step 4: GREEN** → **Step 5: Commit** `feat(ch09): T3 user_feedback entry`

### Task 4: 飞轮流水线(标准化/查重/归并 + ch03 单条落库)

**Files:**
- Create: `app/prompts/flywheel.py`、`app/flywheel/pipeline.py`
- Modify: `app/knowledge/builder.py`(+add_single_knowledge)
- Create: `evals/ch09_flywheel_samples.json`(标准化/查重标注样例 ≥6 条)
- Test: `tests/test_ch09_flywheel.py`

**Interfaces:**
- Consumes: T1 ReviewQueue 模型;T2 落池行
- Produces:
  - `normalize_question(raw: str) -> {"question": str, "suggested_answer": str}`(LLM;Prompt 标注样例验证)
  - `ingest_low_confidence(raw_question, reason, conversation_id, retrieved_chunks=None)`——标准化 → 与全部待审行 LLM 判同义 → 命中:occurrence_count+1 且原话行记 matched_review_id;未命中:新建缺口行(occurrence_count=1)
  - `add_single_knowledge(question, answer, milvus, embed) -> dict`——单条双写(MySQL pending→embed→Milvus→done,幂等沿用应用层内容判重)
  - `approve_review(queue_id, approved_answer) -> dict`——状态置通过 + add_single_knowledge;`reject_review(queue_id) -> dict`——状态置驳回

- [ ] **Step 1: 标注样例**——evals JSON 写好(标准化 3 条口语→FAQ 式、查重 3 对同义/不同义;纯 Prompt,人工审一遍)
- [ ] **Step 2: 失败测试**(桩 LLM 返样例 JSON)——ingest 同义句两次断言 1 行 count=2(Review Focus 2);不同义断言 2 行;approve 走 add_single_knowledge(milvus/embed 桩)断言双写与状态;reject 断言状态
- [ ] **Step 3: 跑 RED** → **Step 4: 实现**(Prompt + pipeline + builder 单条;Prompt 拿 Step 1 样例验证一遍记录结果) → **Step 5: 跑 GREEN** → **Step 6: Commit** `feat(ch09): T4 flywheel pipeline + single-knowledge writeback`

### Task 5: Langfuse 挂接 + cost-by-intent

**Files:**
- Modify: `app/agent/workflow.py`(build_workflow +callbacks)、`app/main.py`(lifespan 建 handler)、`app/core/config.py`
- Create: `app/api/observability_api.py`(cost-by-intent)
- Test: `tests/test_ch09_langfuse.py`

**Interfaces:**
- Consumes: T0 Langfuse 栈;langfuse CallbackHandler(Context7 查签名)
- Produces: `.env` 配齐时编译挂 callbacks;未配置/不可达 → None + warning(对话照常);`GET /api/observability/cost-by-intent` → Langfuse API 聚合 `[{intent,total_tokens,req_count}]`,失败返 []

- [ ] **Step 1: 失败测试**——env 配齐断言 config["callbacks"] 非空;env 空/monkeypatch handler 构造抛错断言 build 照常且 callbacks 空(Review Focus 1);intent_node 后 trace metadata 含 intent(桩 handler 收集断言);cost-by-intent 对 Langfuse API 桩断言聚合结构、对不可达断言 []
- [ ] **Step 2: 跑 RED** → **Step 3: 实现**(Context7 查后落码) → **Step 4: 跑 GREEN** → **Step 5: Commit** `feat(ch09): T5 langfuse wiring + cost-by-intent`

### Task 6: 评估流水线 + trend

**Files:**
- Create: `evals/run_ch09_eval.py`、`app/api/observability_api.py` 追加 trend
- Test: `tests/test_ch09_eval.py`

**Interfaces:**
- Consumes: ch04 评估集与指标纯函数(run_eval.py 检索段);T1 EvalRun
- Produces: `python -m evals.run_ch09_eval [--manual]`——跑检索段+生成段→metrics JSON→落 eval_runs 一行(triggered_by=手动/定时);`GET /api/eval/trend` → `[{id,created_at,triggered_by,metrics}]` 按时间升序;**畸形 metrics 行容错跳过不崩**(Review Focus 5)

- [ ] **Step 1: 失败测试**——连跑两轮断言 eval_runs 2 行且 metrics 键齐(验收 6);trend 对畸形行(如 metrics="not-json")容错;--manual 断言 triggered_by=手动
- [ ] **Step 2: 跑 RED** → **Step 3: 实现**(检索段桩化跑通结构;生成段 Faithfulness 桩 or 复用 ch04;真跑需 .env,标注 SKIP 逻辑) → **Step 4: 跑 GREEN** → **Step 5: Commit** `feat(ch09): T6 eval pipeline + trend`

### Task 7: /review 后台页 API

**Files:**
- Create: `app/api/flywheel_api.py`
- Test: `tests/test_ch09_flywheel.py` 追加

**Interfaces:**
- Consumes: T1/T4
- Produces:
  - `GET /api/review/queue` → `[{id,normalized_question,ai_suggested_answer,occurrence_count,review_status}]`
  - `GET /api/review/queue/{id}` → 详情 + `sources: [{raw_question,retrieved_chunks,created_at}]`(low_confidence_questions WHERE matched_review_id)
  - `POST /api/review/queue/{id}/approve` body `{"approved_answer": str}` → 状态=通过 + 单条落知识库
  - `POST /api/review/queue/{id}/reject` → 状态=驳回
  - 详情接口挂路由前缀 `/review` 页面数据源

- [ ] **Step 1: 失败测试**——造 2 原话 1 缺口(经 T4 ingest)→ 列表断言;详情断言 sources 2 条含快照;approve 桩断言双写+状态;reject 断言;404 分支
- [ ] **Step 2: 跑 RED** → **Step 3: 实现** → **Step 4: 跑 GREEN** → **Step 5: Commit** `feat(ch09): T7 review queue API`

### Task 8: 前端两页(Vibe,豁免 TDD)

**Files:**
- Create: `static/review.html`、`static/observability.html`
- Modify: `app/main.py`(+`/review`、`/observability` FileResponse 路由)

**Interfaces:**
- Consumes: T7 review API、T5/T6 observability API

- [ ] **Step 1: 实现**——照 kb.html 运维台风格:review 页(列表/详情弹层含原话+快照/通过填核准答案/驳回);observability 页(按意图 token 表 + eval 趋势块 + Langfuse :3000 链接)
- [ ] **Step 2: Commit** `feat(ch09): T8 review + observability pages (vibe)`

### Task 9: 验收 e2e + 收尾

**Files:**
- Create: `tests/test_ch09_e2e.py`
- Modify: `dev-notes/ch09.md`、`README.md`、`AGENTS.md`

**Interfaces:**
- Consumes: T2-T7 全链

- [ ] **Step 1: 失败测试**——验收 2:gate 拦截 → 兜底 + 问题池有快照行 → ingest → review_queue 有缺口 → 详情含原话快照;验收 3:approve(桩 milvus/embed)→ 检索命中该知识;验收 4:CSAT survey score=2 → 落池 → ingest → 待审队列含该问题;验收 6:两轮 eval → trend 2 行
- [ ] **Step 2: 跑 RED** → **Step 3: 补缺口实现** → **Step 4: GREEN → 全量回归 `pytest -q` 全绿** → **Step 5: Commit** `feat(ch09): T9 acceptance e2e`
- [ ] **Step 6: 文档同步 + 手工演示清单(四页面)写 dev-notes** → Commit `docs(ch09): T9 sync` → **FF 合回 main → push**

## Self-Review

**1. Spec coverage:** §4 接入→T0/T5;§5 成本→T5;§6 三入口+快照+校准→T2/T3;§7 流水线+单条落库→T4/T7;§8 eval+trend→T6;前端两页→T8;验收 1→T5 手工、2→T9、3→T9、4→T9、5→T5、6→T6/T9。无缺口。

**2. Step scan:** 每 step 单一动作;Prompt 类按用户要求以标注样例验证替代 TDD(Step 1 样例+Step 4 验证记录);无 TBD 行;接口签名与测试名一一对应。

**3. Type consistency:** `add_low_confidence_question(raw_question, reason, conversation_id=None, source="self_check", retrieved_chunks=None)` 全任务一致;`ingest_low_confidence` 与 T7 详情 sources 字段(raw_question/retrieved_chunks)一致;`add_single_knowledge(question, answer, milvus, embed)` T4/T7/T9 一致。

**4. Review Focus:** 五条全钉(Langfuse fail-open T5、查重合并 T4、快照截断 T2、校准记录 T2、trend 容错 T6)。

**5. Proportion:** 计划 ≈ spec 1.6 倍,代码块仅测试断言/签名,无实现转录。
