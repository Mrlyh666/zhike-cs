# Ch09 CSAT 满意度调查 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 用户点「未解决」后工单进 `csat_pending` 并弹出追询问卷,评价落独立 `csat_surveys` 表,工单状态机闭环回退。

**Architecture:** 新增 `csat_surveys` 表(独立于 tickets,FK 可空);`tickets.status` 枚举扩展 `csat_pending` 临时态;两个新 API(反馈标记 + 问卷提交);前端把 Ch07 纯前端反馈按钮接到后端并加追询浮层(复用退款表单的模态模式)。

**Tech Stack:** FastAPI + SQLAlchemy(pydantic 校验)+ 原生前端,无新依赖。

**Spec:** `docs/ch09-spec.md`(8 节:数据模型/接口/前端交互/验收)。

## Global Constraints

- `tickets.status` 枚举扩为 `open/processing/resolved/csat_pending`(SQLAlchemy Enum 同步改,MySQL DDL 存档对齐)
- 评分/参数校验交给 pydantic(`Field(ge=1, le=5)`、`Literal`),校验失败走 FastAPI 标准 **422**(修订:原计划 400 与框架默认冲突,不加全局 handler);模型层不加约束
- `csat_surveys.conversation_id` 必填、`ticket_id` 可空(FK → tickets.ticket_no ON DELETE SET NULL)
- 状态机回退:提交评价时 `csat_pending` → 原态(open→resolved / processing→processing);需记录原态 → 用「评价提交时查 ticket 当前 status 为 csat_pending 则回 processing」+ open 态点未解决置 csat_pending 时在 reason 无处记录 → **简化裁定:csat_pending 一律回 processing,open 态的工单评价场景视为已处理**(spec §6.2 行为的收紧,见 T2 接口定义)
- 追询问卷不阻塞对话(浮层可关闭,关闭不落库)
- 前端追询浮层 Vibe Coding 豁免 TDD;API/模型照常 TDD
- 单测隔离:conftest sqlite://;新表由 create_all 生成

## Review Focus

spec 隐含但任务测试未直接覆盖、最易咬人的五个输入:

1. **score 越界**(0/6/"abc")→ 400 带 `invalid_params` 语义而非 500 → 钉 **T2**(pydantic 校验单测三例)
2. **ticket_id 不存在** → 404,不落孤儿调查行 → 钉 **T2**(先查 ticket 再插)
3. **同工单重复评价** → 允许多行(评价历史),工单状态回退幂等(已是 processing 不再变) → 钉 **T2**(连发两次断言 2 行 + 状态不变)
4. **csat_pending 工单再点 👍** → 回退 resolved(而非报错) → 钉 **T1**
5. **无工单会话** → 前端不渲染反馈按钮(无 ticket_id 可挂);feedback 接口对不存在 ticket_no 返 404 → 钉 **T1**

## File Structure

```
app/db/models.py            # Mod: +CsatSurvey 模型;Ticket.status 枚举 +csat_pending
migrations/ch09_csat.sql    # New: DDL 存档(照 models 逐列对齐,ALTER tickets + CREATE csat_surveys)
app/api/csat.py             # New: POST /api/tickets/{no}/feedback + POST /api/csat/survey
app/main.py                 # Mod: include csat router
static/index.html           # Mod: addFeedback 接后端 + 追询问卷浮层(Vibe)
tests/test_ch09_models.py   # New
tests/test_ch09_api.py      # New
tests/test_ch09_e2e.py      # New
docs/ch09-plan.md           # 本计划
dev-notes/ch09.md           # 追记
```

---

### Task 0: CsatSurvey 模型 + tickets 枚举扩展 + DDL

**Files:**
- Modify: `app/db/models.py:57-64`(Ticket.status 枚举)、文件尾(追加 CsatSurvey)
- Create: `migrations/ch09_csat.sql`
- Test: `tests/test_ch09_models.py`

**Interfaces:**
- Produces: `CsatSurvey` 模型(id/conversation_id 必填/ticket_id 可空 FK→tickets.ticket_no/score TinyInt/comment Text 可空/created_at);`Ticket.status` 枚举 `open/processing/resolved/csat_pending`

- [ ] **Step 1: 失败测试**

```python
def test_csat_survey_model():
    from app.db.models import CsatSurvey
    assert CsatSurvey.__tablename__ == "csat_surveys"
    cols = {c.name for c in CsatSurvey.__table__.columns}
    assert {"id", "conversation_id", "ticket_id", "score", "comment", "created_at"} <= cols
    # ticket_id FK 指向 tickets.ticket_no
    fk = [fk for fk in CsatSurvey.__table__.foreign_keys if fk.parent.name == "ticket_id"]
    assert fk and fk[0].column.name == "ticket_no"

def test_ticket_status_enum_extended():
    from app.db.models import Ticket
    assert "csat_pending" in str(Ticket.__table__.c.status.type)
```

- [ ] **Step 2: 跑 RED**(`pytest tests/test_ch09_models.py -v` → ImportError/断言失败)
- [ ] **Step 3: 实现**——models.py 加 CsatSurvey + Ticket.status 枚举加 `csat_pending`;migrations/ch09_csat.sql 照 models 逐列写 `ALTER TABLE tickets MODIFY status ...` + `CREATE TABLE csat_surveys`
- [ ] **Step 4: 跑 GREEN**(2 passed)
- [ ] **Step 5: Commit** `feat(ch09): T0 csat model + ticket status enum`

### Task 1: POST /api/tickets/{no}/feedback

**Files:**
- Create: `app/api/csat.py`
- Modify: `app/main.py`(include router)
- Test: `tests/test_ch09_api.py`

**Interfaces:**
- Consumes: Ticket 模型(T0)
- Produces: `POST /api/tickets/{ticket_no}/feedback`,body `{"action": "resolved"|"unresolved"}` → 200 `{"ticket_no": int, "status": str}`;action 非法 → 400;ticket_no 不存在 → 404;状态机:resolved 态幂等、csat_pending 态 👍 → resolved、open/processing 态 👎 → csat_pending

- [ ] **Step 1: 失败测试**(autouse 建表 fixture + 造工单)

```python
def test_feedback_unresolved_moves_to_csat_pending():
    # 造 processing 工单 → POST unresolved → 断言 status == "csat_pending"
def test_feedback_resolved_direct():
    # 造 open 工单 → POST resolved → status == "resolved",无 csat_pending
def test_feedback_thumb_up_from_pending():
    # 造 csat_pending 工单 → POST resolved → status == "resolved"(Review Focus 4)
def test_feedback_unknown_ticket_404():
    # ticket_no=99999 → 404(Review Focus 5)
def test_feedback_invalid_action_400():
    # action="meh" → 400
```

- [ ] **Step 2: 跑 RED**
- [ ] **Step 3: 实现**——pydantic `FeedbackAction(action: Literal["resolved","unresolved"])`;路由查 ticket(404 分支)→ 按 action 映射状态 → commit 返回
- [ ] **Step 4: 跑 GREEN**(5 passed)
- [ ] **Step 5: Commit** `feat(ch09): T1 ticket feedback endpoint`

### Task 2: POST /api/csat/survey

**Files:**
- Modify: `app/api/csat.py`(追加路由)
- Test: `tests/test_ch09_api.py`(追加)

**Interfaces:**
- Consumes: CsatSurvey 模型(T0)、T1 的 feedback 端点(测试里先置 csat_pending)
- Produces: `POST /api/csat/survey`,body `{conversation_id: int 必填, ticket_id: int|None, score: int ge=1 le=5, comment: str|None}` → 201 `{"survey_id": int}`;score 越界 → 400;ticket_id 不存在 → 404(不落孤儿行);工单状态回退:csat_pending → processing

- [ ] **Step 1: 失败测试**

```python
def test_survey_creates_row_and_reverts_ticket():
    # 造 csat_pending 工单 → POST survey(score=3) → 断言 csat_surveys 1 行 + ticket 回 processing
def test_survey_score_out_of_range_400():
    # score=0 / score=6 / score="abc" → 400(Review Focus 1,三例)
def test_survey_unknown_ticket_404_no_orphan():
    # ticket_id=99999 → 404,csat_surveys 表 0 行(Review Focus 2)
def test_survey_double_submit_appends_and_idempotent_ticket():
    # 连发两次 → 表 2 行(评价历史保留),工单状态保持 processing(Review Focus 3)
def test_survey_no_ticket_ok():
    # ticket_id=None → 201,无工单回退逻辑
```

- [ ] **Step 2: 跑 RED**
- [ ] **Step 3: 实现**——pydantic `SurveyReq(conversation_id: int, ticket_id: int|None=None, score: int = Field(ge=1, le=5), comment: str|None=None)`;先查 ticket(给出 ticket_id 时,不存在 404)→ 插行 → ticket.status=="csat_pending" 则置 processing → 201
- [ ] **Step 4: 跑 GREEN**(5 passed,累计 10)
- [ ] **Step 5: Commit** `feat(ch09): T2 csat survey endpoint`

### Task 3: 验收 e2e(状态机全链路)

**Files:**
- Create: `tests/test_ch09_e2e.py`

**Interfaces:**
- Consumes: T1 feedback + T2 survey(TestClient 走 HTTP,不直连函数)

- [ ] **Step 1: 失败测试**(对齐 spec §7 验收 1/2/3/5)

```python
def test_acceptance1_thumb_up_resolves():
    # 建 open 工单 → 👍 resolved → tickets 表 status=="resolved",csat_surveys 0 行
def test_acceptance2_thumb_down_pends():
    # 👎 → status=="csat_pending"
def test_acceptance3_survey_closes_loop():
    # 👎 → survey(3星+文字) → csat_surveys 1 行(含 comment)+ 工单回 processing
def test_acceptance5_closed_survey_not_blocking():
    # 👎 置 csat_pending 后不发 survey → 工单保持 csat_pending,后续可继续点 👍 走 resolved
```

- [ ] **Step 2: 跑 RED**
- [ ] **Step 3: 实现**——如实现层有缺口在此修;纯胶水则直接 GREEN
- [ ] **Step 4: 跑 GREEN**(4 passed)
- [ ] **Step 5: Commit** `feat(ch09): T3 acceptance e2e`

### Task 4: 前端反馈接后端 + 追询问卷(Vibe,豁免 TDD)

**Files:**
- Modify: `static/index.html`(addFeedback 函数 569-588 行 + 追询浮层 HTML/CSS)

**Interfaces:**
- Consumes: T1/T2 两个 API

- [ ] **Step 1: 实现**——addFeedback 加 `ticketNo` 参数(chat 侧从工单回复气泡取);👍 → POST feedback resolved;👎 → POST unresolved → 成功后弹追询浮层(1-5 星按钮 + 文字框 + 提交/关闭);提交 → POST survey → 「感谢反馈」;关闭 → 只收浮层;无 ticketNo 的轮次不渲染反馈按钮(Review Focus 5)
- [ ] **Step 2: Commit** `feat(ch09): T4 frontend csat survey modal (vibe)`

### Task 5: 收尾

**Files:**
- Modify: `dev-notes/ch09.md`(追记)、`README.md`(功能演示命令)、`AGENTS.md`(架构边界)

- [ ] **Step 1: 全量回归** `pytest -q` 全绿
- [ ] **Step 2: dev-notes/README/AGENTS 同步** + 手工演示清单
- [ ] **Step 3: Commit** `docs(ch09): T5 sync` → FF 合回 main → push

## Self-Review

**1. Spec coverage:** §5 数据模型→T0;§6.1 survey→T2;§6.2 feedback→T1;§6.3 前端→T4;§7 验收 1/2/3/5→T3、4→T2、6→T5。无缺口。

**2. Step scan:** 每 step 单一动作;测试给名与断言,实现给签名与文件;状态机回退的简化裁定(open→csat_pending→一律回 processing)已在 Global Constraints 声明,不算 TBD。

**3. Type consistency:** `FeedbackAction.action: Literal["resolved","unresolved"]`、`SurveyReq` 字段名与 spec §6.1 JSON 完全一致;`ticket_no` 主键名贯穿 T1/T2/T3。

**4. Review Focus:** 五条全钉(score 越界 T2、ticket 不存在 T2、重复评价 T2、pending 点 👍 T1、无工单会话 T1/T4)。

**5. Proportion:** 计划 ≈ spec 1.5 倍,代码块仅测试断言与签名,无实现转录。
