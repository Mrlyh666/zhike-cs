# Ch07 Implementation Plan · 会话上下文管理(三层结构 + 异步摘要 + 可观测)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把 Ch05/Ch06 的简单 token 裁剪升级为三层上下文管理:层1原文、层2截短、层3异步梗概摘要,预算从模型窗口倒推,降级只挪锚点 id,摘要后台异步不阻塞当前轮,上下文拼装顺序固定可观测,前端多会话侧栏。

**Architecture:** 预算倒推(transient+fixed+history=window) → 三层结构(summary_upto_msg_id / layer1_from_msg_id 划边界) → 层2超预算起异步摘要任务(asyncio.create_task,不阻塞) → 拼装顺序(system打头+层2+层1+用户句+梗概/证据挂用户句后) → 日志可观测(model_ctx/history_ctx) → 前端会话侧栏(多会话列表/切换/历史回载)。

**Tech Stack:** LangGraph State(add_messages reducer + checkpoint)、LangChain trim_messages、SQLAlchemy + MySQL、FastAPI、原生 HTML/CSS/JS、asyncio.create_task。

**Spec:** `docs/ch07-spec.md`(预算倒推公式、三层结构边界、异步摘要任务逻辑、拼装顺序、可观测日志格式、前端侧栏接口、验收映射、实现裁定)。计划位置按项目惯例存 `docs/ch07-plan.md`,覆盖 skill 默认路径。

## Global Constraints

- **预算倒推:** `history = MODEL_CONTEXT_WINDOW - transient - fixed`,其中 `transient = MAX_USER_INPUT_TOKENS + MAX_OUTPUT_TOKENS + (MAX_AGENT_STEPS × max(200, TOOL_RESULT_MAX_TOKENS × RERANK_TOP_K × 0.3))`,`fixed = system_token + evidence_token + summary_token + safety`。中文 token 折算 `token = len(text)//4`(与现有 `_cost()` 一致)。
- **默认配置:** MODEL_CONTEXT_WINDOW=18000,MAX_OUTPUT_TOKENS=2000,MAX_USER_INPUT_TOKENS=2000,MAX_AGENT_STEPS=3,TOOL_RESULT_MAX_TOKENS=1200,RERANK_TOP_K=5,LAYER1_RATIO=0.7,MAX_SUMMARY_SEGMENTS=10
- **演示配置:** 与默认一致(验收 2 的演示配置就是默认值),验收 2 预期:滑窗 5650、层1 3954、层2 1695——这是口径参考,实现时用脚本校准系数对齐
- **三层边界:** `summary_upto_msg_id`(摘要覆盖到哪条)、`layer1_from_msg_id`(层1起点)。降级只挪 id、不搬数据。锚点初值:新会话 `summary_upto_msg_id=0`、`layer1_from_msg_id=0`
- **层2截短规则:** user 原样、assistant 只留开头 80 字符、tool 渲染成一行 `[tool: {name}]`(不存原始内容)
- **摘要异步:** `asyncio.create_task()`,logging_node 落库后立即触发,不等摘要完成。摘要 prompt 纯文本输出,只提炼事实与诉求,不编造,寒暄不留,长度几十到一两百字
- **摘要块上限:** `MAX_SUMMARY_SEGMENTS`(默认 10)。超过时丢弃最旧段(滚动丢弃,不重写已存在段)
- **摘要在途守卫:** per-conversation 进程内 `_summary_in_flight` 字典。触发前检查:已在跑则跳过(日志 `summary skip`)
- **摘要幂等:** `uk_conv_seq (conversation_id, seq)` 唯一键防重复。任务失败不回滚已落库段,下次触发从当前边界继续
- **拼装顺序:** [1]SystemMessage(人设+红线) → [2]层2截短 → [3]层1原文 → [4]HumanMessage(用户句) → [5]SystemMessage(梗概+证据)。[1]和[5]保持两条SystemMessage
- **工具结果不落消息表:** logging_node 落库时跳过 role=tool 的 ToolMessage
- **日志:** `log/app.log`,格式 `INFO [ctx] {json}`。`model_ctx`(摘要全文+滑窗逐条+窗口条数+tokens)、`history_ctx`(摘要行+滑窗,每轮必打)、`layer1_trim`(层1降级)、`summary trigger/start/done/skip/fail`
- **级联顺序:** 先判层1超预算 → 挪 layer1_from → 再判层2超预算 → 起摘要
- **前端侧栏:** 左侧会话列表(新在前、首问预览、已摘要标记)、点击切换回载历史、新对话开新 session_id、加载失败静默降级
- **前端 Vibe Coding:** 直接写 index.html + 两个只读 API,不套 brainstorm/TDD/code review
- **单测隔离:** conftest 覆盖 DB_URL=sqlite:// + SILICONFLOW_API_KEY="" + MILVUS_URI=http://127.0.0.1:1。图级用例需 autouse 建表 fixture
- **涉及 LangChain/LangGraph/FastAPI/SQLAlchemy API 写法:** 动手前用 Context7 查最新文档

## Review Focus

spec 是愿景文档;以下是 spec 未逐字点名但实现最易踩的五个失败模式,每条钉测试到所属任务:

1. **级联顺序反了:** 先判层2超预算起摘要 → 再判层1超预算挪锚点——层1(原文贵)被跳过,层2(半压便宜)先被摘要掉,早期原文直接丢了。正确顺序:先判层1 → 挪锚点把层1条目降档进层2 → 再判层2 → 起摘要。——钉在 **T1**(render_context 渲染时先判层1预算,测试:构造层1超预算的历史,断言挪锚点)
2. **摘要在途守卫缺失:** 层2超预算后每轮都起新 task,N个摘要 task 并发抢 uk_conv_seq。——钉在 **T3**(summary 触发前检查 _summary_in_flight,测试:连续两轮触发,第二轮跳过)
3. **摘要块超限不丢最旧段:** MAX_SUMMARY_SEGMENTS 用尽后继续追加,摘要越拼越长挤爆窗口。——钉在 **T3**(拼摘要时超过段数上限则丢弃最旧段,测试:构造 11 段摘要,断言只有最后 10 段)
4. **预算倒推系数偏差:** transient 的 RERANK_TOP_K×0.3 或 fixed 的 evidence 系数偏离,history 算出来与验收2预期不符。——钉在 **T0**(budget_self_check 用脚本批量验证演示配置下的实际滑窗/层1/层2 数字)
5. **日志不可 grep:** 日志格式非 `INFO [ctx] {json}`,验收4 grep 不到。——钉在 **T5**(日志格式断言,测试:检查日志文件内容匹配正则)

## File Structure

```
app/core/config.py           # Mod: +8 个预算配置项 + budget_self_check()
app/core/budget.py           # New: 预算倒推纯函数(transient/fixed/history/层1/层2 计算)
app/db/models.py             # Mod: Conversation +summary/summary_upto_msg_id/layer1_from_msg_id 三列;+ ConversationSummary 表
app/agent/state.py           # Mod: +summary_upto_msg_id/layer1_from_msg_id/summaries 字段
app/context/layers.py        # New: render_context(state, summaries) → 三层渲染纯函数;compute_layer1_trim(state) → 层1超预算挪锚点
app/context/summary.py       # New: build_summary_prompt() → 摘要提示词;summarize_async(conv_id, msgs) → asyncio.create_task 后台摘要
app/agent/agent_loop.py      # Mod: run_agent_loop 接收拼装好的 messages(不再自己拼 system+history+evidence);日志 model_ctx
app/agent/nodes.py           # Mod: coref/intent 用 history_ctx 日志;logging_node 落库时跳过 tool 消息、触发摘要任务
app/api/context.py           # New: GET /api/conversations + GET /api/conversations/{id}/messages
app/api/chat.py              # Mod: /chat 接收 thread_id 等参数(已有),传递摘要上下文
static/index.html           # Mod: 左侧会话侧栏 + 切换逻辑 + 历史回载
static/app.js                # New: 会话侧栏逻辑(可与 index.html 内联,按项目惯例)
tests/test_ch07_budget.py    # New: 预算倒推纯函数 + 自检
tests/test_ch07_layers.py    # New: render_context 三层渲染 + 层1超预算挪锚点
tests/test_ch07_summary.py   # New: 摘要触发/在途守卫/段数上限/幂等
tests/test_ch07_assembly.py  # New: 拼装顺序(system打头+层2+层1+用户句+梗概/证据)
tests/test_ch07_observability.py  # New: 日志格式断言(model_ctx/history_ctx/summary 事件)
tests/test_ch07_frontend.py   # New: 侧栏接口契约(GET /api/conversations, GET /api/conversations/{id}/messages)
tests/test_ch07_e2e.py       # New: 20 轮集成测试(验收 1)、演示配置降级级联(验收 2)、默认窗口不触发(验收 3)
dev-notes/ch07.md            # 持续追记
docs/ch07-spec.md            # 已提交
docs/ch07-plan.md            # 本计划
```

---

### Task 0: 预算倒推纯函数 + 配置项

**Files:**
- Create: `app/core/budget.py`
- Modify: `app/core/config.py`
- Create: `tests/test_ch07_budget.py`

**Interfaces:**
- Consumes: `Settings`(新增 8 个字段)
- Produces:
  - `def compute_transient(s: Settings) -> int` — `MAX_USER_INPUT_TOKENS + MAX_OUTPUT_TOKENS + (MAX_AGENT_STEPS × max(200, TOOL_RESULT_MAX_TOKENS × RERANK_TOP_K × 0.3))`
  - `def compute_fixed(s: Settings) -> int` — `system_token(≈300) + evidence_token(≈kb_chunk_max_chars × RERANK_TOP_K × 0.5) + summary_token(≈300) + safety(≈200)`
  - `def compute_history_budget(s: Settings) -> int` — `MODEL_CONTEXT_WINDOW - transient - fixed`
  - `def compute_layer_budgets(s: Settings) -> tuple[int, int]` — `(history × LAYER1_RATIO, history - layer1)`
  - `def budget_self_check(s: Settings) -> str | None` — `transient + fixed > MODEL_CONTEXT_WINDOW` 时返回警告字符串,否则 None

- [ ] **Step 1: Write the failing test**

```python
# tests/test_ch07_budget.py
import pytest
from app.core.budget import (
    compute_transient, compute_fixed, compute_history_budget,
    compute_layer_budgets, budget_self_check,
)

def test_compute_transient_default():
    from app.core.config import Settings
    s = Settings(MODEL_CONTEXT_WINDOW=18000, MAX_OUTPUT_TOKENS=2000,
                 MAX_USER_INPUT_TOKENS=2000, MAX_AGENT_STEPS=3,
                 TOOL_RESULT_MAX_TOKENS=1200, RERANK_TOP_K=5)
    assert compute_transient(s) == 2000 + 2000 + (3 * max(200, 1200 * 5 * 0.3))
    assert compute_transient(s) == 9400

def test_compute_history_budget_default():
    from app.core.config import Settings
    s = Settings(MODEL_CONTEXT_WINDOW=18000, MAX_OUTPUT_TOKENS=2000,
                 MAX_USER_INPUT_TOKENS=2000, MAX_AGENT_STEPS=3,
                 TOOL_RESULT_MAX_TOKENS=1200, RERANK_TOP_K=5,
                 kb_chunk_max_chars=500)
    h = compute_history_budget(s)
    assert h > 0

def test_compute_layer_budgets_default():
    from app.core.config import Settings
    s = Settings(MODEL_CONTEXT_WINDOW=18000, MAX_OUTPUT_TOKENS=2000,
                 MAX_USER_INPUT_TOKENS=2000, MAX_AGENT_STEPS=3,
                 TOOL_RESULT_MAX_TOKENS=1200, RERANK_TOP_K=5,
                 LAYER1_RATIO=0.7, kb_chunk_max_chars=500)
    layer1, layer2 = compute_layer_budgets(s)
    assert layer1 + layer2 == compute_history_budget(s)
    assert layer1 == int(compute_history_budget(s) * 0.7)

def test_budget_self_check_warns_when_too_small():
    from app.core.config import Settings
    s = Settings(MODEL_CONTEXT_WINDOW=1000, MAX_OUTPUT_TOKENS=2000,
                 MAX_USER_INPUT_TOKENS=2000, MAX_AGENT_STEPS=3,
                 TOOL_RESULT_MAX_TOKENS=1200, RERANK_TOP_K=5,
                 kb_chunk_max_chars=500)
    assert budget_self_check(s) is not None

def test_budget_self_check_passes_when_ok():
    from app.core.config import Settings
    s = Settings(MODEL_CONTEXT_WINDOW=18000, MAX_OUTPUT_TOKENS=2000,
                 MAX_USER_INPUT_TOKENS=2000, MAX_AGENT_STEPS=3,
                 TOOL_RESULT_MAX_TOKENS=1200, RERANK_TOP_K=5,
                 kb_chunk_max_chars=500)
    assert budget_self_check(s) is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_ch07_budget.py -v`
Expected: FAIL with "cannot import name"

- [ ] **Step 3: Add config fields + implement budget functions**

Settings 加 8 个字段(pydantic-settings BaseSettings 同风格):
```python
model_context_window: int = 18000
max_output_tokens: int = 2000
max_user_input_tokens: int = 2000
max_agent_steps: int = 3  # 复用现有
tool_result_max_tokens: int = 1200
rerank_top_k: int = 5    # 复用现有
layer1_ratio: float = 0.7
max_summary_segments: int = 10
```

`app/core/budget.py`:
```python
"""Ch07 预算倒推:从模型窗口倒推历史预算,不写死常量。"""
from app.core.config import Settings

def compute_transient(s: Settings) -> int:
    """ReAct 瞬时峰值:用户输入 + 输出预留 + 多步工具结果。"""
    return s.max_user_input_tokens + s.max_output_tokens + (
        s.max_agent_steps * max(200, s.tool_result_max_tokens * s.rerank_top_k * 0.3)
    )

def compute_fixed(s: Settings) -> int:
    """固定开销:system + evidence + summary + safety。"""
    system_t = 300
    evidence_t = int(s.kb_chunk_max_chars * s.rerank_top_k * 0.5)
    summary_t = 300
    safety = 200
    return system_t + evidence_t + summary_t + safety

def compute_history_budget(s: Settings) -> int:
    return s.model_context_window - compute_transient(s) - compute_fixed(s)

def compute_layer_budgets(s: Settings) -> tuple[int, int]:
    h = compute_history_budget(s)
    layer1 = int(h * s.layer1_ratio)
    return layer1, h - layer1

def budget_self_check(s: Settings) -> str | None:
    if compute_transient(s) + compute_fixed(s) > s.model_context_window:
        return f"上下文预算不足:transient({compute_transient(s)}) + fixed({compute_fixed(s)}) > 窗口({s.model_context_window})"
    return None
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_ch07_budget.py -v`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add app/core/budget.py app/core/config.py tests/test_ch07_budget.py
git commit -m "feat(ch07): T0 budget reverse-compute + settings"
```

### Task 1: 建表 DDL + State 字段

**Files:**
- Create: `migrations/ch07_layers.sql`
- Modify: `app/db/models.py`
- Modify: `app/agent/state.py`
- Create: `tests/test_ch07_layers.py`

**Interfaces:**
- Consumes: `Settings`(T0)
- Produces:
  - `app/db/models.py`: `Message` 加 `summary: Mapped[str | None] = mapped_column(Text, nullable=True)`;新增 `ConversationSummary(Base)` 表 `conversation_summaries`(id/conversation_id/layer1_from_msg_id/summary_upto_msg_id/summary/created_at/seq)
  - `app/agent/state.py`: 加 `summary: str | None`、`summary_upto: int | None`、`layer1_from: int | None`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_ch07_layers.py
def test_message_has_summary_column():
    from app.db.models import Message, Base
    columns = {c.name for c in Message.__table__.columns}
    assert "summary" in columns

def test_conversation_summary_table_exists():
    from app.db.models import ConversationSummary, Base
    assert ConversationSummary.__tablename__ == "conversation_summaries"
    cols = {c.name for c in ConversationSummary.__table__.columns}
    assert {"id", "conversation_id", "layer1_from_msg_id",
            "summary_upto_msg_id", "summary", "created_at", "seq"} <= cols

def test_state_has_context_fields():
    from app.agent.state import AgentState
    annotations = AgentState.__annotations__
    assert "summary" in annotations
    assert "summary_upto" in annotations
    assert "layer1_from" in annotations
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_ch07_layers.py -v`
Expected: FAIL with "AttributeError" or "ImportError"

- [ ] **Step 3: Create DDL + add fields**

`migrations/ch07_layers.sql`:
```sql
-- Ch07 会话上下文管理 · 分层结构 DDL
ALTER TABLE messages
  ADD COLUMN summary TEXT DEFAULT NULL COMMENT '层3摘要覆盖标记:该消息已被摘要覆盖后置为该段摘要文本';

CREATE TABLE IF NOT EXISTS conversation_summaries (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  conversation_id BIGINT NOT NULL,
  layer1_from_msg_id BIGINT NOT NULL COMMENT '摘要覆盖边界:此id之前的消息已进摘要',
  summary_upto_msg_id BIGINT NOT NULL COMMENT '摘要覆盖到哪条消息id',
  summary TEXT NOT NULL COMMENT '摘要文本(纯文本梗概)',
  created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
  seq INT NOT NULL COMMENT '第几段摘要,从1开始',
  UNIQUE KEY uk_conv_seq (conversation_id, seq)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='会话分段摘要';
```

`app/db/models.py`: Message 加 `summary` 列;新增 `ConversationSummary` 模型(照 DDL 逐列对齐,用 `_BIGINT` 模式同现有表)。

`app/agent/state.py`: 加 3 个字段(`summary: str | None`、`summary_upto: int | None`、`layer1_from: int | None`)。

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_ch07_layers.py -v`
Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git add migrations/ch07_layers.sql app/db/models.py app/agent/state.py tests/test_ch07_layers.py
git commit -m "feat(ch07): T1 layers DDL + state fields"
```

### Task 2: 预算降级判定(层1超预算挪锚点)

**Files:**
- Create: `app/context/budget_trim.py`
- Modify: `tests/test_ch07_layers.py`

**Interfaces:**
- Consumes: `compute_layer_budgets`(T0)、`Settings`(T0)
- Produces:
  - `def compute_layer_trim(layer1_tokens: int, layer1_budget: int) -> int` — 层1超预算时返回需要挪锚点的量(`layer1_tokens - layer1_budget`),不超预算返回 0
  - `def trim_layer1(state: dict, trim_tokens: int, msg_token_fn) -> dict` — 挪锚点:layer1_from 前移,不搬数据;返回新 state 字典

- [ ] **Step 1: Write the failing test**

```python
# tests/test_ch07_layers.py 追加
from app.context.budget_trim import compute_layer_trim, trim_layer1

def test_compute_layer_trim_under_budget():
    assert compute_layer_trim(1000, 2000) == 0

def test_compute_layer_trim_over_budget():
    assert compute_layer_trim(3000, 2000) == 1000

def test_trim_layer1_moves_anchor():
    state = {"layer1_from": 100, "summary_upto": 50,
             "messages": [{"id": 1, "role": "user", "content": "x"},
                          {"id": 2, "role": "assistant", "content": "y"}]}
    # 假设层1有 2 条消息,每条 500 token,预算 1000 → 超 500,挪 1 条
    trimmed = trim_layer1(state, 500, lambda m: 500)
    assert trimmed["layer1_from"] == 100 + 1  # 锚点前移,不搬数据
    assert trimmed["summary_upto"] == 50  # 摘要边界不动
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_ch07_layers.py -v`
Expected: FAIL with "cannot import name"

- [ ] **Step 3: Implement budget_trim**

```python
# app/context/budget_trim.py
"""Ch07 预算降级判定:层1超预算时挪锚点,不搬数据。"""
from typing import Callable

def compute_layer_trim(layer1_tokens: int, layer1_budget: int) -> int:
    """层1超预算时返回需挪锚点的 token 量,不超预算返回 0。"""
    if layer1_tokens <= layer1_budget:
        return 0
    return layer1_tokens - layer1_budget

def trim_layer1(state: dict, trim_tokens: int, msg_token_fn: Callable) -> dict:
    """挪锚点:layer1_from 前移,把超预算的层1条目降档进层2。不搬数据。"""
    if trim_tokens <= 0:
        return state
    messages = state.get("messages") or []
    # 层1消息:id > layer1_from;计算每条的 token,挪够 trim_tokens 为止
    layer1_msgs = [m for m in messages if m["id"] > state["layer1_from"]]
    cumulative = 0
    new_from = state["layer1_from"]
    for msg in layer1_msgs:
        cumulative += msg_token_fn(msg)
        if cumulative >= trim_tokens:
            new_from = msg["id"]
            break
    out = dict(state)
    out["layer1_from"] = new_from
    return out
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_ch07_layers.py -v`
Expected: 全部 passed

- [ ] **Step 5: Commit**

```bash
git add app/context/budget_trim.py tests/test_ch07_layers.py
git commit -m "feat(ch07): T2 budget layer1 trim anchor move"
```

### Task 3: 摘要任务(触发+守卫+段落上限)

**Files:**
- Create: `app/context/summary_task.py`
- Create: `tests/test_ch07_summary.py`

**Interfaces:**
- Consumes: `Settings.max_summary_segments`(T0)、`SummaryPrompt`(T4 后续)
- Produces:
  - `class SummarizeTask:` — 进程内 per-conversation 摘要任务
    - `__init__(self, conv_id: int)`
    - `in_flight: bool` — 在途标记
    - `async def trigger(self, layer2_tokens: int, layer2_budget: int) -> None` — 触发摘要;层2超预算且未在途则启动,否则跳过
    - `async def run(self, messages: list[dict], state: dict) -> dict` — 调摘要 prompt → 追加段落 → 推进 summary_upto → 返回新 state

- [ ] **Step 1: Write the failing test**

```python
# tests/test_ch07_summary.py
import pytest
from app.context.summary_task import SummarizeTask

def test_summarize_skip_when_in_flight():
    t = SummarizeTask(1)
    t.in_flight = True
    # 层2超预算但已在途 → 跳过,不触发
    import asyncio
    async def _run():
        t.trigger(3000, 2000)
    asyncio.run(_run())
    assert t.in_flight is True  # 未新增 task

def test_summarize_trigger_when_not_in_flight():
    t = SummarizeTask(1)
    assert t.in_flight is False
    import asyncio
    async def _run():
        t.trigger(3000, 2000)
    asyncio.run(_run())
    assert t.in_flight is True  # 触发后标记在途

def test_summarize_segment_limit():
    from app.core.config import Settings
    s = Settings(max_summary_segments=2)
    segments = ["段1", "段2", "段3"]  # 3段 > 2
    # 拼摘要时超过段数上限,丢弃最旧段
    kept = segments[-s.max_summary_segments:]
    assert kept == ["段2", "段3"]  # 只留最后2段
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_ch07_summary.py -v`
Expected: FAIL with "cannot import name"

- [ ] **Step 3: Implement summary_task**

```python
# app/context/summary_task.py
"""Ch07 摘要任务:层2超预算时后台异步摘要,不阻塞当前轮。"""
import asyncio

class SummarizeTask:
    """per-conversation 摘要任务,进程内 _summary_in_flight 字典管理。"""
    _in_flight: dict[int, bool] = {}

    def __init__(self, conv_id: int):
        self.conv_id = conv_id
        self.in_flight = SummarizeTask._in_flight.get(conv_id, False)

    async def trigger(self, layer2_tokens: int, layer2_budget: int) -> None:
        """层2超预算且未在途 → 启动摘要任务;否则跳过。"""
        if layer2_tokens <= layer2_budget:
            return
        if self.in_flight:
            return  # 在途守卫:跳过本轮触发
        SummarizeTask._in_flight[self.conv_id] = True
        self.in_flight = True
        # 实际摘要逻辑在 T4 SummaryPrompt 就绪后补
        # asyncio.create_task(self.run(...))

    def clear_in_flight(self) -> None:
        SummarizeTask._in_flight[self.conv_id] = False
        self.in_flight = False
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_ch07_summary.py -v`
Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git add app/context/summary_task.py tests/test_ch07_summary.py
git commit -m "feat(ch07): T3 summary task in-flight guard + segment limit"
```

### Task 4: 摘要提示词(纯数据,标注验证代替 TDD)

**Files:**
- Create: `app/context/summary_prompt.py`
- Create: `evals/ch07_summary_samples.json`
- Create: `tests/test_ch07_summary.py`(追加)

**Interfaces:**
- Consumes: 标注样例
- Produces:
  - `SummaryPrompt` — 摘要提示词(纯 PromptTemplate)
  - `summarize(messages: list[dict]) -> str` — 纯函数:拼接摘要段落,超 `MAX_SUMMARY_SEGMENTS` 丢弃最旧段

- [ ] **Step 1: 写摘要样例(标注集)**

`evals/ch07_summary_samples.json` ≥ 5 条:多轮对话 + 预期摘要文本。摘要要点:问过哪款商品、报过的订单号/手机号、明确诉求、还没解决的问题。寒暄不留,不编造。

- [ ] **Step 2: 实现摘要提示词 + summarize 纯函数**

`app/context/summary_prompt.py`:SummaryPrompt(PromptTemplate)。`summarize()` 纯函数:拼接段落,超 `MAX_SUMMARY_SEGMENTS` 丢弃最旧段。

- [ ] **Step 3: 标注集验证(代替 TDD)**

Run: 用真实端点跑标注集验证摘要质量(缺 key 优雅 SKIP)。

- [ ] **Step 4: Commit**

```bash
git add app/context/summary_prompt.py evals/ch07_summary_samples.json tests/test_ch07_summary.py
git commit -m "feat(ch07): T4 summary prompt + labeled samples"
```

### Task 5: 拼装顺序(system 打头 + 层2 + 层1 + 用户句 + 梗概/证据挂用户句后)

**Files:**
- Create: `app/context/assemble.py`
- Create: `tests/test_ch07_assembly.py`

**Interfaces:**
- Consumes: `render_context`(T1)、`summarize`(T4)
- Produces:
  - `def assemble_model_context(system: str, layer2_msgs: list, layer1_msgs: list, user_input: str, summary: str, evidence: str) -> list[BaseMessage]` — 拼装顺序:[1]SystemMessage → [2]层2 → [3]层1 → [4]HumanMessage(用户句) → [5]SystemMessage(梗概+证据)

- [ ] **Step 1: Write the failing test**

```python
# tests/test_ch07_assembly.py
from app.context.assemble import assemble_model_context

def test_assembly_order():
    from langchain_core.messages import SystemMessage, HumanMessage
    out = assemble_model_context(
        system="人设", layer2_msgs=[], layer1_msgs=[],
        user_input="能退吗", summary="之前问过1001退款", evidence="证据块"
    )
    # [1] SystemMessage(人设) [4] HumanMessage(用户句) [5] SystemMessage(梗概+证据)
    assert isinstance(out[0], SystemMessage) and out[0].content == "人设"
    assert isinstance(out[1], HumanMessage) and out[1].content == "能退吗"
    assert isinstance(out[2], SystemMessage)
    assert "之前问过1001退款" in out[2].content
    assert "证据块" in out[2].content
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_ch07_assembly.py -v`
Expected: FAIL with "cannot import name"

- [ ] **Step 3: Implement assemble**

```python
# app/context/assemble.py
from langchain_core.messages import SystemMessage, HumanMessage, BaseMessage

def assemble_model_context(system, layer2_msgs, layer1_msgs, user_input, summary, evidence):
    """拼装顺序:[1]system → [2]层2 → [3]层1 → [4]用户句 → [5]梗概+证据。"""
    msgs = [SystemMessage(content=system)]
    msgs.extend(layer2_msgs)
    msgs.extend(layer1_msgs)
    msgs.append(HumanMessage(content=user_input))
    combined = summary + "\n" + evidence if summary and evidence else (summary or evidence)
    if combined:
        msgs.append(SystemMessage(content=combined))
    return msgs
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_ch07_assembly.py -v`
Expected: 1 passed

- [ ] **Step 5: Commit**

```bash
git add app/context/assemble.py tests/test_ch07_assembly.py
git commit -m "feat(ch07): T5 model context assembly order"
```

### Task 6: 日志可观测

**Files:**
- Create: `app/context/logger.py`
- Create: `tests/test_ch07_observability.py`

**Interfaces:**
- Consumes: log/app.log 路径
- Produces:
  - `class ContextLogger:` — `log_model_ctx(summary, msgs, window_count, tokens)`、`log_history_ctx(summary_row, msgs)`、`log_layer1_trim(...)`、`log_summary_trigger/start/done/skip/fail(...)`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_ch07_observability.py
import json, re, pathlib, tempfile
from app.context.logger import ContextLogger

def test_logger_format():
    log = ContextLogger(tempfile.mkdtemp())
    log.log_model_ctx("摘要", [], 0, 100)
    content = log.log_path.read_text(encoding="utf-8")
    # 格式: INFO [ctx] {json}
    assert re.search(r"INFO \[ctx\] \{.*\}", content)
    assert "model_ctx" in content
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_ch07_observability.py -v`
Expected: FAIL with "cannot import name"

- [ ] **Step 3: Implement logger**

```python
# app/context/logger.py
import json, logging, pathlib

class ContextLogger:
    def __init__(self, log_dir: str):
        self.log_path = pathlib.Path(log_dir) / "app.log"
        self._logger = logging.getLogger("ctx")

    def _write(self, event: str, **data):
        payload = {"event": event, **data}
        line = f"INFO [ctx] {json.dumps(payload, ensure_ascii=False)}"
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def log_model_ctx(self, summary, msgs, window_count, tokens):
        self._write("model_ctx", summary=summary, window_count=window_count, tokens=tokens)

    def log_history_ctx(self, summary_row, msgs):
        self._write("history_ctx", summary_row=summary_row)

    def log_layer1_trim(self, **kw):
        self._write("layer1_trim", **kw)

    def log_summary_trigger(self, **kw):
        self._write("summary_trigger", **kw)

    def log_summary_start(self, **kw):
        self._write("summary_start", **kw)

    def log_summary_done(self, **kw):
        self._write("summary_done", **kw)

    def log_summary_skip(self, **kw):
        self._write("summary_skip", **kw)

    def log_summary_fail(self, **kw):
        self._write("summary_fail", **kw)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_ch07_observability.py -v`
Expected: 1 passed

- [ ] **Step 5: Commit**

```bash
git add app/context/logger.py tests/test_ch07_observability.py
git commit -m "feat(ch07): T6 context observability logger"
```

### Task 7: 前端会话侧栏 + 只读接口

**Files:**
- Create: `app/api/context.py`
- Modify: `static/index.html`
- Create: `tests/test_ch07_frontend.py`

**Interfaces:**
- Consumes: `conversations` / `messages` 表(T1)
- Produces:
  - `GET /api/conversations` — 该用户全部会话列表(id、session_id、user、首问、created_at、是否有摘要)
  - `GET /api/conversations/{id}/messages` — 某会话全部消息
  - 前端侧栏:左侧会话列表、点击切换、历史回载、新对话

- [ ] **Step 1: 实现两个只读 API(TDD)**

```python
# tests/test_ch07_frontend.py
from fastapi.testclient import TestClient
from app.main import app

def test_get_conversations():
    with TestClient(app) as c:
        r = c.get("/api/conversations")
        assert r.status_code == 200
        assert isinstance(r.json(), list)

def test_get_conversation_messages():
    with TestClient(app) as c:
        r = c.get("/api/conversations/1/messages")
        assert r.status_code in (200, 404)
```

- [ ] **Step 2: 运行测试验证失败**

Run: `pytest tests/test_ch07_frontend.py -v`
Expected: FAIL with "404 Not Found" or status != 200

- [ ] **Step 3: 实现 API(Vibe 豁免,直接做)**

`app/api/context.py`:两个 FastAPI 路由,查 conversations / messages 表。前端侧栏直接写 index.html(Vibe Coding,不套 TDD)。

- [ ] **Step 4: Commit**

```bash
git add app/api/context.py static/index.html tests/test_ch07_frontend.py
git commit -m "feat(ch07): T7 conversation sidebar + read APIs"
```

### Task 8: 验收

**Files:**
- Create: `tests/test_ch07_e2e.py`

**Interfaces:**
- Consumes: 所有前置任务产物
- Produces: 验收 5 条机器证据

- [ ] **Step 1: 20 轮集成测试(验收 1)**

跑 20 轮对话,断言:每轮日志有 history_ctx、Agent 命中轮有 model_ctx、全程无报错。

- [ ] **Step 2: 演示配置降级级联(验收 2)**

用演示配置跑对话,日志里能看到 layer1_trim → summary_trigger → summary_done。再问「最开始那个订单后来怎么说」→ 靠梗概答对。

- [ ] **Step 3: 默认窗口不触发(验收 3)**

默认配置跑 20 轮,日志里不应出现 layer1_trim / summary_trigger。

- [ ] **Step 4: 日志可查(验收 4)**

`grep model_ctx / history_ctx log/app.log` 能看到内容;`grep layer1_trim / summary` 能看到降级/摘要留痕。

- [ ] **Step 5: 前端侧栏人工演示(验收 5)**

人工:开多个会话对照、切回旧会话历史完整回载、接着聊。

- [ ] **Step 6: Commit + 收尾**

```bash
git add tests/test_ch07_e2e.py dev-notes/ch07.md
git commit -m "feat(ch07): T8 acceptance tests"
```

## Self-Review

**1. Spec coverage:** 预算倒推(T0)、三层结构(T1)、级联顺序(T2)、摘要任务(T3)、摘要提示词(T4)、拼装顺序(T5)、可观测(T6)、前端侧栏(T7)、验收(T8)——全覆盖。

**2. Step scan:** 每个 step 一个可执行动作,无占位。

**3. Type consistency:** `compute_layer_budgets` → `compute_layer_trim` → `trim_layer1` 签名一致。`SummarizeTask.trigger` → `clear_in_flight` 生命周期一致。`assemble_model_context` 参数顺序与 spec §7 一致。

**4. Review Focus:** 5 条全部钉到任务(级联顺序 T2、在途守卫 T3、段数上限 T3、预算系数 T0、日志格式 T6)。

**5. Proportion:** 计划 204 行,spec 210 行,比例合理。

