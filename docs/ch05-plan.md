# Ch05 Implementation Plan · Workflow 确定性编排 + 主力 Agent 节点

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 用 LangGraph 七节点 Workflow 替换 /chat 两枪管线：分流写死、知识类强制 RAG+事前闸、主力 Agent 节点内 ReAct 子循环、State+checkpointer 持久化、转人工/建工单前端自选。

**Architecture:** 直线七节点图（coref→intent→route→[retrieval→gate]|agent→logging）+ 条件边；主力 Agent 是图上一个节点、内部 while 子循环（拍板 ①）；trace 各节点缓冲进 State、logging 统一落库；图全程异步接口（checkpointer 为 AsyncSqliteSaver，只支持 async——已烟测确认）。

**Tech Stack:** LangGraph 1.2.0 + langgraph-checkpoint-sqlite 3.1.3（已装）、FastAPI、SQLAlchemy、langchain-openai、原生 HTML/CSS/JS。

**Spec:** `docs/ch05-spec.md`（拍板 ①–⑤ + controller 裁定 C1–C16）。计划位置按项目惯例（AGENTS.md 文档分工）存 `docs/ch05-plan.md`，覆盖 skill 默认路径。

## Global Constraints

- **工具箱只读**:agent 节点只绑 `TOOLS`(query_order/query_product/query_logistics/query_faq),**不绑 create_ticket**(C9——建单只存在于 /tickets 端点,Agent 无法自行建单)
- **分流写死在代码**:七类意图→四出口路由表(spec §5.3),条件边纯代码
- **单测隔离**(conftest 已设):DB_URL=sqlite://、SILICONFLOW_API_KEY=""、MILVUS_URI=http://127.0.0.1:1——单测永不触真实外部服务;需要"已配置"场景的用例显式覆盖
- **get_llm() 每次现读 Settings()**,不做模块级缓存(AGENTS.md 约定);intent 节点与 agent 节点共用同一入口(C11),单测桩按调用次序出预设响应
- **帧协议**:content / tool / citations / handoff / error / [DONE];**refuse 帧砍掉**(C12);弱证据路径不发 citations(C13)、附 handoff(C15);标记文本保留在回答原文里(C14)
- **checkpointer 只支持 async**:图调用一律 `ainvoke`/`astream`(AsyncSqliteSaver 对 sync invoke 抛 InvalidStateError,已烟测)
- **断连语义**:agent 子循环中间消息只存局部变量、不写 State;logging 节点才 append 进 messages(C6)
- **trace 单一路径**:各节点只缓冲进 State.trace(Annotated[add]),logging 节点统一 flush 落库;trace 落库 fail-silent(C7)
- **State 输入**:invoke 输入 `{raw_message, conversation_id}`;conversation_id 由 chat.py 前置调 ensure_conversation 注入(C8);thread_id = session_id
- **弱证据入池**:gate 拦截时 `add_low_confidence_question` 入池(reason 固定"证据不足")
- **回归口径**:Ch04 的 200 个用例只砍 refuse 相关(C12:judge_usefulness 删除、test_chat_qc 删 3 个用例),其余全部保留
- **无鉴权/无新业务工具**:本章不新写业务工具,复用 Ch02 五件套 + Ch03/Ch04 检索器

## Review Focus

spec 是愿景文档;以下是 spec 未逐字点名但实现最易踩的五个失败模式,每条钉测试到所属任务:

1. **思考模型推理 chunk content 为空**:agent 子循环每 chunk 必须跳过空 content 再推送(Ch01 教训;2026-10-28 翻车)——钉在 **T5**(FakeLLM 桩含空 content chunk,断言流式聚合跳过空串)
2. **tool_call_chunks 碎片聚合**:流式 tool_calls 分散在多 chunk,必须 AIMessageChunk 相加重组后再执行(Ch02 教训)——钉在 **T5**(复用 `_normalize_tool_calls` 的分片桩)
3. **intent JSON 被 markdown 包裹**:```json 代码块/夹带解释文字时解析容错(剥离包裹+取首个 {...} 片段),畸形→None→fallback——钉在 **T3**(T3 解析函数单测含三种畸形样例)
4. **gate 与 citations 帧一致性**:证据够→agent 路径发 citations;证据弱→兜底话术+handoff、**不发** citations——钉在 **T4**(两条出口各一用例断言帧序列)
5. **DB 故障不硬 500**:ensure_conversation/trace 落库 fail-silent,对话照常流式——钉在 **T6**(坏引擎桩,沿用 test_db_unavailable_degrades 桩法)

## File Structure

```
app/agent/__init__.py          # 空
app/agent/naive_loop.py        # T0 教学物:裸循环(不进主链路)
app/agent/state.py             # AgentState(T2)
app/agent/nodes.py             # 七节点实现(T2 骨架、T3/T4/T5 充实)
app/agent/workflow.py          # build_workflow(checkpointer) → compiled graph(T2)
app/agent/agent_loop.py        # 主力 Agent ReAct 子循环核心(T5)
app/prompts/intent.py          # 意图识别 Prompt(T3)
app/db/models.py               # + ConversationTrace(T1)
app/api/chat.py                # /chat 改图管线 + /tickets 端点(T6/T7)
app/main.py                    # lifespan 管理 checkpointer(T6)
static/index.html              # 双按钮+确认交互(T7)
evals/ch05_intent_samples.json    # 意图标注样例(T3)
evals/run_ch05_intent_eval.py     # 意图评估脚本(T3)
tests/test_naive_loop.py           # T0
tests/test_ch05_workflow.py       # T2(图骨架)
tests/test_ch05_intent.py          # T3
tests/test_ch05_gate.py            # T4
tests/test_ch05_agent.py           # T5
tests/test_chat.py                  # 迁移(T6,5 用例按新桩法改写)
tests/test_chat_tools.py           # 迁移(T6,6+4 用例按图管线语义改写)
tests/test_chat_qc.py              # 迁移(T6,删 3 留 7)
tests/test_tickets.py              # 新建(T7,/tickets 端点)
```

---

### Task 0: 祛魅热身 — 裸 Agent 循环(教学物)

**Files:**
- Create: `app/agent/naive_loop.py`、`app/agent/__init__.py`
- Test: `tests/test_naive_loop.py`

**Interfaces:**
- Consumes: Ch02 工具(query_order 等,经 run_tool 防护)
- Produces: `async def naive_agent_loop(llm, tools, messages, max_steps=5) -> tuple[str, list[dict]]` —— 内部 while 循环:调 LLM、有 tool_calls 就执行并把 ToolMessage 喂回去、没有就收敛返回 (最终文本, 步骤列表)。教学物,不进主链路(C4),但 T5 的 agent_loop.py 与它同构(后者流式 emit)

- [ ] **Step 1: Write the failing test**

```python
# tests/test_naive_loop.py
import json
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage


class FakeChat:
    """第一次调用带 tool_calls,第二次返回文本。"""
    def bind_tools(self, tools, **kw):
        return self
    async def ainvoke(self, messages, **kw):
        if len(messages) == 2:  # 仅 system+user,还没喂过工具结果
            return AIMessage(content="", tool_calls=[{"name": "query_order", "args": {"order_id": "1001"}, "id": "c1"}])
        return AIMessage(content="订单已发货")


async def test_naive_loop_converges_after_one_tool():
    from app.agent.naive_loop import naive_agent_loop
    from app.tools.ecommerce import query_order
    msgs = [HumanMessage("订单1001到哪了")]
    text, steps = await naive_agent_loop(FakeChat(), [query_order], msgs)
    assert text == "订单已发货"
    assert steps == [{"name": "query_order", "args": {"order_id": "1001"}}]
    # 工具结果确实喂回去了:FakeChat 第二次调用看到 ToolMessage
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_naive_loop.py -v`
Expected: FAIL with "ModuleNotFoundError: No module named 'app.agent'"

- [ ] **Step 3: Implement `naive_agent_loop` in `app/agent/naive_loop.py`**

循环骨架(签名与测试已钉,实现者写体;要点:`ainvoke` 后检查 `resp.tool_calls`,空即收敛;执行用 asyncio.wait_for 包一层超时;tool_calls 参数结构 `{"name","args","id"}` 原样透传给 run_tool;ToolMessage 的 tool_call_id 用 resp 里聚合出的 id):

```python
async def naive_agent_loop(llm, tools, messages, max_steps=5) -> tuple[str, list[dict]]:
    ...  # while steps < max_steps: resp = await llm.ainvoke(messages); 无 tool_calls → return;
    #      执行工具 → messages.append(AIMessage(tool_calls)) + ToolMessage;收敛 return
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_naive_loop.py -v`
Expected: PASS(1 passed)

- [ ] **Step 5: Commit**

```bash
git add app/agent/naive_loop.py tests/test_naive_loop.py
git commit -m "feat(ch05): T0 naive agent loop (teaching artifact)"
```

---

### Task 1: checkpointer 依赖 + trace 表 + Agent 配置

**Files:**
- Modify: `requirements.txt`(+langgraph-checkpoint-sqlite==3.1.3)
- Modify: `app/core/config.py`(+3 字段)
- Modify: `app/db/models.py`(+ConversationTrace)
- Test: `tests/test_db.py`(追加 trace 表用例)

**Interfaces:**
- Consumes: 无(首任务)
- Produces:
  - `ConversationTrace` ORM 模型(表 conversation_traces:id/conversation_id(Null)/node/payload/duration_ms/created_at;照 models.py 现有 Mapped/mapped_column 风格)
  - `Settings.max_agent_steps: int = 5`、`Settings.max_agent_output_tokens: int = 800`(.env 可调,默认值固定)
  - `async def ainmemory() -> InMemorySaver` 约定——不,checkpointer 注入方式:T2 的 build_workflow 收 checkpointer 参数,生产传 AsyncSqliteSaver(lifespan 管),测试传 InMemorySaver

- [ ] **Step 1: Write the failing test**

```python
# tests/test_db.py 末尾追加
def test_conversation_trace_model_roundtrip():
    from app.db.models import Base, ConversationTrace
    from app.db.session import SessionLocal, get_engine
    Base.metadata.create_all(get_engine())
    with SessionLocal() as s:
        s.add(ConversationTrace(node="retrieval", payload='{"hits": 3}', duration_ms=42))
        s.commit()
        row = s.query(ConversationTrace).one()
        assert row.node == "retrieval" and row.payload == '{"hits": 3}'
        assert row.conversation_id is None  # 匿名会话写 NULL(C8)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_db.py::test_conversation_trace_model_roundtrip -v`
Expected: FAIL with 找不到 ConversationTrace

- [ ] **Step 3: Implement**

- `requirements.txt` 加一行 `langgraph-checkpoint-sqlite==3.1.3`(已装,烟测过:AsyncSqliteSaver.from_conn_string 是 async context manager,`.setup()` 建表)
- `app/core/config.py` 的 Settings 加:`max_agent_steps: int = 5`、`max_agent_output_tokens: int = 800`(放 ch04 增量块后,注释标 ch05)
- `app/db/models.py` 加 ConversationTrace(spec §9.1 DDL 翻译;created_at 用 server_default=func.now(),照现有风格)

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_db.py -v`
Expected: PASS(含既有用例,不回归)

- [ ] **Step 5: Commit**

```bash
git add requirements.txt app/core/config.py app/db/models.py tests/test_db.py
git commit -m "feat(ch05): T1 checkpointer dep + ConversationTrace + agent settings"
```

---

### Task 2: State + 图骨架(七节点 + 分流条件边)

**Files:**
- Create: `app/agent/state.py`、`app/agent/workflow.py`
- Modify: `app/agent/nodes.py`(T2 建文件放 stub 节点,T3/T4/T5 充实)、`app/agent/__init__.py`
- Test: `tests/test_ch05_workflow.py`

**Interfaces:**
- Consumes: InMemorySaver/AsyncSqliteSaver(T1)、Annotated[add] reducer 模式(Context7 烟测过的写法)
- Produces:
  - `AgentState`(TypedDict,字段与 spec §5.2 完全一致:conversation_id/raw_message/resolved_query/intent/intent_confidence/route/fixed_response/evidence/evidence_score/gate_passed/response_messages/agent_text/agent_steps/handoff_options/messages:Annotated[list,add]/trace:Annotated[list,add])
  - `def route_next(state: AgentState) -> str` —— 纯函数,分流条件边:chitchat/complaint→END、knowledge→"retrieval"、business/fallback→"agent"(写死,照 spec §5.3)
  - `def build_workflow(checkpointer) -> CompiledGraph` —— StateGraph 七节点 + 条件边,节点名固定:coref/intent/route/retrieval/gate/agent/logging
  - `CHITCHAT_TEXT` / `COMPLAINT_TEXT` 常量(nodes.py,文案照 spec §6.3 草稿)

- [ ] **Step 1: Write the failing test**

```python
# tests/test_ch05_workflow.py
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from app.agent.state import AgentState
from app.agent.workflow import build_workflow, route_next


def test_route_next_all_exits():  # 分流写死,逐出口钉死
    # Ruling(T2):chitchat/complaint 出口统一过 logging 做 trace flush + 历史落库
    assert route_next({"route": "chitchat"}) == "logging"
    assert route_next({"route": "complaint"}) == "logging"
    assert route_next({"route": "knowledge"}) == "retrieval"
    assert route_next({"route": "business"}) == "agent"
    assert route_next({"route": "fallback"}) == "agent"


@pytest.mark.asyncio
async def test_workflow_coref_passthrough_and_trace_buffer():
    g = build_workflow(checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": "w1"}}
    out = await g.ainvoke({"raw_message": "退货政策", "conversation_id": None}, cfg)
    assert out["resolved_query"] == "退货政策"          # coref 透传
    assert out["route"] == "fallback"                   # intent stub = None → fallback
    assert out["agent_text"] == "stub agent"             # T2 agent 桩
    node_names = [t["node"] for t in out["trace"]]       # trace 缓冲了全部节点
    assert node_names == ["coref", "intent", "route", "agent", "logging"]
    assert len(out["messages"]) == 2  # logging 桩把 response_messages append 进 messages
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_ch05_workflow.py -v`
Expected: FAIL with "ModuleNotFoundError: No module named 'app.agent.workflow'"

- [ ] **Step 3: Implement**

- `app/agent/state.py`:AgentState TypedDict(spec §5.2 字段逐字,`total=False`;messages/trace 用 `Annotated[list, add]`,`from operator import add`)
- `app/agent/nodes.py`:
  - `CHITCHAT_TEXT = "喵~我在喵帮忙,关于商品、订单、售后都可以问我哦!"`(spec §6.3 草稿原文)
  - `COMPLAINT_TEXT = "非常抱歉给您带来不愉快的体验。您可以选择【转人工】让人工客服跟进,或【建工单】留下问题,我们会尽快处理。"`(含双标记,spec §6.3)
  - coref 节点:`resolved_query = raw_message`(透传),缓冲 trace 行 {"node":"coref","payload":{"mode":"passthrough"}}
  - intent 节点(T2 桩):`intent=None`(不调模型;T3 替换),缓冲 trace
  - route 节点:读 intent 定 route(未知→fallback);chitchat/complaint 设 fixed_response 并经 get_stream_writer emit content 帧(chitchat 无 handoff;complaint 扫描标记 → handoff_options=["human","ticket"] + emit handoff 帧 {"type":"handoff","options":[...]});缓冲 trace
  - retrieval/gate 节点(T2 桩):直接透传 state,缓冲 trace
  - agent 节点(T2 桩):agent_text="stub agent"、response_messages=[HumanMessage(resolved_query), AIMessage("stub agent")]
  - logging 节点(T2 桩):`messages.extend(response_messages)`(C10 语义)
  - 每个节点统一:返回 dict 片段 + trace 行格式 {"node","payload"}
- `app/agent/workflow.py`:build_workflow(checkpointer) —— StateGraph(AgentState) 加七节点;START→coref→intent→route;`route_next` 作 conditional;retrieval→gate;gate conditional:gate_passed→agent、else→logging(Ruling T2:弱证据出口也过 logging 统一 flush);agent→logging;logging→END;compile(checkpointer=checkpointer)

> **Ruling(T2,记台账):** route_next(chitchat/complaint) 与 gate-弱证据返回 "logging" 而非 END——checkpointer 跨轮持久化 trace/messages,直连 END 会让这些出口的 trace 永远不 flush、历史断档。spec §5.1 图示的"直连 END"视为简化。代价:若按原图执行,chitchat 轮无留痕,验收 4 机器查 trace 语义错乱。

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_ch05_workflow.py -v`
Expected: PASS(2 passed)

- [ ] **Step 5: Commit**

```bash
git add app/agent/state.py app/agent/workflow.py app/agent/nodes.py tests/test_ch05_workflow.py
git commit -m "feat(ch05): T2 AgentState + workflow skeleton with stub nodes"
```

---

### Task 3: 意图识别(Prompt + JSON 容错解析 + 标注评估集)

**Files:**
- Create: `app/prompts/intent.py`、`evals/ch05_intent_samples.json`、`evals/run_ch05_intent_eval.py`
- Modify: `app/agent/nodes.py`(intent 节点从桩换实装)
- Test: `tests/test_ch05_intent.py`

**Interfaces:**
- Consumes: `get_llm()`(C11:与主模型同端点,每次现读 Settings);`Annotated[add]` trace 缓冲
- Produces:
  - `INTENT_LABELS = ["物流", "订单", "商品咨询", "退款退货", "售后", "投诉", "闲聊"]`(nodes.py)
  - `INTENT_PROMPT`(PromptTemplate,prompts/intent.py;要求模型输出 JSON `{"intent": "...", "confidence": 0.0-1.0}`,intent 只能取七类)
  - `def parse_intent_response(text: str) -> tuple[str | None, float | None]`(nodes.py;容错:剥离 ```json 代码块包裹、取首个 {...} 片段再 parse;intent 不在七类 → (None, None);畸形 → (None, None))
  - intent 节点(async):`resp = await get_llm().ainvoke([SystemMessage(INTENT_PROMPT.format()), HumanMessage(resolved_query)])` → parse → intent/intent_confidence 写 state;解析失败 → intent=None(→fallback,拍板 ④);trace 记 {"node":"intent","payload":{"intent","confidence"}}
  - 路由判定(route 节点同时换实装):intent→route 映射写死:物流/订单/售后→business;商品咨询/退款退货→knowledge;投诉→complaint;闲聊→chitchat;None/未知→fallback

- [ ] **Step 1: Write the failing test**

```python
# tests/test_ch05_intent.py
import json
import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from app.agent.nodes import parse_intent_response


def test_parse_plain_json():
    assert parse_intent_response('{"intent": "物流", "confidence": 0.9}') == ("物流", 0.9)


def test_parse_markdown_fenced_json():  # Review Focus 3
    text = '好的,判断如下:\n```json\n{"intent": "退款退货", "confidence": 0.8}\n```'
    assert parse_intent_response(text)[0] == "退款退货"


def test_parse_json_with_prose_around():
    text = '结果如下 {"intent": "投诉", "confidence": 1.0} 以上'
    assert parse_intent_response(text)[0] == "投诉"


def test_parse_unknown_intent_is_none():
    intent, conf = parse_intent_response('{"intent": "天气", "confidence": 0.9}')
    assert intent is None


def test_parse_garbage_is_none():
    assert parse_intent_response("完全不是 JSON")[0] is None
    assert parse_intent_response("")[0] is None


class StubLLM:
    """按调用次序返回预设文本;记录收到的 messages。"""
    def __init__(self, texts):
        self._texts = list(texts)
        self.calls = []
    async def ainvoke(self, messages, **kw):
        self.calls.append(list(messages))
        return AIMessage(content=self._texts.pop(0))


@pytest.mark.asyncio
@pytest.mark.parametrize("intent_text,route", [
    ('{"intent": "物流", "confidence": 0.9}', "business"),
    ('{"intent": "退款退货", "confidence": 0.8}', "knowledge"),
    ('{"intent": "投诉", "confidence": 1.0}', "complaint"),
    ('{"intent": "闲聊", "confidence": 0.7}', "chitchat"),
    ("坏输出", "fallback"),
])
async def test_intent_node_routes_all_exits(monkeypatch, intent_text, route):
    import app.agent.nodes as nodes
    monkeypatch.setattr(nodes, "get_llm", lambda: StubLLM([intent_text]))
    from app.agent.workflow import build_workflow
    g = build_workflow(checkpointer=InMemorySaver())
    out = await g.ainvoke({"raw_message": "测试问题", "conversation_id": None},
                          {"configurable": {"thread_id": "t-route"}})
    assert out["route"] == route


@pytest.mark.asyncio
async def test_complaint_emits_handoff_options(monkeypatch):
    import app.agent.nodes as nodes
    monkeypatch.setattr(nodes, "get_llm", lambda: StubLLM([
        '{"intent": "投诉", "confidence": 1.0}']))
    from app.agent.workflow import build_workflow
    g = build_workflow(checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": "t-hf"}}
    frames = []
    async for part in g.astream({"raw_message": "我要投诉", "conversation_id": None},
                                cfg, stream_mode="custom"):
        frames.append(part)
    hf = [f for f in frames if f.get("type") == "handoff"]
    assert hf and hf[0]["options"] == ["human", "ticket"]
    out = await g.ainvoke({"raw_message": "我要投诉", "conversation_id": None}, cfg)
    assert out["fixed_response"] == nodes.COMPLAINT_TEXT  # 安抚话术含双标记
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_ch05_intent.py -v`
Expected: FAIL("cannot import parse_intent_response from app.agent.nodes")

- [ ] **Step 3: Implement**

- `app/prompts/intent.py`:INTENT_PROMPT(PromptTemplate;system 面:列出七类+各 1 个示例问法+要求"只输出 JSON,不要解释";照 Ch04 prompts/system.py 风格)
- `app/agent/nodes.py`:parse_intent_response(剥离围栏:text.strip() 后若含 ``` 取代码块内内容;首个 `{` 到最后一个 `}` 截取;json.loads;校验 intent ∈ INTENT_LABELS,confidence float);intent 节点(async,get_llm().ainvoke);route 节点(intent→route 映射表,未知→fallback;chitchat 设 fixed_response=CHITCHAT_TEXT;complaint 设 fixed_response=COMPLAINT_TEXT 并扫描标记【转人工】/【建工单】→ handoff_options,经 get_stream_writer emit handoff 帧;固定话术经 writer emit content 帧——注意:T2 桩的 route 已发 content 帧,实装保持同帧序:先 content 再 handoff)
- `evals/ch05_intent_samples.json`:七类各 ≥4 条真实问法(标注 expected_intent;覆盖口语化表述,参考 Ch04 评估集的四桶风格)
- `evals/run_ch05_intent_eval.py`:照 run_eval.py 的 SKIP 模式(line 88):`if not Settings().api_key: print("  [SKIP] ..."); return`;逐样例跑 parse_intent_response(对真实模型输出的原文解析),打印 per-class 准确率 + 总体

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_ch05_intent.py -v`
Expected: PASS(10 passed)

- [ ] **Step 5: Commit**

```bash
git add app/prompts/intent.py app/agent/nodes.py evals/ch05_intent_samples.json evals/run_ch05_intent_eval.py tests/test_ch05_intent.py
git commit -m "feat(ch05): T3 intent recognition with JSON-tolerant parsing + labeled eval set"
```

---

### Task 4: 知识检索 + 置信度闸(knowledge 出口)

**Files:**
- Modify: `app/agent/nodes.py`(retrieval/gate 节点从桩换实装)
- Test: `tests/test_ch05_gate.py`

**Interfaces:**
- Consumes: `hybrid_search(query, rerank_fn=rerank)`(app/knowledge/retriever.py,Ch04 签名已核实);`rerank`(app/knowledge/reranker.py);`Settings().kb_min_score`;`build_evidence_block`(app/api/chat.py 现状实现,retrieval 节点复用产出 citations items;若 TestClient 导入耦合,复制到 app/agent/ 下——实现者自选,但测试照引)
- Produces:
  - retrieval 节点(async):`hits = hybrid_search(resolved_query, rerank_fn=rerank)`;RetrievalUnavailable → 空 evidence + 异常降级说明;evidence=hits 写 state;evidence_score=max(score) if hits else None;命中非空时经 writer emit citations 帧(items 照 build_evidence_block 结构 {n,chunk_id,section_path,question,answer});trace 记 {"node":"retrieval","payload":{"hits":len(evidence),"max_score":evidence_score}}
  - gate 节点:纯函数判定——evidence 非空 且 evidence_score ≥ Settings().kb_min_score → gate_passed=True;else False(C2 阈值语义);gate_passed=False 时:buffer 固定兜底话术 FALLBACK_TEXT="抱歉,这个问题我暂时处理不了,已为您记录,建议转人工客服"(照 chat.py 现状 _FALLBACK_TEXT 文案)+ 入池 add_low_confidence_question(resolved_query, "证据不足", conversation_id)+ handoff 帧(options=["human"]——兜底话术建议转人工,只给转人工,C15)——入池 fail-silent(DB 故障不阻塞);不发 citations(C13);trace 记 {"node":"gate","payload":{"passed","max_score","threshold"}}

- [ ] **Step 1: Write the failing test**

```python
# tests/test_ch05_gate.py
import json
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from app.agent.nodes import gate_passes


def test_gate_empty_evidence_fails():
    assert gate_passes([], None, 0.55) is False


def test_gate_below_threshold_fails():
    assert gate_passes([{"score": 0.40}], 0.40, 0.55) is False


def test_gate_at_threshold_passes():
    assert gate_passes([{"score": 0.55}], 0.55, 0.55) is True


def test_gate_above_threshold_passes():
    assert gate_passes([{"score": 0.91}], 0.91, 0.55) is True


@pytest.mark.asyncio
async def test_weak_evidence_fallback_no_citations_with_handoff(monkeypatch):
    """Review Focus 4:弱证据 → 兜底话术+handoff、不发 citations、问题入池。"""
    import app.agent.nodes as nodes
    monkeypatch.setattr(nodes, "hybrid_search", lambda q, **k: [
        {"chunk_id": 1, "id": 1, "score": 0.40, "question": "q", "answer": "a",
         "category": "c", "content_type": "faq", "section_path": "s"}])
    pooled = []
    monkeypatch.setattr(nodes, "add_low_confidence_question",
                        lambda q, r, cid: pooled.append((q, r)))
    from app.agent.workflow import build_workflow
    g = build_workflow(checkpointer=InMemorySaver())
    frames = []
    async for part in g.astream({"raw_message": "政策问题", "conversation_id": 7,
                                 "resolved_query": "政策问题"},
                                {"configurable": {"thread_id": "g1"}},
                                stream_mode="custom"):
        frames.append(part)
    assert any(f.get("type") == "citations" for f in frames) is False
    hf = [f for f in frames if f.get("type") == "handoff"]
    assert hf and hf[0]["options"] == ["human"]
    assert pooled == [("政策问题", "证据不足")]  # 弱证据入池
    final = [f for f in frames if f.get("type") == "content" and "转人工" in f["text"]]
    assert final  # 兜底话术走 content 帧(帧协议无 done 帧,[DONE] 是 SSE 收尾)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_ch05_gate.py -v`
Expected: FAIL("cannot import gate_passes / gate node stub still active")

- [ ] **Step 3: Implement**

- `app/agent/nodes.py`:
  - retrieval 节点(async):调 hybrid_search;写 evidence/evidence_score;hits 非空时 emit citations 帧(items 结构照 build_evidence_block 拍板 8:n/chunk_id/section_path/question/answer);RetrievalUnavailable 捕获 → evidence=[];trace 缓冲
  - gate_passes(evidence, evidence_score, threshold) -> bool(纯函数,签名被测试钉死)
  - gate 节点:gate_passes 判定;False → FALLBACK_TEXT 经 writer emit(以 {"type":"content","text":...} 帧,收尾帧协议一致)、add_low_confidence_question(fail-silent,try/except 包)、handoff 帧 options=["human"];trace 缓冲
- workflow.py:gate 节点后的 conditional —— gate_passed→agent,else→END(T2 骨架已留此分支,T4 实装后生效)

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_ch05_gate.py -v`
Expected: PASS(6 passed)

- [ ] **Step 5: Commit**

```bash
git add app/agent/nodes.py tests/test_ch05_gate.py
git commit -m "feat(ch05): T4 forced-RAG retrieval + confidence gate with weak-evidence fallback"
```

---

### Task 5: 主力 Agent —— ReAct 子循环(骨架核心节点)

**Files:**
- Create: `app/agent/agent_loop.py`
- Modify: `app/agent/nodes.py`(agent 节点从桩换实装)、`app/agent/workflow.py`(不变)
- Test: `tests/test_ch05_agent.py`

**Interfaces:**
- Consumes: `get_llm()`;只读 `TOOLS`(registry,C9:不绑 create_ticket);`run_tool`(registry,超时/重试/错误折叠);`_normalize_tool_calls`(chat.py 现状实现,聚合 AIMessageChunk 的 tool_calls;若 TestClient 耦合则复制到 agent_loop——实现者自选);`trim_to_budget`(app/context/session.py);`_REPLY_RULES`(chat.py 现状);`Settings().max_agent_steps/max_agent_output_tokens/max_context_tokens`;`get_stream_writer`(langgraph.config)
- Produces:
  - `async def run_agent_loop(*, llm, tools, history, query, evidence: list[dict], writer, max_steps, max_output_tokens, context_budget) -> tuple[str, list[dict], list[BaseMessage]]`(agent_loop.py;返回 (最终文本, agent_steps, response_messages))
  - agent 节点(nodes.py):拼 messages=[system(get_system_message), *history, HumanMessage(resolved_query)];evidence 非空时追加 SystemMessage(_REPLY_RULES + evidence block——evidence block 用 build_evidence_block 的交错排版);每步 trim_to_budget;调 run_agent_loop;写 agent_text/agent_steps;响应消息序列写 response_messages;扫描 agent_text 的【转人工】【建工单】标记 → handoff_options(C14:标记文本保留在原文);trace 记 {"node":"agent","payload":{"steps":len(agent_steps)}}

- [ ] **Step 1: Write the failing test**

```python
# tests/test_ch05_agent.py
import json
from types import SimpleNamespace
import pytest
from langchain_core.messages import AIMessageChunk
from langgraph.checkpoint.memory import InMemorySaver


def _chunk(content="", tool_call_chunks=None):
    return AIMessageChunk(content=content, tool_call_chunks=tool_call_chunks)


def _tc(name, args, call_id, index=0):
    return {"name": name, "args": json.dumps(args, ensure_ascii=False),
            "id": call_id, "index": index}


class MultiStepLLM:
    """Review Focus 1/2:第一枪带工具(分片 chunk)+空 content 推理块;
    第二枪带第二工具;第三枪收敛。"""
    def bind_tools(self, tools, **kw):
        self.bound = tools
        return self
    async def astream(self, messages, **kw):
        n = len(self.calls) if hasattr(self, "calls") else 0
        self.calls = getattr(self, "calls", 0) + 1
        if n == 0:
            yield _chunk("")                    # 空 content 推理块(思考模型坑)
            yield _chunk("我查下订单", tool_call_chunks=[_tc("query_order", {"order_id": "1001"}, "c1")])
            yield _chunk("", tool_call_chunks=[{"name": "", "args": '{"order_id": "1001"}', "id": None, "index": 0}])
        elif n == 1:
            yield _chunk("再看物流", tool_call_chunks=[_tc("query_logistics", {"order_id": "1001"}, "c2")])
        else:
            yield _chunk("订单已发货,物流派送中【转人工】")


@pytest.mark.asyncio
async def test_react_multi_step_and_handoff_marker(monkeypatch):
    """验收 5 + Review Focus 1/2:order→logistics 两步 + 空 content 跳过 + 标记扫描。"""
    import app.agent.nodes as nodes
    monkeypatch.setattr(nodes, "get_llm", lambda: MultiStepLLM())
    from app.agent.workflow import build_workflow
    g = build_workflow(checkpointer=InMemorySaver())
    frames = []
    async for part in g.astream({"raw_message": "先查订单1001再查物流", "conversation_id": None},
                                {"configurable": {"thread_id": "a1"}},
                                stream_mode="custom"):
        frames.append(part)
    tools = [f["name"] for f in frames if f.get("type") == "tool"]
    assert tools == ["query_order", "query_logistics"]      # 验收 5:多步
    assert len([f for f in frames if f.get("type") == "content" and "我查下订单" in f["text"]]) == 1  # 空块已跳
    hf = [f for f in frames if f.get("type") == "handoff"]
    assert hf and hf[0]["options"] == ["human"]              # 【转人工】标记扫描


class OneStepLLM:
    def bind_tools(self, tools, **kw):
        return self
    async def astream(self, messages, **kw):
        yield _chunk("直接回答,无需工具")


@pytest.mark.asyncio
async def test_simple_question_converges_no_tool(monkeypatch):
    import app.agent.nodes as nodes
    monkeypatch.setattr(nodes, "get_llm", lambda: OneStepLLM())
    from app.agent.workflow import build_workflow
    g = build_workflow(checkpointer=InMemorySaver())
    frames = []
    async for part in g.astream({"raw_message": "你好呀", "conversation_id": None},
                                {"configurable": {"thread_id": "a2"}},
                                stream_mode="custom"):
        frames.append(part)
    assert not any(f.get("type") == "tool" for f in frames)  # 一次收敛
    assert any("直接回答" in f["text"] for f in frames if f.get("type") == "content")


class MaxStepsLLM:
    """永远带工具 → 撞 max_steps 停止条件。"""
    def bind_tools(self, tools, **kw):
        return self
    async def astream(self, messages, **kw):
        n = getattr(self, "n", 0); self.n = n + 1
        yield _chunk("又查", tool_call_chunks=[_tc("query_product", {"keyword": "猫粮"}, f"c{n}")])


@pytest.mark.asyncio
async def test_max_steps_stop_condition(monkeypatch):
    import app.agent.nodes as nodes
    monkeypatch.setattr(nodes, "get_llm", lambda: MaxStepsLLM())
    from app.agent.workflow import build_workflow
    g = build_workflow(checkpointer=InMemorySaver())
    frames = []
    async for part in g.astream({"raw_message": "一直查", "conversation_id": None},
                                {"configurable": {"thread_id": "a3"}},
                                stream_mode="custom"):
        frames.append(part)
    assert len([f for f in frames if f.get("type") == "tool"]) == 2  # max_steps=2 内工具帧


@pytest.mark.asyncio
async def test_agent_tools_exclude_create_ticket(monkeypatch):
    """C9:Agent 工具箱不含写工具——建单只能走 /tickets 端点。"""
    import app.agent.nodes as nodes
    seen_tools = {}

    class SpyLLM:
        def bind_tools(self, tools, **kw):
            seen_tools["names"] = [t.name for t in tools]
            return self
        async def astream(self, messages, **kw):
            yield _chunk("ok")

    monkeypatch.setattr(nodes, "get_llm", lambda: SpyLLM())
    from app.agent.workflow import build_workflow
    g = build_workflow(checkpointer=InMemorySaver())
    async for _ in g.astream({"raw_message": "查订单", "conversation_id": None},
                             {"configurable": {"thread_id": "a4"}}, stream_mode="custom"):
        pass
    assert seen_tools["names"] == ["query_order", "query_product", "query_logistics", "query_faq"]


@pytest.mark.asyncio
async def test_agent_text_persists_marker_in_messages(monkeypatch):
    """C14:标记文本保留在用户可见回答里(response_messages 原样含标记)。"""
    import app.agent.nodes as nodes

    class MarkLLM:
        def bind_tools(self, tools, **kw):
            return self
        async def astream(self, messages, **kw):
            yield _chunk("建议【建工单】处理")

    monkeypatch.setattr(nodes, "get_llm", lambda: MarkLLM())
    from app.agent.workflow import build_workflow
    g = build_workflow(checkpointer=InMemorySaver())
    out = await g.ainvoke({"raw_message": "怎么建工单", "conversation_id": None},
                          {"configurable": {"thread_id": "a5"}})
    assert "【建工单】" in out["agent_text"]
    assert out["handoff_options"] == ["ticket"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_ch05_agent.py -v`
Expected: FAIL("agent 节点仍是 T2 桩:agent_text='stub agent'")

- [ ] **Step 3: Implement**

- `app/agent/agent_loop.py`:run_agent_loop(见 Interfaces 签名)——循环骨架:
  - `messages = [system, *history, HumanMessage(query)]`;evidence 非空 → append SystemMessage(_REPLY_RULES + evidence_block)
  - while steps < max_steps:聚合 `async for chunk in llm.bind_tools(tools).astream(messages)`(跳过空 content——Review Focus 1;AIMessageChunk 相加聚合 tool_calls——Review Focus 2,`_normalize_tool_calls` 语义);无 tool_calls → 收敛 break;执行工具(run_tool,tool 帧经 writer emit);append AIMessage(content=text, tool_calls=tcs) + ToolMessage;累计输出 token = len(text)//4,超 max_output_tokens → 收敛 break;每步 trim_to_budget(messages, context_budget)
  - 收敛:text 空 → FALLBACK 语义文案(照 chat.py _FALLBACK_TEXT);返回 (text, agent_steps, response_messages)——response_messages = [HumanMessage(query)] + 每步 [AIMessage(tool_calls), ToolMessage] + 收敛 AIMessage(text);**中间消息只存局部,不写 State(C6)**
- `app/agent/nodes.py`:agent 节点(async)——调 run_agent_loop(writer 传入节点内的 get_stream_writer();history=state["messages"];evidence=state.get("evidence", []);evidence block 用 build_evidence_block(evidence 转 faqs 形态));写 state 片段;扫描【转人工】→ "human"、【建工单】→ "ticket" 进 handoff_options

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_ch05_agent.py -v`
Expected: PASS(5 passed)

- [ ] **Step 5: Commit**

```bash
git add app/agent/agent_loop.py app/agent/nodes.py tests/test_ch05_agent.py
git commit -m "feat(ch05): T5 main agent ReAct loop with stop conditions and tool-frame streaming"
```

---

### Task 6: /chat 接图管线 + logging 实装 + refuse 退役

**Files:**
- Modify: `app/agent/nodes.py`(logging 节点从桩换实装)、`app/api/chat.py`(两枪管线替换为图管线)、`app/main.py`(lifespan 管 checkpointer)、`tests/test_chat.py`、`tests/test_chat_tools.py`、`tests/test_chat_qc.py`

**Interfaces:**
- Consumes: build_workflow(checkpointer)(T2);ensure_conversation/append_message(app/db/log.py);ConversationTrace(T1);append_trace_row(新函数,app/db/log.py:fail-silent 落一行 trace);add_low_confidence_question(T4)
- Produces:
  - logging 节点(nodes.py):落库 messages 表(本轮 user + response_messages 全序列);trace 缓冲统一 flush——逐行写 ConversationTrace(node 行 + summary 行,payload 含 turn/intent/route/final/handoff;summary 行 turn = 该会话已有 assistant 消息数+1);append State.messages(C10);全部 fail-silent;trace 记 {"node":"logging","payload":{"turn":N,"final_len":len(agent_text)}}
  - chat.py 新 /chat:(async)sid → ensure_conversation(fail-silent → conversation_id=None 降级,同现状)→ graph=build_workflow(checkpointer) 或读 app.state 注入 → `async for mode, part in graph.astream({raw_message, conversation_id}, {configurable:{thread_id:sid}}, stream_mode=["custom","updates"])` → custom 帧原样转 SSE、updates 帧丢弃 → 收尾 [DONE];GeneratorExit 半截不存(C6);图异常 → error 帧 + [DONE]
  - chat.py 新 /tickets(POST {session_id, description, ticket_type}):ensure_conversation → make_create_ticket_tool(cid) → ainvoke → {"ticket_no","status"};DB 故障 → 500 给前端显示
  - app.main lifespan:AsyncSqliteSaver.from_conn_string(data/checkpoints.db) async with + setup → app.state.checkpointer;测试不触发(TestClient 用 InMemorySaver 注入或读不到 app.state 时自建 InMemorySaver——chat.py 内 fallback)
  - `judge_usefulness` 删除(C12);self_check.py 模块保留

- [ ] **Step 1: Write the failing test**

```python
# tests/test_chat.py 重写(迁移 5 用例,桩法换图管线)
"""Ch05:/chat 图管线 SSE + /health + /tickets(验收 1-5,Review Focus 5)。
FakeLLM 桩全部 async;checkpointer 用 InMemorySaver;DB 用 sqlite。
"""
import json
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver


class FakeLLM:
    """意图返回闲聊 → 走 chitchat 出口(纯代码话术,模型只被意图节点调用)。"""
    def __init__(self, intent_json='{"intent": "闲聊", "confidence": 0.9}'):
        self._intent = intent_json
    async def ainvoke(self, messages, **kw):
        return type("R", (), {"content": self._intent})()


def _client(monkeypatch, llm=None):
    if llm is None:
        llm = FakeLLM()
    monkeypatch.setattr("app.agent.nodes.get_llm", lambda: llm)
    from app.main import app
    return TestClient(app)


def test_health():
    from app.main import app
    assert TestClient(app).get("/health").json()["status"] == "ok"


def test_chat_streams_fixed_chitchat(monkeypatch):  # 验收 4
    cl = _client(monkeypatch)
    r = cl.post("/chat", json={"session_id": "s1", "message": "随便聊聊"})
    lines = [l for l in r.text.splitlines() if l.startswith("data:")]
    assert lines[-1] == "data: [DONE]"
    bodies = [json.loads(l[5:]) for l in lines[:-1]]
    assert any(b.get("type") == "content" for b in bodies)
    from app.agent.nodes import CHITCHAT_TEXT
    assert CHITCHAT_TEXT in "".join(b.get("text", "") for b in bodies)


def test_chat_generates_session_id(monkeypatch):
    cl = _client(monkeypatch)
    r = cl.post("/chat", json={"message": "hi"})
    assert r.status_code == 200
    assert "data: [DONE]" in r.text


def test_chat_upstream_error(monkeypatch):  # Review Focus 5
    class BoomLLM:
        async def ainvoke(self, messages, **kw):
            raise RuntimeError("upstream 500")
    cl = _client(monkeypatch, BoomLLM())
    r = cl.post("/chat", json={"session_id": "s2", "message": "hi"})
    assert "error" in r.text and "data: [DONE]" in r.text


def test_chat_client_disconnect(monkeypatch):
    cl = _client(monkeypatch)
    with cl.stream("POST", "/chat", json={"session_id": "s3", "message": "hi"}) as r:
        first = next(r.iter_lines())
    assert first.startswith("data:")


def test_trace_rows_written(monkeypatch):  # 验收 1:强制检索节点被走到(trace 落库)
    import app.agent.nodes as nodes
    monkeypatch.setattr(nodes, "hybrid_search", lambda q, **k: [
        {"chunk_id": 1, "id": 1, "score": 0.9, "question": "q", "answer": "a",
         "category": "售后", "content_type": "faq", "section_path": "售后>运费"}])
    monkeypatch.setattr(nodes, "get_llm", lambda: FakeLLM(
        '{"intent": "商品咨询", "confidence": 0.9}'))
    cl = _client(monkeypatch)
    cl.post("/chat", json={"session_id": "s4", "message": "运费政策"})
    from app.db.models import ConversationTrace, Base
    from app.db.session import SessionLocal, get_engine
    Base.metadata.create_all(get_engine())
    with SessionLocal() as s:
        nodes_seen = {r.node for r in s.query(ConversationTrace).all()}
    assert "retrieval" in nodes_seen and "intent" in nodes_seen
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_chat.py -v`
Expected: FAIL(现状两枪管线没有 handoff/content 帧协议与 trace 落库)

- [ ] **Step 3: Implement**

- `app/db/log.py`:append_trace_row(conversation_id, node, payload: dict|None, duration_ms=None)——SQLAlchemy insert ConversationTrace,fail-silent(try/except 记日志);turn 计算在 logging 节点内用 messages 表 count
- `app/agent/nodes.py`:logging 节点实装(Interfaces 语义);coref/intent/route/retrieval/gate/agent 各节点 buffer 的 trace 行统一 flush(logging 消费 state["trace"],逐行 append_trace_row + summary 行)
- `app/api/chat.py`:删 judge_usefulness/_REPLY_RULES 引用(证据块注入逻辑整体迁入 agent 节点,chat.py 不再拼证据);新 /chat 管线(Interfaces 语义);新 /tickets 端点
- `app/main.py`:lifespan(Interfaces 语义);FileResponse 路由不动
- `tests/test_chat_tools.py`:迁移——原 6 用例的场景语义(工具流、混合文本、DB 降级、create_ticket→status=handled)按图管线重写(桩:intent JSON + agent astream 桩);原 query_faq 4 用例(改写/阈值/降级/fail-open)工具本体未动,原样保留
- `tests/test_chat_qc.py`:删 test_judge_usefulness_false_when_insufficient / test_judge_usefulness_defaults_true_on_error / test_refuse_path_persists_low_confidence_row(C12),保留 build_evidence_block 交错/citations 自洽/十条交错/入池 survive/负面知识 6 用例

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_chat.py tests/test_chat_tools.py tests/test_chat_qc.py -v`
Expected: PASS(迁移用例全绿,自检 schema 保留用例不回归)

- [ ] **Step 5: Run full regression**

Run: `pytest`(全量)
Expected: 除 test_chat_qc 删的 3 个 refuse 用例外,其余 Ch04 用例全绿(回归口径 C12)

- [ ] **Step 6: Commit**

```bash
git add app/api/chat.py app/main.py app/agent/nodes.py app/db/log.py tests/test_chat.py tests/test_chat_tools.py tests/test_chat_qc.py
git commit -m "feat(ch05): T6 wire /chat to workflow graph + trace flush + refuse retirement"
```

---

### Task 7: 前端双按钮(转人工 / 建工单)+ /tickets 确认交互

**Files:**
- Modify: `static/index.html`(SSE 消费加 handoff 分发 + 按钮区 + 确认框;删 refuse 分支)
- Test: `tests/test_tickets.py`(后端 /tickets 端点契约;前端按钮纯前端逻辑,过页确认时人工核对)

**Interfaces:**
- Consumes: handoff 帧 {"type":"handoff","options":["human","ticket"]}(T3/T5 产出);POST /tickets {session_id, description, ticket_type}(T6 产出)
- Produces:
  - static/index.html:streamChat 的 onFrame 分发加 handoff 分支(现状 onFrame({citations})/({refuse}) 同位置;refuse 分支删除);renderHandoff(bubble, options)——气泡下渲染两个独立按钮(.handoff-btn),互不绑定,点完即锁定该轮(同 Ch04 feedback 一次性);点"转人工"→ 同气泡下追加客服模拟气泡"已转接人工客服"+ 小猫问候"您好,我是客服小猫,请问有什么可以帮您的"(前端模拟,不接真人);点"建工单"→ 弹确认框(prompt 式:description 默认最近一轮用户消息,可编辑)→ POST /tickets → 成功后显示"工单已创建:#N";按钮区数据 sessionId 用页面现有值;两个按钮都不点 → 无任何动作,正常对话继续
  - /tickets 端点契约测试:POST {session_id, description, ticket_type="after_sales"} → 200 {"ticket_no": int, "status": "open"};tickets 表新行(status=open,ticket_type,description,conversation_id);conversations.status="handled"(make_create_ticket_tool 语义);session_id 不存在 → ensure_conversation 新建

- [ ] **Step 1: Write the failing test**

```python
# tests/test_tickets.py
"""Ch05 T7:/tickets 端点契约(写 tickets 表)。"""
import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client():
    from app.main import app
    return TestClient(app)


def test_tickets_creates_row_and_marks_handled(client):
    r = client.post("/tickets", json={
        "session_id": "tk-1", "description": "衣服破了", "ticket_type": "after_sales"})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "open" and isinstance(body["ticket_no"], int)

    from app.db.models import Conversation, Ticket, Base
    from app.db.session import SessionLocal, get_engine
    Base.metadata.create_all(get_engine())
    with SessionLocal() as s:
        ticket = s.query(Ticket).filter_by(ticket_no=body["ticket_no"]).one()
        assert ticket.status == "open" and ticket.ticket_type == "after_sales"
        assert ticket.description == "衣服破了"
        conv = s.query(Conversation).filter_by(session_id="tk-1").one()
        assert conv.status == "handled"


def test_tickets_unknown_session_creates_conversation(client):
    r = client.post("/tickets", json={
        "session_id": "tk-new", "description": "x", "ticket_type": "other"})
    assert r.status_code == 200
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_tickets.py -v`
Expected: FAIL(404:/tickets 端点不存在)

- [ ] **Step 3: Implement**

- chat.py 已含 /tickets 端点(T6 Interfaces;若 T6 未落地,本任务补):POST 处理同 Interfaces 语义;TicketRequest pydantic 模型 {session_id, description, ticket_type}
- static/index.html:streamChat 的 onFrame 分发加 handoff 分支(现状 onFrame({citations})/({refuse}) 同位置;refuse 分支删除);renderHandoff(bubble, options)——气泡下渲染两个独立按钮(.handoff-btn),互不绑定,点完即锁定该轮(同 Ch04 feedback 一次性);点"转人工"→ 同气泡下追加客服模拟气泡"已转接人工客服"+ 小猫问候"您好,我是客服小猫,请问有什么可以帮您的"(前端模拟,不接真人);点"建工单"→ 弹确认框(prompt 式:description 默认最近一轮用户消息,可编辑)→ POST /tickets → 成功后显示"工单已创建:#N";按钮区数据 sessionId 用页面现有值;两个按钮都不点 → 无任何动作,正常对话继续

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_tickets.py -v`
Expected: PASS(2 passed)

- [ ] **Step 5: Commit**

```bash
git add static/index.html tests/test_tickets.py
git commit -m "feat(ch05): T7 frontend transfer-to-human / create-ticket buttons + /tickets endpoint"
```

---

### Task 8: e2e 验收(五条) + 回归 + 交付

**Files:**
- Create: `evals/reports/ch05_acceptance.md`(验收记录,Ch04 先例)
- Modify: `dev-notes/ch05.md`(验收段追记)、`docs/ch05-plan.md`(若验收暴露返工)

**Interfaces:**
- Consumes: 全部 T0–T7 产出
- Produces: 验收报告 + 功能演示命令记录

- [ ] **Step 1: 验收 1(强制检索节点留痕)**

Run(真实链路或桩):dev 服务器起 uvicorn → POST /chat {"session_id":"acc1","message":"退货运费谁承担"} → 查 conversation_traces:node='retrieval' 行存在且 payload.hits>0;node='gate' 行 payload.passed=true

- [ ] **Step 2: 验收 2(Agent 自调工具)**

POST /chat {"session_id":"acc2","message":"订单1001的物流到哪了"} → SSE tool 帧含 query_logistics;trace summary 行 final 含物流回答

- [ ] **Step 3: 验收 3(投诉双按钮)**

POST /chat {"session_id":"acc3","message":"我要投诉"} → SSE handoff 帧 options=["human","ticket"];前端出现两个独立按钮;点转人工 → 模拟气泡;点建工单 → POST /tickets → tickets 表新行;都不点 → 继续发消息正常对话(SSE 正常,tickets 表无新行)

- [ ] **Step 4: 验收 4(闲聊固定话术)**

POST /chat {"session_id":"acc4","message":"今天天气不错"} → content 帧 = CHITCHAT_TEXT;trace 无 agent 节点行(chitchat 出口不进 Agent)

- [ ] **Step 5: 验收 5(ReAct 多步)**

POST /chat {"session_id":"acc5","message":"先查订单1001的状态,再看看物流到哪了"} → tool 帧序列 query_order → query_logistics(≥2 步);agent_steps 记两步

- [ ] **Step 6: 全量回归 + 意图评估集**

Run: `pytest` → 全部绿(Ch04 除 3 个 refuse 用例外无回归);Run: `python evals/run_ch05_intent_eval.py` → 七类标注样例跑一遍(真实端点;缺 .env 配好时 SKIP,Ch03 先例)

- [ ] **Step 7: 写验收报告 + 记日志**

`evals/reports/ch05_acceptance.md`:五条验收各自证据(trace 行/帧序列/表查询);翻车与返工记 dev-notes/ch05.md 验收段;功能演示命令写入报告头部

- [ ] **Step 8: Commit**

```bash
git add evals/reports/ch05_acceptance.md dev-notes/ch05.md
git commit -m "docs(ch05): acceptance report + dev notes"
```

---

## 计划自审结论

- **Spec 覆盖**:七节点(T2)、四出口分流(T2+T3)、强制检索+闸(T4)、ReAct(T5)、State+checkpointer(T1+T6)、trace 表(T1+T6)、双按钮(T7)、refuse 退役(T6)、意图评估集(T3)、验收五条(T8)——全覆盖
- **Step 扫描**:每个 step 一个动作一个可验证结果;无 TBD
- **类型一致**:AgentState 字段、run_agent_loop 签名、frame 协议在 T2–T7 间一致
- **Review Focus 5 条**全部钉到 T5(RF1/2)、T3(RF3)、T4(RF4)、T6(RF5)
- **比例**:计划 9 任务 vs spec 约 280 行——粒度合适(Ch04 先例同量级)
