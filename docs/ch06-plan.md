# Ch06 Implementation Plan · 分流器正式版(指代消解 + Query 改写/扩写 + 意图识别 + 退款子流程)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把占位分流器做成正式版——coref 实装(LLM 指代消解+改写)、intent 升级(八类+其他+双层模型)、退款退货/售后走确定性子流程(订单→扩写检索政策→主力 Agent 判断)、槽位暂停-恢复(订单选择器)、前端配套(订单卡片+退款表单)。

**Architecture:** Ch05 七节点图扩展——coref 节点重写实装、intent 节点重写升级、新增 order_inject/policy_search/agent_refund 三节点扁平注册进主图(不嵌套子图);退款/售后路由出口改指向 order_inject;START 条件边支持 resume 直达退款路径;trace/帧协议沿用 Ch05(logging 统一 flush,SSE 帧扩展 order_select)。

**Tech Stack:** FastAPI + LangGraph 1.2.0(沿用 Ch05)、langchain-openai(get_llm 主模型 + intent_model 重判)、SQLAlchemy、原生 HTML/CSS/JS。无新增组件、无新依赖。

**Spec:** `docs/ch06-spec.md`(R1–R18 裁定 + §5–§12 节点设计)。计划位置按项目惯例存 `docs/ch06-plan.md`,覆盖 skill 默认路径。

## Global Constraints

- **图拓扑扁平化**(R6/builder Q6):退款三节点直接 `add_node` 进主图,不嵌套编译子图;trace 缓冲天然在主图 State.trace(Annotated[add]),帧直接 `get_stream_writer()` 发
- **八类标签**:INTENT_LABELS = 七类 + 「其他」;「其他」→ fallback → agent(需求澄清留在 Agent);parse 失败 → (None, None) → fallback
- **双层模型只用于意图识别**(R9):intent_model 空 = 单次调用(主模型);配置后 conf < 阈值才升级重判一次;解析失败不触发升级;coref/扩写不走双层
- **coref 合一**(R4):一次 LLM 调用输出 {resolved_query, rewritten_query};LLM 异常/JSON 非法 → 降级原样透传(resolved=rewritten=raw)
- **扩写只在检索侧**(R5):退款退货/售后出口 policy_search 内做;≤3 查询(含原查询);chunk_id 去重合并;RetrievalUnavailable → 该查询跳过;空结果原样继续(不闸、不拦截)
- **订单号不许模型猜**(R7):resume_order 优先,否则正则提取(`SO\d{8,}` 或 4–12 位纯数字且不紧邻元/块/包/件/年/月/折/券/次);提取不到 → needs_order_select=True + order_select 帧 + 本轮结束;**正则长度下限 4 是兼容演示单 1001**
- **resume 协议**(R8):/chat 请求体加 resume_intent(refund/after_sales)/resume_order/resume_query;START 条件边:resume_intent 非空 → order_inject;order_inject 归一:resolved_query=resume_query or raw_message、intent 归一成标签、route 写入;agent_refund 固定问法自带订单数据,不依赖点选动作原文进模型上下文
- **缺订单出口**(builder Q5):assistant 引导话术 + response_messages + agent_text 设引导话术(logging summary 的 final 取 agent_text,不落 FALLBACK)
- **单测隔离**(conftest 已设):DB_URL=sqlite://、SILICONFLOW_API_KEY=""、MILVUS_URI=http://127.0.0.1:1;单测桩 hybrid_search 返假政策 chunk(conftest Milvus 不可用);真实检索质量由 T3 评估集钉
- **get_llm() 每次现读 Settings()**(AGENTS.md 约定);测试桩双兼容(ainvoke 供 intent/coref/扩写 + astream/bind_tools 供 agent)
- **帧协议沿用 Ch05**:content/tool/citations/handoff/error/DONE;新增 order_select(结构 {type, route, orders:[{order_id,product,amount,status}]})
- **trace 单一路径**(C7):各节点只缓冲进 State.trace,logging 统一 flush 落库;fail-silent
- **无新业务工具进 TOOLS**:query_recent_orders 是普通函数(非 @tool);agent_refund 仍绑 TOOLS 只读四件套(C9)
- **前端豁免**(用户 Vibe Coding 要求):订单卡片+退款表单直接改 index.html,不套 brainstorm/TDD/code review;后端/prompt/数据走全流程
- **纯 Prompt/数据类产出**(T3):评估集与脚本不写实现代码,标注样例跑一遍验证代替 TDD
- **LangGraph/FastAPI 用法**:动手前 Context7 查最新文档(尤其 START 条件边形态——T6 前钉死)

## Review Focus

spec 是愿景文档;以下是 spec 未逐字点名但实现最易踩的五个失败模式,每条钉测试到所属任务:

1. **resume 轮必须直达退款路径且不重跑 coref/intent**:START 条件边判断 resume_intent,resume 轮 trace 无 coref/intent 行、有 order_inject/policy_search/agent_refund——钉在 **T6**(resume 请求用例:断言 trace 节点集合)
2. **order_select 帧候选来自 list_recent_orders 且 route 字段正确**:帧的 orders 必须是函数返回的 3 单(含 1001),route=refund/after_sales 与前端回传 resume_intent 一致——钉在 **T4**(缺订单号用例:帧内容断言)
3. **扩写多查询去重合并保序**:多查询检索后按 chunk_id 去重(重复保留首次位置),空查询(RetrievalUnavailable)不阻断其余——钉在 **T5**(桩 hybrid_search 返重叠命中)
4. **双层模型只在 conf < 阈值且解析成功时升级一次**:主模型解析失败不触发升级;重判结果覆盖首轮;escalated trace 字段语义——钉在 **T0/T2**(升级判定纯函数用例 + intent_node 桩调用计数)
5. **正则提取不得撞价格/年份/数量语境**:「59元」「2025年」「2包」不提取成订单号,「1001」「SO20261001」正常提取——钉在 **T4**(正则纯函数用例)

## File Structure

```
app/agent/state.py           # Mod: +rewritten_query/resume_intent/resume_order/
                             #      resume_query/refund_order/refund_policy/
                             #      expansion_queries/needs_order_select
app/agent/nodes.py           # Mod: coref_node/intent_node 重写;
                             #   +order_inject_node/policy_search_node/
                             #     agent_refund_node;+parse_coref_response/
                             #     parse_expand_response/extract_order_id
app/agent/workflow.py        # Mod: +START 条件边(resume 直达 order_inject)、
                             #   route_next 加 refund/after_sales 出口、
                             #   order_inject 条件边、三节点注册
app/prompts/coref_prompt.py  # New: CORE_PROMPT(指代消解+改写合一)
app/prompts/expand_prompt.py # New: QUERY_EXPAND_PROMPT(扩写,仅退款/售后)
app/prompts/intent.py        # Mod: INTENT_PROMPT 升级八类+其他+few-shot 边界
app/prompts/__init__.py      # (查现状;无则不动)
app/core/config.py           # Mod: +intent_model/intent_confidence_threshold
app/api/chat.py              # Mod: ChatRequest +resume_intent/resume_order/
                             #      resume_query(resume 消息原文=raw_message)
app/tools/ecommerce.py       # Mod: +query_recent_orders 普通函数(3 单含 1001)
static/index.html           # Mod: 订单卡片渲染 + 退款表单弹层
evals/ch06_intent_samples.json    # New: 意图标注(T3)
evals/ch06_coref_samples.json     # New: 指代消解标注(T3)
evals/run_ch06_eval.py            # New: 评估脚本(缺 key 优雅 SKIP,T3)
tests/test_ch06_coref.py       # New: coref 节点+parse(T1)
tests/test_ch06_intent.py      # New: 八类解析+双层升级(T0/T2)
tests/test_ch06_refund.py      # New: order_inject 正则/选择器/policy_search
                              #       /agent_refund/resume 全链(T4/T5/T6)
tests/test_ch05_intent.py      # Mod: 八类断言更新(其他→fallback)(T2)
tests/test_ch05_workflow.py    # Mod: route_next 新出口断言(T6)
tests/test_ch05_agent.py       # 查:I5 断言可能因退款路由变化受影响(T6 回归)
dev-notes/ch06.md             # 持续追记(每任务一段)
```

---

### Task 0: Settings 双层模型配置 + 升级判定纯函数

**Files:**
- Modify: `app/core/config.py`(Settings 类,加字段)
- Create: `tests/test_ch06_intent.py`(升级判定用例)

**Interfaces:**
- Produces:
  - `Settings.intent_model: str = ""`——空 = 单次调用(主模型);非空 = 低置信度时升级重判
  - `Settings.intent_confidence_threshold: float = 0.7`
  - `def should_escalate(conf: float | None, threshold: float) -> bool`——纯函数;conf is None(解析失败)→ False(不升级);conf < threshold → True;否则 False。返回 bool

- [ ] **Step 1: Write the failing test**

```python
# tests/test_ch06_intent.py(本文件后续任务追加用例)
from app.core.config import should_escalate

def test_should_escalate_none_conf_no_upgrade():
    # 解析失败(conf=None)不触发升级——输出格式崩溃而非置信度低
    assert should_escalate(None, 0.7) is False

def test_should_escalate_low_conf_upgrades():
    assert should_escalate(0.5, 0.7) is True

def test_should_escalate_high_conf_no_upgrade():
    assert should_escalate(0.9, 0.7) is False

def test_should_escalate_boundary_conf():
    # 等于阈值不升级(< 语义,conf 0.7 不升级)
    assert should_escalate(0.7, 0.7) is False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd D:/研究生阶段/找工作/项目/mewhelp && pytest tests/test_ch06_intent.py -v`
Expected: FAIL with "cannot import name 'should_escalate'"

- [ ] **Step 3: Add Settings fields + should_escalate**

Settings 类加两个字段(与现有字段同风格,pydantic-settings BaseSettings):

```python
intent_model: str = ""                    # 空=单次调用(主模型);非空=低置信度升级重判
intent_confidence_threshold: float = 0.7  # 升级阈值(< 语义,等于不升级)
```

在 `app/core/config.py` 加纯函数:

```python
def should_escalate(conf: float | None, threshold: float) -> bool:
    """意图识别双层升级判定:解析失败(None)不升级;conf < 阈值才升级。"""
    if conf is None:
        return False
    return conf < threshold
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_ch06_intent.py -v`
Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add app/core/config.py tests/test_ch06_intent.py
git commit -m "feat(ch06): T0 intent escalation config + should_escalate"
```

### Task 1: coref 节点实装(指代消解+改写合一)

**Files:**
- Create: `app/prompts/coref_prompt.py`
- Modify: `app/agent/nodes.py`(重写 coref_node;新增 parse_coref_response;state.py 加 rewritten_query)
- Modify: `app/agent/state.py`
- Create: `tests/test_ch06_coref.py`

**Interfaces:**
- Consumes: `get_llm().ainvoke`(主模型,非双层)
- Produces:
  - `CORE_PROMPT: PromptTemplate`——输入含最近 6 轮历史 + 本轮原文;输出纪律:问题已完整则 resolved=rewritten=原文,不强行改写;输出 JSON {resolved_query, rewritten_query}
  - `def parse_coref_response(text: str) -> tuple[str | None, str | None]`——剥围栏/取首个 {...};解析失败 → (None, None);resolved 空 → (None, None)
  - `async def coref_node(state) -> dict`——输出 `{resolved_query, rewritten_query, trace}`;LLM 异常/解析失败 → 降级 resolved=rewritten=state["raw_message"],trace mode=passthrough;trace: {mode: "llm"|"passthrough", resolved_len, rewritten}
  - State 字段: `rewritten_query: str | None`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_ch06_coref.py
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

def test_parse_coref_response_ok():
    from app.agent.nodes import parse_coref_response
    assert parse_coref_response('{"resolved_query": "冻干鸡肉粒订单1001能不能退", "rewritten_query": "订单1001退款条件"}') == ("冻干鸡肉粒订单1001能不能退", "订单1001退款条件")

def test_parse_coref_response_fenced_and_invalid():
    from app.agent.nodes import parse_coref_response
    # markdown 围栏包裹仍可解析
    ok = parse_coref_response('```json\n{"resolved_query": "a", "rewritten_query": "b"}\n```')
    assert ok == ("a", "b")
    # 畸形 → (None, None)
    assert parse_coref_response("完全不是JSON") == (None, None)
    assert parse_coref_response("") == (None, None)
    assert parse_coref_response('{"resolved_query": "", "rewritten_query": "b"}') == (None, None)

@pytest.mark.asyncio
async def test_coref_llm_completion(monkeypatch):
    from app.agent import nodes
    from app.agent.workflow import build_workflow

    class _CorefLLM:
        async def ainvoke(self, messages, **kw):
            # 桩:结合历史(上一轮提到冻干鸡肉粒 1001)补全指代
            return AIMessage(content='{"resolved_query": "冻干鸡肉粒订单1001能不能退", "rewritten_query": "订单1001退款条件"}')

    monkeypatch.setattr(nodes, "get_llm", lambda: _CorefLLM())
    g = build_workflow(checkpointer=InMemorySaver())
    out = await g.ainvoke({"raw_message": "这个能退吗", "conversation_id": 70},
                          {"configurable": {"thread_id": "c1"}})
    assert out["resolved_query"] == "冻干鸡肉粒订单1001能不能退"
    assert out["rewritten_query"] == "订单1001退款条件"
    modes = [t["payload"].get("mode") for t in out["trace"] if t["node"] == "coref"]
    assert modes == ["llm"]

@pytest.mark.asyncio
async def test_coref_llm_failure_degrades_passthrough(monkeypatch):
    from app.agent import nodes
    from app.agent.workflow import build_workflow

    class _BrokenLLM:
        async def ainvoke(self, messages, **kw):
            raise RuntimeError("端点 500")

    monkeypatch.setattr(nodes, "get_llm", lambda: _BrokenLLM())
    g = build_workflow(checkpointer=InMemorySaver())
    out = await g.ainvoke({"raw_message": "这个能退吗", "conversation_id": 71},
                          {"configurable": {"thread_id": "c2"}})
    # 降级透传:不阻塞下游
    assert out["resolved_query"] == "这个能退吗"
    assert out["rewritten_query"] == "这个能退吗"
    modes = [t["payload"].get("mode") for t in out["trace"] if t["node"] == "coref"]
    assert modes == ["passthrough"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_ch06_coref.py -v`
Expected: FAIL(parse_coref_response / coref 节点不存在或仍是透传桩:第一个 llm 用例 resolved_query 断言失败)

- [ ] **Step 3: Implement CORE_PROMPT + parse + coref_node**

`app/prompts/coref_prompt.py`:PromptTemplate,模板内含:角色(电商客服指代消解+问法归一)、任务(结合对话历史补全指代;口语归一;问题已完整则原样不改写)、few-shot(两个:「它能退吗」+历史→补全;「猫条多少钱」+历史→原样)、输出纪律(只输出 JSON {resolved_query, rewritten_query},已完整则两字段同原文)。注意 PromptTemplate 字面花括号要 `{{}}` 转义(Ch05 T3 翻车教训)。

`app/agent/nodes.py`:
- `parse_coref_response(text)`:剥 ```json 围栏(沿用 parse_intent_response 手法)→ 取首个 {...} → json.loads → resolved_query 非空则返回 (resolved, rewritten or resolved);任何异常 → (None, None)
- `coref_node(state)`:取 state["messages"] 最近 6 条纯文本化(role+content)与 raw_message 拼 prompt;调 `get_llm().ainvoke`;解析成功且 resolved 非空 → 用之;异常/解析失败 → resolved=rewritten=raw_message;trace mode 记 llm/passthrough;返回 `{resolved_query, rewritten_query, trace}`
- `app/agent/state.py` 加 `rewritten_query: str | None`

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_ch06_coref.py -v`
Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add app/prompts/coref_prompt.py app/agent/nodes.py app/agent/state.py tests/test_ch06_coref.py
git commit -m "feat(ch06): T1 coref node - LLM coreference + rewrite, passthrough degrade"
```

### Task 2: intent 节点升级(八类+其他+双层模型)

**Files:**
- Modify: `app/prompts/intent.py`
- Modify: `app/agent/nodes.py`(INTENT_LABELS、intent_node 重写、parse_intent_response 八类校验)
- Modify: `tests/test_ch05_intent.py`(八类断言更新)

**Interfaces:**
- Consumes: `should_escalate`(T0);`Settings.intent_model` / `Settings.intent_confidence_threshold`(T0)
- Produces:
  - `INTENT_LABELS = ["物流","订单","商品咨询","退款退货","售后","投诉","闲聊","其他"]`
  - `INTENT_PROMPT` 升级:八类枚举(其他=拿不准/与购物无关/意图不明确)、few-shot 边界样例(猫粮坏了能换吗→售后;怎么退货→退款退货;我要投诉你们客服→投诉;这款猫粮多少钱→商品咨询;今天天气怎么样→其他;嗯嗯好的→其他)、输出 {intent, confidence}、纪律「拿不准就归其他」
  - `parse_intent_response(text)` 语义更新:intent 不在八类 → 归「其他」(不再 None);返回 (intent, conf) 或解析失败 (None, None)
  - `async def intent_node(state) -> dict`——主模型 ainvoke → parse → should_escalate 成立 → intent_model LLM 同 prompt 二次 ainvoke,以重判 parse 结果为准(重判解析失败 → (None, None));trace:{intent, confidence, escalated}

- [ ] **Step 1: Write the failing test**

```python
# tests/test_ch06_intent.py 追加
import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

def test_parse_intent_unknown_label_becomes_other():
    from app.agent.nodes import parse_intent_response
    # 模型输出八类外的标签 → 归「其他」
    assert parse_intent_response('{"intent": "查天气", "confidence": 0.5}') == ("其他", 0.5)

def test_parse_intent_fenced_ok():
    from app.agent.nodes import parse_intent_response
    assert parse_intent_response('```json\n{"intent": "物流", "confidence": 0.9}\n```') == ("物流", 0.9)

@pytest.mark.asyncio
async def test_intent_node_escalates_to_intent_model(monkeypatch):
    from app.agent import nodes
    from app.agent.workflow import build_workflow

    calls = {"main": 0, "big": 0}

    class _MainLLM:
        async def ainvoke(self, messages, **kw):
            calls["main"] += 1
            return AIMessage(content='{"intent": "订单", "confidence": 0.5}')  # 低置信

    class _BigLLM:
        async def ainvoke(self, messages, **kw):
            calls["big"] += 1
            return AIMessage(content='{"intent": "退款退货", "confidence": 0.9}')  # 重判结果

    monkeypatch.setattr(nodes, "get_llm", lambda: _MainLLM())
    # intent_model 配置:monkeypatch Settings 生效——用节点内读 settings 的方式
    # 实现约定:intent_node 内 s = Settings();若 s.intent_model 非空,
    # 用 ChatOpenAI(model=s.intent_model,...) 构造重判 LLM(测试桩替换
    # 该构造函数,见 Step 3 注释)
    import app.agent.nodes as n
    monkeypatch.setattr(n, "Settings", lambda: _SettingsStub("test-big", 0.7))

    g = build_workflow(checkpointer=InMemorySaver())
    out = await g.ainvoke({"raw_message": "这单能退吗", "conversation_id": 72},
                          {"configurable": {"thread_id": "i1"}})
    # 重判结果覆盖首轮
    intent_rows = [t for t in out["trace"] if t["node"] == "intent"]
    assert intent_rows[0]["payload"]["intent"] == "退款退货"
    assert intent_rows[0]["payload"]["escalated"] is True
    assert calls["main"] == 1 and calls["big"] == 1

class _SettingsStub:
    """测试桩:Settings 两字段。"""
    def __init__(self, intent_model, threshold):
        self.intent_model = intent_model
        self.intent_confidence_threshold = threshold
        # 其余字段给默认,避免属性访问炸
        self.max_agent_steps = 5
        self.max_agent_output_tokens = 800
        self.max_context_tokens = 4096
        self.kb_min_score = 0.55
        self.kb_top_k = 3

@pytest.mark.asyncio
async def test_intent_node_no_escalation_when_conf_high(monkeypatch):
    """主模型高置信 → 不升级,只调一次。"""
    from app.agent import nodes
    from app.agent.workflow import build_workflow

    calls = {"main": 0, "big": 0}

    class _MainLLM:
        async def ainvoke(self, messages, **kw):
            calls["main"] += 1
            return AIMessage(content='{"intent": "物流", "confidence": 0.95}')

    class _BigLLM:
        async def ainvoke(self, messages, **kw):
            calls["big"] += 1
            return AIMessage(content='{"intent": "物流", "confidence": 0.1}')

    monkeypatch.setattr(nodes, "get_llm", lambda: _MainLLM())
    import app.agent.nodes as n
    monkeypatch.setattr(n, "Settings", lambda: _SettingsStub("test-big", 0.7))

    g = build_workflow(checkpointer=InMemorySaver())
    out = await g.ainvoke({"raw_message": "快递到哪了", "conversation_id": 73},
                          {"configurable": {"thread_id": "i2"}})
    intent_rows = [t for t in out["trace"] if t["node"] == "intent"]
    assert intent_rows[0]["payload"]["intent"] == "物流"
    assert intent_rows[0]["payload"]["escalated"] is False
    assert calls["main"] == 1 and calls["big"] == 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_ch06_intent.py -v`
Expected: FAIL(「其他」归位断言失败——当前实现八类外归 None;双层升级用例失败——当前无 intent_node 升级逻辑)

- [ ] **Step 3: Implement INTENT_PROMPT upgrade + parse + intent_node**

`app/prompts/intent.py`:INTENT_LABELS 八类;INTENT_PROMPT 加「其他」定义 + 6 个边界 few-shot(上面 Interfaces 列出的);输出格式 {intent, confidence}。字面花括号 `{{}}` 转义。

`app/agent/nodes.py`:
- `parse_intent_response`:`if intent not in INTENT_LABELS: return "其他", conf`(conf 保留);解析异常仍 (None, None)
- `intent_node(state)`:

```python
async def intent_node(state) -> dict:
    s = Settings()
    resp = await get_llm().ainvoke([
        SystemMessage(content=INTENT_PROMPT.format()),
        HumanMessage(content=state["resolved_query"]),
    ])
    intent, conf = parse_intent_response(resp.content or "")
    escalated = False
    if should_escalate(conf, s.intent_confidence_threshold) and s.intent_model:
        big = ChatOpenAI(model=s.intent_model, base_url=s.base_url, api_key=s.api_key)
        resp2 = await big.ainvoke([
            SystemMessage(content=INTENT_PROMPT.format()),
            HumanMessage(content=state["resolved_query"]),
        ])
        intent2, conf2 = parse_intent_response(resp2.content or "")
        intent, conf, escalated = intent2, conf2, True
    return {
        "intent": intent,
        "intent_confidence": conf,
        "trace": [_trace_row("intent", {"intent": intent, "confidence": conf,
                                        "escalated": escalated})],
    }
```

重判 LLM 构造用 `langchain_openai.ChatOpenAI`(同 get_llm 的工厂模式;测试桩通过 monkeypatch `nodes.ChatOpenAI` 替换——Step 1 用例里只桩了 get_llm 和 Settings,若 ChatOpenAI 构造触网,在实现时改用 `from app.core.llm import get_llm` 工厂加 model 参数的形式,或把构造包成 `_build_intent_llm(s)` 函数供测试 monkeypatch。**实现时二选一,以测试可桩为准**)。

- [ ] **Step 4: Update Ch05 intent tests + run**

`tests/test_ch05_intent.py`:检查现有用例断言——「未知标签 → (None, None)」类断言改为「→ (其他, conf)」;「畸形 → None」不变;八类内标签不变。若测试里直接断言 INTENT_LABELS 长度为 7,更新为 8。

Run: `pytest tests/test_ch06_intent.py tests/test_ch05_intent.py -v`
Expected: 全部 passed(Ch05 用例更新后仍绿)

- [ ] **Step 5: Commit**

```bash
git add app/prompts/intent.py app/agent/nodes.py tests/test_ch06_intent.py tests/test_ch05_intent.py
git commit -m "feat(ch06): T2 intent - 8 labels with 其他, two-tier escalation"
```

### Task 3: 标注评估集 + 评估脚本(纯数据/prompt 类,跑标注代替 TDD)

**Files:**
- Create: `evals/ch06_intent_samples.json`
- Create: `evals/ch06_coref_samples.json`
- Create: `evals/run_ch06_eval.py`

**Interfaces:**
- Produces:
  - `evals/ch06_intent_samples.json`——≥30 条:{message, expected_intent};覆盖七类 + 其他;含验收 1 的多轮序列(物流→退款退货→物流 三轮各一条)+ 边界怪问题(今天天气怎么样/嗯嗯好的/你能干嘛/退货和退款有什么区别→各归位)
  - `evals/ch06_coref_samples.json`——≥10 条:{history: [...turns], message, expected_resolved};含「这个能退吗」+历史→补全、完整问题→原样、多轮指代
  - `evals/run_ch06_eval.py`——复用 run_ch05_intent_eval.py 的骨架(asyncio.run + sys.path insert + 缺 key 优雅 SKIP);读两份 samples,调真实 get_llm()(主模型)跑意图+coref;输出 accuracy 报告到 `evals/reports/ch06_eval.md`(intent 每类准确率、coref 精确率、失败样例列);**coref 用真实 LLM 但 DB/Milvus 不触**(只调 LLM)

- [ ] **Step 1: 造标注集(数据文件,非代码)**

`evals/ch06_intent_samples.json`:30 条,结构:

```json
[
  {"message": "我的快递到哪了", "expected_intent": "物流"},
  {"message": "这单能退吗", "expected_intent": "退款退货"},
  {"message": "猫粮坏了能换吗", "expected_intent": "售后"},
  {"message": "今天天气怎么样", "expected_intent": "其他"},
  {"message": "嗯嗯好的", "expected_intent": "其他"},
  ...(共 30 条,七类每类 3-4 条 + 其他 4-5 条,含多轮场景单条)
]
```

`evals/ch06_coref_samples.json`:10 条,结构:

```json
[
  {"history": ["买了冻干鸡肉粒 1001,已发货"], "message": "这个能退吗", "expected_resolved": "冻干鸡肉粒订单1001能不能退"},
  {"history": [], "message": "猫条多少钱", "expected_resolved": "猫条多少钱"},
  ...(共 10 条)
]
```

- [ ] **Step 2: Write the eval script**

`evals/run_ch06_eval.py`:照 `evals/run_ch05_intent_eval.py` 骨架——`sys.path.insert(0, str(Path(__file__).parent.parent))` + `asyncio.run(main())` + `get_llm()` 无 key 时打印 SKIP 退出码 0;意图段调 intent 的 prompt+parse 逻辑(直接 import parse_intent_response + INTENT_PROMPT,与线上同路径——AGENTS.md 架构边界);coref 段同理用 parse_coref_response + CORE_PROMPT;报告写到 `evals/reports/ch06_eval.md`。

- [ ] **Step 3: Run the eval once(标注集验证,代替 TDD)**

Run: `python evals/run_ch06_eval.py`
Expected: 若无 key → "SKIP" 退出码 0;有 key → 报告生成。**当前 .env 若配额耗尽,如实记 SKIP,复验步骤写进 dev-notes**(Ch05 T8 同款情况)

- [ ] **Step 4: Sanity check samples parse**

Run: `python -c "import json; [json.load(open(f'evals/ch06_{k}_samples.json')) for k in ('intent','coref')]; print('ok')"`
Expected: ok

- [ ] **Step 5: Commit**

```bash
git add evals/ch06_intent_samples.json evals/ch06_coref_samples.json evals/run_ch06_eval.py
git commit -m "feat(ch06): T3 labeled eval sets + eval script (intent 30 / coref 10)"
```

### Task 4: order_inject 节点(订单获取 + 正则提取 + 选择器)

**Files:**
- Modify: `app/tools/ecommerce.py`(+query_recent_orders)
- Modify: `app/agent/nodes.py`(+order_inject_node、extract_order_id)
- Modify: `app/agent/state.py`(+resume_intent/resume_order/resume_query/refund_order/needs_order_select)
- Create: `tests/test_ch06_refund.py`(本文件后续任务追加)

**Interfaces:**
- Consumes: `query_order`(现有 @tool,同步 invoke);`query_recent_orders()`(本任务新增)
- Produces:
  - `def query_recent_orders() -> list[dict]`——普通函数(非 @tool,不进 TOOLS),固定返回 3 单:[{"order_id":"1001","product":"冻干鸡肉粒 100g","amount":59.9,"status":"已发货"}, {"order_id":"1002","product":"猫条组合装 20支","amount":39.9,"status":"已签收"}, {"order_id":"1003","product":"豆腐猫砂 6L","amount":29.9,"status":"已签收"}]
  - `def extract_order_id(query: str) -> str | None`——纯函数;先 `SO\d{8,}`,否则 4–12 位纯数字且不紧邻「元/块/包/件/年/月/折/券/次」;都不中 → None
  - `async def order_inject_node(state) -> dict`——产出 `{refund_order, needs_order_select, trace, ...}`;逻辑(spec §6.4):
    - resume 路径归一(resume_intent/resume_order/resume_query 非空时):resolved_query=resume_query or raw_message、intent 归一(refund→退款退货 / after_sales→售后)、route=resume_intent
    - order_id = resume_order or extract_order_id(resolved_query)
    - order_id 非空 → refund_order = json.loads(query_order.invoke(order_id));trace mode=resume/extracted
    - order_id 空 → needs_order_select=True;发 order_select 帧 {type, route, orders: query_recent_orders()};agent_text=引导话术「请选择要退款的订单」;response_messages=[HumanMessage(raw), AIMessage(引导)];trace mode=selector(本轮经 logging 落库结束——路由走 selector 出口到 logging,T6 接线)
  - State 字段: `resume_intent: str | None`、`resume_order: str | None`、`resume_query: str | None`、`refund_order: dict | None`、`needs_order_select: bool | None`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_ch06_refund.py
from app.agent.nodes import extract_order_id

def test_extract_order_id_plain():
    assert extract_order_id("冻干鸡肉粒 1001 能退吗") == "1001"
    assert extract_order_id("订单 SO20261001001 退款") == "SO20261001001"

def test_extract_order_id_not_price_year_quantity():
    # 撞价格/年份/数量语境不得提取
    assert extract_order_id("59元能退吗") is None
    assert extract_order_id("2025年买的能退吗") is None
    assert extract_order_id("买了2包能退吗") is None
    assert extract_order_id("这个能退吗") is None

def test_query_recent_orders_returns_three_with_1001():
    from app.tools.ecommerce import query_recent_orders
    orders = query_recent_orders()
    assert len(orders) == 3
    assert orders[0]["order_id"] == "1001"
    assert all("order_id" in o and "product" in o for o in orders)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_ch06_refund.py -v`
Expected: FAIL(extract_order_id / query_recent_orders 不存在)

- [ ] **Step 3: Implement extract_order_id + query_recent_orders**

`app/tools/ecommerce.py` 追加(普通函数,不进 TOOLS):

```python
def query_recent_orders() -> list[dict]:
    """当前会话最近订单(演示数据,固定 3 单含 1001)。"""
    return [
        {"order_id": "1001", "product": "冻干鸡肉粒 100g", "amount": 59.9, "status": "已发货"},
        {"order_id": "1002", "product": "猫条组合装 20支", "amount": 39.9, "status": "已签收"},
        {"order_id": "1003", "product": "豆腐猫砂 6L", "amount": 29.9, "status": "已签收"},
    ]
```

`app/agent/nodes.py` 追加(import re):

```python
_SO_RE = re.compile(r"SO\d{8,}")
_NUM_RE = re.compile(r"\b\d{4,12}\b")
_EXCLUDE_NEIGHBORS = ("元", "块", "包", "件", "年", "月", "折", "券", "次")

def extract_order_id(query: str) -> str | None:
    """订单号提取:SO\d{8,} 或 4-12 位纯数字且不紧邻价格/年份/数量语境。"""
    m = _SO_RE.search(query)
    if m:
        return m.group(0)
    for m in _NUM_RE.finditer(query):
        window = query[max(0, m.start() - 1): m.end() + 1]
        if any(w in window for w in _EXCLUDE_NEIGHBORS):
            continue
        return m.group(0)
    return None
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_ch06_refund.py -v`
Expected: 3 passed

- [ ] **Step 5: Write order_inject_node tests + implement**

T4 阶段 order_inject 尚未进图——节点级测试直接调节点函数(进图后的全链断言在 T6 的 test_refund_full_chain_with_history_completion 与 test_resume_goes_directly_to_refund_path 里):

```python
# tests/test_ch06_refund.py 追加
import pytest
from langchain_core.messages import AIMessage, HumanMessage

@pytest.mark.asyncio
async def test_order_inject_resume_with_order_node_level():
    from app.agent.nodes import order_inject_node
    out = await order_inject_node({
        "raw_message": "已选择订单 1001",
        "resume_intent": "refund", "resume_order": "1001",
        "resume_query": "冻干鸡肉粒 1001 能不能退",
    })
    assert out["route"] == "refund"
    assert out["intent"] == "退款退货"
    assert out["resolved_query"] == "冻干鸡肉粒 1001 能不能退"
    assert out["refund_order"]["order_id"] == "1001"
    assert out["needs_order_select"] is False
    assert out["trace"][0]["payload"]["mode"] == "resume"

@pytest.mark.asyncio
async def test_order_inject_extract_from_query_node_level():
    from app.agent.nodes import order_inject_node
    out = await order_inject_node({
        "raw_message": "冻干鸡肉粒 1001 能退吗",
        "resolved_query": "冻干鸡肉粒 1001 能退吗",
    })
    assert out["refund_order"]["order_id"] == "1001"
    assert out["needs_order_select"] is False
    assert out["trace"][0]["payload"]["mode"] == "extracted"

@pytest.mark.asyncio
async def test_order_inject_missing_order_emits_selector():
    """缺订单号:needs_order_select + 引导话术 + response_messages(节点级)。
    帧内容断言在 T6 接线后的 astream 用例(test_chat_order_select_frame_then_resume)。"""
    from app.agent.nodes import order_inject_node
    out = await order_inject_node({
        "raw_message": "这个能退吗",
        "resolved_query": "这个能退吗",
    })
    assert out["needs_order_select"] is True
    assert out["refund_order"] is None
    assert out["agent_text"] == "请选择要退款的订单"
    assert [m.content for m in out["response_messages"]] == ["这个能退吗", "请选择要退款的订单"]
    assert out["trace"][0]["payload"]["mode"] == "selector"
```

实现 `order_inject_node`(app/agent/nodes.py):

```python
ORDER_GUIDE_TEXT = "请选择要退款的订单"

async def order_inject_node(state) -> dict:
    from langgraph.config import get_stream_writer
    from app.tools.ecommerce import query_order, query_recent_orders

    resolved = state.get("resume_query") or state.get("resolved_query") or state["raw_message"]
    out: dict = {"resolved_query": resolved, "trace": []}
    if state.get("resume_intent"):
        out["route"] = state["resume_intent"]
        out["intent"] = "退款退货" if state["resume_intent"] == "refund" else "售后"
    order_id = state.get("resume_order") or extract_order_id(resolved)
    mode = "resume" if state.get("resume_order") else "extracted"
    if order_id:
        data = json.loads(query_order.invoke(order_id))
        out["refund_order"] = data
        out["needs_order_select"] = False
        out["trace"].append(_trace_row("order_inject", {"mode": mode, "order_id": order_id}))
        return out
    # 缺订单号:选择器
    out["needs_order_select"] = True
    orders = query_recent_orders()
    try:
        get_stream_writer()({"type": "order_select",
                             "route": out.get("route", "refund"), "orders": orders})
    except Exception:
        pass  # 节点级调用无图上下文时 writer 不可用,跳过发帧
    out["agent_text"] = ORDER_GUIDE_TEXT
    out["response_messages"] = [
        HumanMessage(content=state["raw_message"]),
        AIMessage(content=ORDER_GUIDE_TEXT),
    ]
    out["trace"].append(_trace_row("order_inject", {"mode": "selector", "orders": len(orders)}))
    return out
```

- [ ] **Step 6: Run test to verify it passes**

Run: `pytest tests/test_ch06_refund.py -v`
Expected: 6 passed

- [ ] **Step 7: Commit**

```bash
git add app/tools/ecommerce.py app/agent/nodes.py app/agent/state.py tests/test_ch06_refund.py
git commit -m "feat(ch06): T4 order_inject - resume/extract/selector, query_recent_orders"
```

### Task 5: policy_search 节点(扩写 + 多查询检索 + 去重合并)

**Files:**
- Create: `app/prompts/expand_prompt.py`
- Modify: `app/agent/nodes.py`(+policy_search_node、parse_expand_response、merge_hits)
- Modify: `app/agent/state.py`(+refund_policy、expansion_queries)
- Modify: `tests/test_ch06_refund.py`

**Interfaces:**
- Consumes: `hybrid_search`(签名 `hybrid_search(query, top_k=None, *, milvus=None, embed=None, rerank_fn=None, ...)`);`rerank`(app.knowledge.reranker);get_llm(扩写用主模型,非双层)
- Produces:
  - `QUERY_EXPAND_PROMPT: PromptTemplate`——扩写器角色;把问题泛化成 ≤3 条侧重不同的检索查询(政策条款角度);intent 焦点词注入(退款退货→退款政策条款;售后→售后条款);输出 {queries: [...]};few-shot 一个
  - `def parse_expand_response(text) -> list[str] | None`——剥围栏/取 {...};queries 非空截前 3;失败 → None
  - `def merge_hits(hit_lists: list[list[dict]]) -> list[dict]`——纯函数;chunk_id 优先去重(id 次之),保首次出现顺序
  - `async def policy_search_node(state) -> dict`——产出 `{refund_policy, expansion_queries, trace}`;逻辑(spec §6.5):base=rewritten_query or resolved_query;扩写失败 → [base];各查询 hybrid_search(top_k=3, rerank_fn=rerank)循环,RetrievalUnavailable/异常 → 该查询跳过;merge_hits 合并;trace {queries, merged, max_score(score_is_rrf 行不参与)}

- [ ] **Step 1: Write the failing test**

```python
# tests/test_ch06_refund.py 追加
from app.agent.nodes import merge_hits, parse_expand_response

def test_merge_hits_dedup_by_chunk_id_preserves_order():
    a = [{"chunk_id": 1, "id": 1, "score": 0.9}, {"chunk_id": 2, "id": 2, "score": 0.8}]
    b = [{"chunk_id": 1, "id": 1, "score": 0.85}, {"chunk_id": 3, "id": 3, "score": 0.7}]
    merged = merge_hits([a, b])
    assert [h["chunk_id"] for h in merged] == [1, 2, 3]  # 重复保首次位置

def test_merge_hits_fallback_id_when_no_chunk_id():
    a = [{"id": 10, "score": 0.5}]
    b = [{"id": 10, "score": 0.6}, {"id": 11, "score": 0.4}]
    merged = merge_hits([a, b])
    assert [h["id"] for h in merged] == [10, 11]

def test_parse_expand_response():
    assert parse_expand_response('{"queries": ["a", "b"]}') == ["a", "b"]
    assert parse_expand_response('```json\n{"queries": ["a"]}\n```') == ["a"]
    assert parse_expand_response("不是JSON") is None
    assert parse_expand_response('{"queries": []}') is None
    assert len(parse_expand_response('{"queries": ["a","b","c","d"]}')) == 3  # 截断

@pytest.mark.asyncio
async def test_policy_search_expand_and_merge(monkeypatch):
    from app.agent import nodes
    from langchain_core.messages import AIMessage

    class _ExpandLLM:
        async def ainvoke(self, messages, **kw):
            return AIMessage(content='{"queries": ["订单1001退款政策", "订单1001退款条件 时效"]}')

    def _fake_search(q, **k):
        if q == "订单1001退款政策":
            return [{"chunk_id": 11, "id": 11, "score": 0.9, "question": "q1", "answer": "a1"}]
        return [{"chunk_id": 11, "id": 11, "score": 0.85, "question": "q1", "answer": "a1"},
                {"chunk_id": 22, "id": 22, "score": 0.8, "question": "q2", "answer": "a2"}]

    monkeypatch.setattr(nodes, "get_llm", lambda: _ExpandLLM())
    monkeypatch.setattr(nodes, "hybrid_search", _fake_search)

    from app.agent.nodes import policy_search_node
    out = await policy_search_node({
        "resolved_query": "订单 1001 能不能退", "intent": "退款退货",
    })
    assert [h["chunk_id"] for h in out["refund_policy"]] == [11, 22]
    assert out["expansion_queries"] == ["订单1001退款政策", "订单1001退款条件 时效"]
    assert out["trace"][0]["payload"]["merged"] == 2

@pytest.mark.asyncio
async def test_policy_search_llm_failure_single_query(monkeypatch):
    from app.agent import nodes
    from app.agent.nodes import policy_search_node

    class _BrokenLLM:
        async def ainvoke(self, messages, **kw):
            raise RuntimeError("扩写端点炸")

    monkeypatch.setattr(nodes, "get_llm", lambda: _BrokenLLM())
    monkeypatch.setattr(nodes, "hybrid_search", lambda q, **k: [])

    out = await policy_search_node({
        "resolved_query": "订单 1001 能不能退", "intent": "退款退货",
    })
    # 单查询降级 + 空结果原样继续(不抛)
    assert out["refund_policy"] == []
    assert out["expansion_queries"] == ["订单 1001 能不能退"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_ch06_refund.py -v`
Expected: FAIL(merge_hits/parse_expand_response/policy_search_node 不存在)

- [ ] **Step 3: Implement QUERY_EXPAND_PROMPT + parse + merge + policy_search_node**

`app/prompts/expand_prompt.py`:QUERY_EXPAND_PROMPT——角色(检索查询扩写器)、任务(把问题泛化成 ≤3 条侧重不同的检索查询,政策条款角度:退款条件/时效/流程/例外)、intent 焦点注入(占位符 {intent})、约束(最多 3 条含原查询、不改写用户问题)、few-shot(「1001 能退吗」→ ["订单 1001 退款政策","订单 1001 退款条件 时效","退款流程 申请步骤"])、输出 {queries:[...]}(字面花括号 `{{}}` 转义)

`app/agent/nodes.py`:

```python
def parse_expand_response(text: str) -> list[str] | None:
    if not text or not text.strip():
        return None
    body = text.strip()
    if "```" in body:
        body = body.split("```")[1] if body.count("```") >= 2 else body
        body = body.strip()
        if body.lower().startswith("json"):
            body = body[4:].strip()
    start, end = body.find("{"), body.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(body[start:end + 1])
    except (json.JSONDecodeError, ValueError):
        return None
    queries = data.get("queries")
    if not isinstance(queries, list) or not queries:
        return None
    return [str(q) for q in queries[:3]]

def merge_hits(hit_lists: list[list[dict]]) -> list[dict]:
    seen: set = set()
    merged: list[dict] = []
    for hits in hit_lists:
        for h in hits:
            key = h.get("chunk_id")
            if key is None:
                key = ("id", h.get("id"))
            if key in seen:
                continue
            seen.add(key)
            merged.append(h)
    return merged

async def policy_search_node(state) -> dict:
    base = state.get("rewritten_query") or state.get("resolved_query") or state["raw_message"]
    intent = state.get("intent")
    try:
        resp = await get_llm().ainvoke([
            SystemMessage(content=QUERY_EXPAND_PROMPT.format(intent=intent or "退款退货")),
            HumanMessage(content=base),
        ])
        queries = parse_expand_response(resp.content or "") or [base]
    except Exception:
        queries = [base]
    hit_lists = []
    for q in queries:
        try:
            hit_lists.append(hybrid_search(q, top_k=3, rerank_fn=rerank))
        except RetrievalUnavailable:
            continue
        except Exception:
            continue
    merged = merge_hits(hit_lists)
    max_score = max((float(h.get("score") or 0.0) for h in merged
                     if not h.get("score_is_rrf")), default=None)
    return {
        "refund_policy": merged,
        "expansion_queries": queries,
        "trace": [_trace_row("policy_search", {
            "queries": queries, "merged": len(merged), "max_score": max_score})],
    }
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_ch06_refund.py -v`
Expected: 全部 passed

- [ ] **Step 5: Commit**

```bash
git add app/prompts/expand_prompt.py app/agent/nodes.py app/agent/state.py tests/test_ch06_refund.py
git commit -m "feat(ch06): T5 policy_search - query expansion, multi-search merge"
```

### Task 6: agent_refund 节点 + 图接线 + /chat resume

**Files:**
- Modify: `app/agent/nodes.py`(+agent_refund_node)
- Modify: `app/agent/workflow.py`(START 条件边、route_next 退款出口、order_inject 条件边、三节点注册)
- Modify: `app/schemas/chat.py` + `app/api/chat.py`(ChatRequest + resume 三字段)
- Modify: `tests/test_ch05_workflow.py`(route_next 新出口)
- Modify: `tests/test_ch06_refund.py`(resume 全链用例)

**Interfaces:**
- Consumes: `run_agent_loop`(签名:`async def run_agent_loop(*, llm, tools, history, query, evidence, writer, max_steps, max_output_tokens, context_budget) -> tuple[str, list[dict], list]`);TOOLS(C9 只读四件套)
- Produces:
  - `async def agent_refund_node(state) -> dict`——固定问法(R11):`f"订单 {order_id}(商品 {product})状态 {status},用户问:能不能退。请根据政策条款判断这一单能不能退,给出可否结论与操作指引"`;调 run_agent_loop(tools=TOOLS, history=state["messages"], evidence=state["refund_policy"], writer=get_stream_writer());返回 {agent_text, agent_steps, response_messages, handoff_options, trace:{steps}}
  - workflow:`def start_next(state)`——resume_intent ∈ {refund, after_sales} → order_inject;否则 coref。`def route_next(state)` 加 refund/after_sales → order_inject。`def order_inject_next(state)`——needs_order_select → logging;否则 policy_search。三节点 add_node;edge:START 条件边(start_next)、route 条件边(route_next,加 mapping)、order_inject 条件边(order_inject_next)、policy_search → agent_refund → logging
  - ChatRequest:`resume_intent: str | None = None`、`resume_order: str | None = None`、`resume_query: str | None = None`;chat.py 图输入加三字段

- [ ] **Step 1: Write the failing test**

```python
# tests/test_ch06_refund.py 追加
@pytest.mark.asyncio
async def test_refund_full_chain_with_history_completion(monkeypatch):
    """验收 3:这个能退吗 → coref 补全指代 → 退款子流程拿订单和政策 → agent 判断。"""
    from app.agent import nodes
    from langchain_core.messages import AIMessage, AIMessageChunk
    from langgraph.checkpoint.memory import InMemorySaver
    from app.agent.workflow import build_workflow

    class _DualLLM:
        """双兼容桩:coref/扩写走 ainvoke,agent 走 astream/bind_tools。"""
        def bind_tools(self, tools, **kw):
            return self
        async def astream(self, messages, **kw):
            yield AIMessageChunk(content="这一单已发货,根据政策可以申请退货,我已为您生成退货指引。")
        async def ainvoke(self, messages, **kw):
            sys_text = str(messages[0]) if messages else ""
            if "指代" in sys_text:
                return AIMessage(content='{"resolved_query": "冻干鸡肉粒订单1001能不能退", "rewritten_query": "订单1001退款条件"}')
            if "扩写" in sys_text:
                return AIMessage(content='{"queries": ["订单1001退款政策"]}')
            return AIMessage(content='{"intent": "退款退货", "confidence": 0.95}')

    monkeypatch.setattr(nodes, "get_llm", lambda: _DualLLM())
    monkeypatch.setattr(nodes, "hybrid_search", lambda q, **k: [
        {"chunk_id": 31, "id": 31, "score": 0.88, "question": "退货政策", "answer": "已发货订单可申请退货"}])

    g = build_workflow(checkpointer=InMemorySaver())
    out = await g.ainvoke({"raw_message": "这个能退吗", "conversation_id": 100},
                          {"configurable": {"thread_id": "f1"}})
    node_names = [t["node"] for t in out["trace"]]
    assert node_names == ["coref", "intent", "route", "order_inject",
                          "policy_search", "agent_refund", "logging"]
    assert out["refund_order"]["order_id"] == "1001"
    assert out["refund_policy"] and out["refund_policy"][0]["chunk_id"] == 31
    assert "退货" in out["agent_text"]

@pytest.mark.asyncio
async def test_resume_goes_directly_to_refund_path(monkeypatch):
    """验收 4 恢复段:resume 请求直达 order_inject,不重跑 coref/intent。"""
    from app.agent import nodes
    from langchain_core.messages import AIMessageChunk
    from langgraph.checkpoint.memory import InMemorySaver
    from app.agent.workflow import build_workflow

    class _RefundAgentLLM:
        def bind_tools(self, tools, **kw):
            return self
        async def astream(self, messages, **kw):
            yield AIMessageChunk(content="可以退,已为您生成退货单。")

    monkeypatch.setattr(nodes, "get_llm", lambda: _RefundAgentLLM())
    monkeypatch.setattr(nodes, "hybrid_search", lambda q, **k: [
        {"chunk_id": 41, "id": 41, "score": 0.9, "question": "q", "answer": "a"}])

    g = build_workflow(checkpointer=InMemorySaver())
    out = await g.ainvoke({
        "raw_message": "已选择订单 1001", "conversation_id": 101,
        "resume_intent": "refund", "resume_order": "1001",
        "resume_query": "冻干鸡肉粒 1001 能不能退",
    }, {"configurable": {"thread_id": "f2"}})
    node_names = [t["node"] for t in out["trace"]]
    assert "coref" not in node_names and "intent" not in node_names
    assert node_names[0] == "order_inject"
    assert "agent_refund" in node_names
    assert out["refund_order"]["order_id"] == "1001"

def test_route_next_refund_exits():
    from app.agent.workflow import route_next
    assert route_next({"route": "refund"}) == "order_inject"
    assert route_next({"route": "after_sales"}) == "order_inject"

@pytest.mark.asyncio
async def test_chat_order_select_frame_then_resume(monkeypatch):
    """验收 4 端到端(TestClient):缺订单号 → order_select 帧 → resume 走完子流程。"""
    from fastapi.testclient import TestClient
    from app.main import app
    from langchain_core.messages import AIMessageChunk

    class _RefundAgentLLM:
        def bind_tools(self, tools, **kw):
            return self
        async def astream(self, messages, **kw):
            yield AIMessageChunk(content="可以退,已为您生成退货单。")

    monkeypatch.setattr("app.agent.nodes.get_llm", lambda: _RefundAgentLLM())
    monkeypatch.setattr("app.agent.nodes.hybrid_search", lambda q, **k: [
        {"chunk_id": 51, "id": 51, "score": 0.9, "question": "q", "answer": "a"}])

    with TestClient(app) as cl:
        r1 = cl.post("/chat", json={"session_id": "sel1", "message": "这个能退吗"})
        frames = [json.loads(l[6:]) for l in r1.text.splitlines()
                  if l.startswith("data: ") and "[DONE]" not in l]
        os_frames = [f for f in frames if f.get("type") == "order_select"]
        assert os_frames and len(os_frames[0]["orders"]) == 3
        r2 = cl.post("/chat", json={
            "session_id": "sel1", "message": "已选择订单 1001",
            "resume_intent": "refund", "resume_order": "1001",
            "resume_query": "这个能退吗"})
        frames2 = [json.loads(l[6:]) for l in r2.text.splitlines()
                   if l.startswith("data: ") and "[DONE]" not in l]
        assert any(f.get("type") == "content" for f in frames2)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_ch06_refund.py::test_route_next_refund_exits -v`
Expected: FAIL(route_next 不认识 refund)

- [ ] **Step 3: Implement agent_refund_node**

`app/agent/nodes.py` 追加:

```python
async def agent_refund_node(state) -> dict:
    from langgraph.config import get_stream_writer

    from app.agent.agent_loop import run_agent_loop
    from app.tools.registry import TOOLS

    order = state.get("refund_order") or {}
    query = (f"订单 {order.get('order_id', '?')}(商品 {order.get('product', '?')})"
             f"状态 {order.get('status', '?')},用户问:能不能退。请根据政策条款判断"
             f"这一单能不能退,给出可否结论与操作指引")
    text, steps, response_messages = await run_agent_loop(
        llm=get_llm(),
        tools=TOOLS,
        history=state.get("messages") or [],
        query=query,
        evidence=state.get("refund_policy") or [],
        writer=get_stream_writer(),
        max_steps=settings.max_agent_steps,
        max_output_tokens=settings.max_agent_output_tokens,
        context_budget=settings.max_context_tokens,
    )
    handoff_options = _scan_handoff(text)
    if handoff_options:
        get_stream_writer()({"type": "handoff", "options": handoff_options})
    return {
        "agent_text": text,
        "agent_steps": steps,
        "response_messages": response_messages,
        "handoff_options": handoff_options,
        "trace": [_trace_row("agent_refund", {"steps": len(steps)})],
    }
```

- [ ] **Step 4: Wire workflow + ChatRequest**

`app/agent/workflow.py`:

```python
def start_next(state: AgentState) -> str:
    if state.get("resume_intent") in ("refund", "after_sales"):
        return "order_inject"
    return "coref"

def route_next(state: AgentState) -> str:
    route = state.get("route")
    if route in ("chitchat", "complaint"):
        return "logging"
    if route in ("refund", "after_sales"):
        return "order_inject"
    if route == "knowledge":
        return "retrieval"
    return "agent"

def order_inject_next(state: AgentState) -> str:
    return "logging" if state.get("needs_order_select") else "policy_search"
```

build_workflow 内加(动手前 Context7 查 add_conditional_edges 1.x mapping 形态):

```python
builder.add_node("order_inject", nodes.order_inject_node)
builder.add_node("policy_search", nodes.policy_search_node)
builder.add_node("agent_refund", nodes.agent_refund_node)
builder.add_conditional_edges(START, start_next, {"order_inject": "order_inject", "coref": "coref"})
builder.add_conditional_edges("route", route_next, {
    "logging": "logging", "order_inject": "order_inject",
    "retrieval": "retrieval", "agent": "agent"})
builder.add_conditional_edges("order_inject", order_inject_next, {
    "logging": "logging", "policy_search": "policy_search"})
builder.add_edge("policy_search", "agent_refund")
builder.add_edge("agent_refund", "logging")
```

`app/schemas/chat.py` + `app/api/chat.py`:ChatRequest 加三字段;chat.py 图输入:

```python
{"raw_message": req.message, "conversation_id": conversation_id,
 "resume_intent": req.resume_intent, "resume_order": req.resume_order,
 "resume_query": req.resume_query}
```

- [ ] **Step 5: Update Ch05 tests + run all**

`tests/test_ch05_workflow.py`:test_route_next_all_exits 补:

```python
assert route_next({"route": "refund"}) == "order_inject"
assert route_next({"route": "after_sales"}) == "order_inject"
```

Run: `pytest tests/test_ch06_refund.py tests/test_ch05_workflow.py tests/test_ch05_agent.py -v`
Expected: 全部 passed(全链/resume/TestClient 四用例 + Ch05 回归)

- [ ] **Step 6: Commit**

```bash
git add app/agent/nodes.py app/agent/workflow.py app/schemas/chat.py app/api/chat.py tests/test_ch06_refund.py tests/test_ch05_workflow.py
git commit -m "feat(ch06): T6 agent_refund + graph wiring + /chat resume protocol"
```

### Task 7: 前端配套(订单卡片 + 退款表单,Vibe Coding 豁免流程直接做)

**Files:**
- Modify: `static/index.html`

**Interfaces:**
- Consumes: SSE 帧 order_select({type, route, orders:[{order_id,product,amount,status}]});resume 请求(POST /chat,body {session_id, message, resume_intent, resume_order, resume_query});/tickets(POST,body {session_id, description, ticket_type:"refund"})
- Produces:
  - `renderOrderCards(bubble, frame)`——收到 order_select 帧在聊天流渲染订单卡片(order_id/product/amount/status),点击 → 发 resume 请求(resume_intent=frame.route、resume_order=order_id、resume_query=最近用户消息原文);点选后卡片锁定不可重复点
  - 退款表单弹层:`showRefundForm(order_id)`——订单号只读、退款原因固定类目下拉(质量问题/尺寸不符/不喜欢/发错货/其他)、确认 → POST /tickets(ticket_type=refund, description=「订单 {order_id} 退款申请:{原因}」)→ 回「退款申请已提交,工单号 #N」
  - 「申请退款」按钮挂在哪:agent_refund 输出含退款结论时,在 agent 气泡下挂「申请退款」按钮(点开表单)

- [ ] **Step 1: 实现订单卡片渲染**

`static/index.html`:streamChat 的 onFrame 分发加 order_select 分支:

```javascript
else if (obj.type === "order_select") onFrame({ orderSelect: obj });
```

在流式回调处加 renderOrderCards(bubble, frame):卡片容器(订单号/商品/金额/状态),每张卡可点;点击 → 锁全部卡片 → 发 resume 请求(streamChat("已选择订单 " + order_id, ..., 携带 resume 参数))。

- [ ] **Step 2: 实现退款表单弹层**

加 showRefundForm(order_id):overlay 表单(订单号只读 input、退款原因 select 五项、确认/取消按钮);确认 → fetch POST /tickets → 结果气泡「退款申请已提交,工单号 #N」。

- [ ] **Step 3: 「申请退款」按钮挂载**

agent_refund 的 content 帧后:若 stream 文本含「退货」或「退款」且会话处于退款上下文(可用 session 状态标记),在气泡下挂「申请退款」按钮(onclick → showRefundForm(orderId)——orderId 从最近的 order_select 选择或 session 状态取)。

- [ ] **Step 4: node 语法校验 + 人工演示**

Run: `node --check static/index.html 2>&1 | head -5`——JS 内联在 HTML 里,node --check 不适用;改用提取 script 段校验:`python -c "import re; src=open('static/index.html').read(); js=re.findall(r'<script>(.*?)</script>', src, re.S)[0]; print(len(js))"` 确认提取正常。
人工演示:uvicorn 起服务,浏览器走验收 4 全链路(缺订单号 → 卡片 → 点选 → 子流程 → 申请退款)。

- [ ] **Step 5: Commit**

```bash
git add static/index.html
git commit -m "feat(ch06): T7 frontend - order cards + refund form (vibe coding)"
```

### Task 8: e2e 验收 + 回归 + 交付报告

**Files:**
- Create: `evals/reports/ch06_acceptance.md`
- Modify: `dev-notes/ch06.md`

**Interfaces:**
- 验收四条全部映射(R15–R17 + 前端人工演示):

- [ ] **Step 1: 跑全量回归**

Run: `pytest`(全量)
Expected: Ch05 全部绿 + Ch06 新测试绿;若 Ch05 用例因八类标签/路由表受影响,当场修(改断言不改实现语义——八类/退款路由是本章需求本身)

- [ ] **Step 2: 跑标注评估集(真实端点)**

Run: `python evals/run_ch06_eval.py`
Expected: 有 key → 报告生成;无 key/配额耗尽 → SKIP 退出码 0,如实记录

- [ ] **Step 3: 写验收报告 evals/reports/ch06_acceptance.md**

报告结构:验收四条逐条(机器证据:哪些测试钉的 + 真实端点评估结果);功能演示命令;dev-notes 路径。如实记录配额 SKIP 情况(若有)。

- [ ] **Step 4: dev-notes 追记阶段 3-5 + Commit**

dev-notes/ch06.md 按工作要求补记各任务完成情况(四样:关键原话/产出/纠偏/翻车)。

```bash
git add evals/reports/ch06_acceptance.md dev-notes/ch06.md
git commit -m "docs(ch06): T8 acceptance report + dev-notes"
```

## Execution Handoff

计划自审:spec 全覆盖(R1-R18 逐条映射到任务);步骤粒度(每步一个可执行动作);类型一致(函数名/字段名前后一致);Review Focus 五条全部钉到任务测试。执行方式按用户要求:混合执行——后端/prompt/数据走 TDD 全流程,前端 Vibe 直接做,纯数据类用标注集验证代替 TDD。
