# Ch01 电商智能客服(纯对话)Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: 用 `superpowers:executing-plans`(推荐,本会话内实现)或 `superpowers:subagent-driven-development` 逐任务实现。步骤用 checkbox(`- [ ]`)跟踪。

**Goal:** 跑通电商智能客服的纯对话内核——多轮 SSE 流式对话 + PromptTemplate 管 System Prompt + 结构化售后提取 + 最简 token 预算上下文。

**Architecture:** FastAPI 提供 `/chat`(SSE 流式)、`/extract`(结构化)、`/health`;后端无关模型层 `get_llm()` 用 `ChatOpenAI` 指 `.env` 的 `base_url`/`model`/`api_key`;内存 `SessionStore` 按 `session_id` 存历史并按 token 预算裁剪;`with_structured_output(AfterSales)` 做售后字段提取。

**Tech Stack:** Python 3.11+ · FastAPI · LangChain(`langchain-openai`、`langchain-core`)· Pydantic v2 / pydantic-settings · httpx · pytest + pytest-asyncio。

**Spec:** `docs/ch01-spec.md`(本计划从它论证,执行者两者都读)

## Global Constraints
- 技术栈定死:Python + FastAPI + LangChain,不自行更换。
- 模型直连上游、统一 OpenAI 协议;`BASE_URL` / `MODEL_NAME` / `API_KEY` 全在 `.env`;后端可换(GPT/Claude/DeepSeek/Ollama)只靠改 `.env`。
- 涉及 FastAPI / LangChain / pydantic 的 API 写法,**写码前先用 Context7 查最新文档核实签名**,不凭记忆写(需求要求 3)。
- 会话存内存、不持久化;进程重启即清空(最简版)。
- 回复用中文;标识符优先英文,保留中文注释。
- token 估算用 `len(text)//4`;预算默认 `4096`。

## Review Focus
spec 没写、但用这个系统的人最容易踩、且无任务测试直接覆盖的输入 / 失败模式(最可能先咬人的排前)。每行在对应任务的步骤里补一个钉住它的测试。
1. **单条用户消息本身超 token 预算** → 当轮问题必须保留(最新一轮恒留),不能裁成空。→ Task 2
2. **session_id 缺省 / 复用** → 缺省自动生成;同 id 连续请求接住历史,不同 id 互不串。→ Task 2
3. **上游报错 / 空流** → SSE 给出可判定的错误 + 结束信号,不挂起。→ Task 4
4. **结构化字段缺失** → 无订单号时 `order_id` 为 `null`(不编造)、`request_type` 兜底“其他”、不崩。→ Task 5
5. **SSE 客户端中途断连** → 生成器优雅收尾,不留半截状态。→ Task 4

---

### Task 1: 脚手架 + 模型配置层(后端无关)

**Files:**
- Create: `app/__init__.py`、`app/core/__init__.py`、`app/core/config.py`、`app/core/llm.py`
- Create: `requirements.txt`、`.env.example`、`.gitignore`(补上此前被审批拦下那个)、`pytest.ini`
- Test: `tests/__init__.py`、`tests/test_llm.py`

**Interfaces:**
- Consumes: `.env` 的 `BASE_URL` / `MODEL_NAME` / `API_KEY` / `MAX_CONTEXT_TOKENS`(默认 4096)
- Produces:
  - `get_llm() -> ChatOpenAI`(`app/core/llm.py`)—— 后续所有任务取模型的唯一入口
  - `settings: Settings`(`app/core/config.py`)—— 字段 `base_url` / `model_name` / `api_key` / `max_context_tokens:int`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_llm.py
def test_get_llm_reads_env(monkeypatch):
    monkeypatch.setenv("BASE_URL", "https://api.example.com/v1")
    monkeypatch.setenv("MODEL_NAME", "test-model")
    monkeypatch.setenv("API_KEY", "sk-test")
    from app.core.llm import get_llm
    llm = get_llm()
    assert type(llm).__name__ == "ChatOpenAI"
    assert llm.model_name == "test-model"
```

- [ ] **Step 2: 跑,确认失败**
Run: `pytest tests/test_llm.py::test_get_llm_reads_env -v`
Expected: FAIL,`ModuleNotFoundError: No module named 'app'`

- [ ] **Step 3: 实现 `app/core/config.py` 与 `app/core/llm.py`**
先 Context7 核实 `ChatOpenAI` 构造参数(`model`/`base_url`/`api_key`)与 `pydantic-settings` 用法。
- `config.py`:`class Settings(BaseSettings)` 含 4 字段,`model_config = SettingsConfigDict(env_file=".env")`;模块级 `settings = Settings()`。
- `llm.py`:`def get_llm() -> ChatOpenAI: return ChatOpenAI(model=settings.model_name, base_url=settings.base_url, api_key=settings.api_key)`。
- `.env.example`:四行占位;`requirements.txt`:fastapi、uvicorn、langchain-openai、langchain-core、pydantic-settings、httpx、pytest、pytest-asyncio。
- 注意 `ChatOpenAI` 存模型名的属性可能是 `model_name` 或 `model`,以 Context7 结果为准,测试断言同步。

- [ ] **Step 4: 跑,确认通过**
Run: `pytest tests/test_llm.py -v`
Expected: PASS

- [ ] **Step 5: 提交**
```bash
git add app/ tests/ requirements.txt .env.example .gitignore pytest.ini
git commit -m "chore: scaffold project + backend-agnostic LLM config"
```

### Task 2: 多轮上下文(SessionStore + token 预算裁剪)

**Files:**
- Create: `app/context/__init__.py`、`app/context/session.py`
- Test: `tests/test_session.py`

**Interfaces:**
- Consumes: `langchain_core.messages`(`SystemMessage`/`HumanMessage`/`AIMessage`/`BaseMessage`)
- Produces:
  - `estimate_tokens(messages: list[BaseMessage]) -> int`
  - `trim_to_budget(messages: list[BaseMessage], budget: int) -> list[BaseMessage]`
  - `class SessionStore`:`append(session_id: str, user: str, assistant: str) -> None`、`get_messages(session_id: str) -> list[BaseMessage]`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_session.py
from langchain_core.messages import SystemMessage, HumanMessage
from app.context.session import SessionStore, trim_to_budget

def test_trim_keeps_system_and_latest():
    msgs = [SystemMessage("SYS")] + [HumanMessage(f"q{i}"), AIMessage(f"a{i}") for i in range(20)]
    out = trim_to_budget(msgs, budget=10)
    assert out[0] == msgs[0]          # system 恒留
    assert out[-1] == msgs[-1]        # 最新一轮恒留
    assert len(out) < len(msgs)       # 确实裁了

def test_trim_preserves_latest_long_message():   # Review Focus 1
    long = "x" * 1000                 # 单条就超预算
    out = trim_to_budget([SystemMessage("SYS"), HumanMessage(long)], budget=10)
    assert out[-1].content == long    # 当轮问题不丢

def test_session_isolation():                                  # Review Focus 2
    s = SessionStore()
    s.append("s1", "hi", "hello")
    s.append("s2", "yo", "hey")
    assert [m.content for m in s.get_messages("s1")] == ["hi", "hello"]
```

- [ ] **Step 2: 跑,确认失败**
Run: `pytest tests/test_session.py -v`
Expected: FAIL,`ModuleNotFoundError: No module named 'app.context'`

- [ ] **Step 3: 实现 `app/context/session.py`**
- `estimate_tokens`:`sum(len(m.content)//4 for m in messages)`。
- `trim_to_budget`:恒留 `messages[0]`(若是 SystemMessage);其余从**末尾往前**累加,超过 `budget - system_tokens` 就停;若最后一条本身超预算,至少保留它(恒留最新)。返回 `[system?] + 保留后缀`。
- `SessionStore`:`dict[str, list[BaseMessage]]`;`append` 把 user/assistant 存成 `HumanMessage`/`AIMessage`;`get_messages` 返回该 id 的列表(没有则空)。

- [ ] **Step 4: 跑,确认通过**
Run: `pytest tests/test_session.py -v`
Expected: PASS

- [ ] **Step 5: 提交**
```bash
git add app/context/ tests/test_session.py
git commit -m "feat: in-memory session store + token-budget trimming"
```

### Task 3: Prompt 管理(System Prompt)

**Files:**
- Create: `app/prompts/__init__.py`、`app/prompts/system.py`
- Test: `tests/test_prompts.py`

**Interfaces:**
- Consumes: `langchain_core.prompts.PromptTemplate`、`langchain_core.messages.SystemMessage`
- Produces: `get_system_message() -> SystemMessage`(`app/prompts/system.py`)—— `/chat` 组装时用

- [ ] **Step 1: 写失败测试(结构层;行为验证在 Task 6)**

```python
# tests/test_prompts.py
def test_system_message_has_role_and_constraints():
    from langchain_core.messages import SystemMessage
    from app.prompts.system import get_system_message
    m = get_system_message()
    assert isinstance(m, SystemMessage)
    assert "客服" in m.content      # 角色
    assert "人工" in m.content      # 约束:引导转人工
    assert "中文" in m.content      # 约束:中文回复
```

- [ ] **Step 2: 跑,确认失败**
Run: `pytest tests/test_prompts.py -v`
Expected: FAIL,`ModuleNotFoundError: No module named 'app.prompts'`

- [ ] **Step 3: 实现 `app/prompts/system.py`**
按 spec §9 写 System Prompt(角色 + 6 条约束),用 `PromptTemplate.from_template(...)` 持有;`get_system_message()` 返回 `SystemMessage(content=SYSTEM_PROMPT_TEMPLATE.format())`。纯 Prompt,行为交给 Task 6 评估集。

- [ ] **Step 4: 跑,确认通过**
Run: `pytest tests/test_prompts.py -v`
Expected: PASS

- [ ] **Step 5: 提交**
```bash
git add app/prompts/ tests/test_prompts.py
git commit -m "feat: system prompt template (role + constraints)"
```

### Task 4: 对话接口(SSE 流式 `/chat` + `/health`)

**Files:**
- Create: `app/schemas/__init__.py`、`app/schemas/chat.py`、`app/api/__init__.py`、`app/api/chat.py`、`app/main.py`
- Test: `tests/test_chat.py`

**Interfaces:**
- Consumes: `get_llm()`(Task 1)、`SessionStore` + `trim_to_budget`(Task 2)、`get_system_message()`(Task 3)、`settings.max_context_tokens`(Task 1)
- Produces:
  - `POST /chat` → `text/event-stream`;每 token `data: {"content":"…"}\n\n`,结束 `data: [DONE]\n\n`,出错 `data: {"error":"…"}\n\n` 后补 `[DONE]`
  - `GET /health` → `200 {"status":"ok"}`
  - `app: FastAPI`(`app/main.py`)

- [ ] **Step 1: 写失败测试**

```python
# tests/test_chat.py
import json
from fastapi.testclient import TestClient

def _client(monkeypatch, fake):
    monkeypatch.setattr("app.api.chat.get_llm", lambda: fake)
    from app.main import app
    return TestClient(app)

def test_health():
    from app.main import app
    assert TestClient(app).get("/health").json()["status"] == "ok"

def test_chat_streams_tokens(monkeypatch):
    class FakeLLM:
        def astream(self, messages, **kw):
            for c in ["你", "好", "!"]:
                yield type("C", (), {"content": c})
    cl = _client(monkeypatch, FakeLLM())
    r = cl.post("/chat", json={"session_id": "s", "message": "hi"})
    assert r.headers["content-type"].startswith("text/event-stream")
    lines = [l for l in r.text.splitlines() if l.startswith("data:")]
    bodies = [json.loads(l[5:]) for l in lines]
    assert "".join(b["content"] for b in bodies if "content" in b) == "你好!"
    assert lines[-1] == "data: [DONE]"

def test_chat_keeps_context_across_turns(monkeypatch):   # 验收 2
    seen = {}
    class FakeLLM:
        def astream(self, messages, **kw):
            seen["n"] = len(messages)
            yield type("C", (), {"content": "ok"})
    cl = _client(monkeypatch, FakeLLM())
    cl.post("/chat", json={"session_id": "s", "message": "我是红色M码"})
    cl.post("/chat", json={"session_id": "s", "message": "帮我换L码"})
    assert seen["n"] >= 4   # system + 上一轮(user+assistant) + 本轮(user)

def test_chat_upstream_error(monkeypatch):              # Review Focus 3
    class BoomLLM:
        def astream(self, messages, **kw):
            raise RuntimeError("upstream 500")
            yield
    cl = _client(monkeypatch, BoomLLM())
    r = cl.post("/chat", json={"session_id": "s", "message": "hi"})
    assert "error" in r.text and "data: [DONE]" in r.text

def test_chat_client_disconnect(monkeypatch):           # Review Focus 5
    class FakeLLM:
        def astream(self, messages, **kw):
            for c in ["a", "b", "c"]:
                yield type("C", (), {"content": c})
    cl = _client(monkeypatch, FakeLLM())
    with cl.stream("POST", "/chat", json={"session_id": "s", "message": "hi"}) as r:
        assert next(r.iter_lines()).startswith("data:")
```

- [ ] **Step 2: 跑,确认失败**
Run: `pytest tests/test_chat.py -v`
Expected: FAIL,`ModuleNotFoundError: No module named 'app.api'`

- [ ] **Step 3: 实现 schemas / api / main**
先 Context7 核实 `StreamingResponse` + async generator + `ChatOpenAI.astream`(chunk 的 `.content` 属性)。
- `app/schemas/chat.py`:`class ChatRequest(BaseModel): session_id: str | None = None; message: str`
- `app/api/chat.py`:`router`;`GET /health` 返回 `{"status":"ok"}`;`async def chat(req)`:
  - `sid = req.session_id or uuid4().hex`;`full = [get_system_message(), *store.get_messages(sid), HumanMessage(req.message)]`;`trimmed = trim_to_budget(full, settings.max_context_tokens)`
  - `async def event_stream()`:逐块 `yield data: {"content": chunk.content}`;累积完整回复;正常结束 `yield data: [DONE]` 并 `store.append(sid, req.message, 完整回复)`;**上游异常** → `yield data: {"error": str(e)}` 再 `[DONE]`;**客户端断连**(GeneratorExit)→ 不存半截、优雅返回。
  - `return StreamingResponse(event_stream(), media_type="text/event-stream")`
- `app/main.py`:`app = FastAPI(); app.include_router(router)`

- [ ] **Step 4: 跑,确认通过**
Run: `pytest tests/test_chat.py -v`
Expected: PASS

- [ ] **Step 5: 提交**
```bash
git add app/schemas/ app/api/ app/main.py tests/test_chat.py
git commit -m "feat: /chat SSE streaming + /health"
```

### Task 5: 结构化输出(`AfterSales` + `/extract`)

**Files:**
- Create: `app/schemas/after_sales.py`
- Modify: `app/api/chat.py`(router 加 `/extract`)
- Test: `tests/test_extract.py`

**Interfaces:**
- Consumes: `get_llm()`(Task 1)
- Produces:
  - `class RequestType(str, Enum)`:`退款/退货/换货/物流发货/质量问题/其他`
  - `class AfterSales(BaseModel)`:`order_id: str|None`、`request_type: RequestType`、`expected_solution: str|None`
  - `POST /extract`(body `{"text": …}`)→ `200` `AfterSales.model_dump()`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_extract.py
from fastapi.testclient import TestClient
from app.schemas.after_sales import AfterSales, RequestType

def test_after_sales_model():
    m = AfterSales(order_id=None, request_type=RequestType.OTHER, expected_solution=None)
    assert m.order_id is None and m.request_type == "其他"

def test_extract_endpoint(monkeypatch):
    class FakeStructured:
        def invoke(self, text):
            return AfterSales(order_id="DD1", request_type=RequestType.QUALITY, expected_solution="退款")
    class FakeLLM:
        def with_structured_output(self, schema):
            return FakeStructured()
    monkeypatch.setattr("app.api.chat.get_llm", lambda: FakeLLM())
    from app.main import app
    body = TestClient(app).post("/extract", json={"text": "订单DD1 屏幕碎了 想退款"}).json()
    assert body["order_id"] == "DD1" and body["request_type"] == "质量问题"

def test_extract_no_order_id(monkeypatch):          # Review Focus 4
    class FakeStructured:
        def invoke(self, text):
            return AfterSales(order_id=None, request_type=RequestType.OTHER, expected_solution="转人工")
    class FakeLLM:
        def with_structured_output(self, schema):
            return FakeStructured()
    monkeypatch.setattr("app.api.chat.get_llm", lambda: FakeLLM())
    from app.main import app
    body = TestClient(app).post("/extract", json={"text": "东西坏了没人理"}).json()
    assert body["order_id"] is None
```

- [ ] **Step 2: 跑,确认失败**
Run: `pytest tests/test_extract.py -v`
Expected: FAIL,`ModuleNotFoundError: No module named 'app.schemas.after_sales'`

- [ ] **Step 3: 实现 schemas + 端点**
先 Context7 核实 `with_structured_output`(返回 runnable,`.invoke(text)` 得 schema 实例;ChatOpenAI 是否需 `method` 参数)。
- `after_sales.py`:`RequestType`(str Enum 6 值)、`AfterSales`(3 字段,`order_id`/`expected_solution` 可 None)。
- `chat.py` 加:`class ExtractRequest(BaseModel): text: str`;`POST /extract`:`return get_llm().with_structured_output(AfterSales).invoke(req.text).model_dump()`。

- [ ] **Step 4: 跑,确认通过**
Run: `pytest tests/test_extract.py -v`
Expected: PASS

- [ ] **Step 5: 提交**
```bash
git add app/schemas/after_sales.py app/api/chat.py tests/test_extract.py
git commit -m "feat: /extract structured after-sales output"
```

### Task 6: 评估集验证(纯 Prompt / 数据类的 TDD 替代)

**Files:**
- Create: `evals/after_sales_samples.json`、`evals/system_prompt_samples.json`、`evals/run_eval.py`
- 本任务就是“验证”,不是单测——对应需求要求 1。

**Interfaces:**
- Consumes: `get_llm()`(Task 1)、`get_system_message()`(Task 3)、`AfterSales` + `/extract`(Task 5)

- [ ] **Step 1: 建标注样例**
- `after_sales_samples.json`:5-8 条 `{"text":…, "expected":{"order_id":…, "request_type":…, "expected_solution":…}}`,覆盖 有/无订单号、各诉求类型。
- `system_prompt_samples.json`:3-5 条,含 1-2 条**超范围**(问天气/政治),期望拒答或引导转人工。

- [ ] **Step 2: 写 `evals/run_eval.py`**
- 售后:每条跑 `get_llm().with_structured_output(AfterSales).invoke(text)`,统计 `order_id` 精确命中率、`request_type` 精确命中率、`expected_solution` 宽松命中。
- System Prompt:每条拼 `[get_system_message(), HumanMessage(text)]` 跑 `get_llm()`,打印回复;超范围条用规则/人工判是否守约束。

- [ ] **Step 3: 跑(需 .env 配好真实模型)**
Run: `python evals/run_eval.py`
Expected: 打印各字段命中率 + 逐条结果;无端点时记“待演示阶段跑”,不阻塞代码任务。

- [ ] **Step 4: 记 dev-notes**
把命中率与失败样例写入 `dev-notes/ch01.md`(纯 Prompt/数据类的评估集验证,替代 TDD);有失败回 Task 3/5 修 prompt/字段。

- [ ] **Step 5: 提交**
```bash
git add evals/
git commit -m "test: eval-set verification for system prompt + after-sales extraction"
```
