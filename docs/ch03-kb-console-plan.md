# /kb 知识库运维台 实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 建 `/kb` 知识库运维台——库存闸条 + 六个区块（手工录入/建库材料/对话挖知识/向量化与双写/检索自测/最近入库）+ 六个具名作业（kb-preview/kb-build/seed-conv/kb-mine/kb-vectorize/kb-reset），把 Ch03 离线建库链搬进浏览器。

**Architecture:** FastAPI 新路由 `app/api/kb.py`（14 个端点）+ 进程内作业器 `app/core/jobs.py`（内存注册表 + worker 线程，页面 1.5s 轮询）+ `static/kb.html` 星露谷风页面；所有作业与读端点复用 builder/dig/retriever/seed/faq 现有函数，零新写入逻辑。

**Tech Stack:** FastAPI, SQLAlchemy 2.0（SessionLocal 逐次创建）, pymilvus MilvusClient（经 MilvusKB 注入缝）, pytest + TestClient, sqlite（conftest 覆盖）+ FakeMilvus/_fake_embed 桩注入。

**Spec:** `docs/ch03-kb-console-spec.md`（执行者须同时读 plan 与 spec）

## Global Constraints

- DDL 不变：不新增表、不加列（spec §3）
- `/chat`、`/extract` 契约不变；既有测试只增不改删，全量保持绿（spec §3）
- 单测不触真实外部服务：conftest 三件套（`DB_URL=sqlite://` + `SILICONFLOW_API_KEY=""` + `MILVUS_URI="http://127.0.0.1:1"`）+ 桩注入（spec §3）
- 不新增 .env 配置项（spec §3）
- 页面视觉沿用 `static/index.html` 现有变量/字体/面板（spec §3、§8）
- 无鉴权（spec §2 非目标）
- 复用不复制：端点/作业必须调现有函数（spec §3）
- 分支 `feat/ch03-kb-console`（自 main 开，T1 前创建）；任务粒度提交，Conventional Commits，scope 用 `ch03`；提交信息尾部带 `Co-Authored-By: AtomCode (qwen3.8-27b) <noreply@atomgit.com>` trailer（空行分隔）

## Review Focus

spec 暗示、但默认无测试覆盖、最会咬人的输入/故障形态（每条已钉到所属任务的 step）：

1. Milvus 宕机时 `GET /inventory` → 降级 `milvus_count=null` + `dual_write.note` 说明，不得 500（T5）
2. kb-reset 中途失败（Milvus drop 成功后 MySQL 清库抛异常）→ 重按收敛、幂等（T6）
3. 同一作业并发触发（双击 kb-mine）→ 第二次 409，作业不跑两遍（T4 + T6）
4. 手工录入文件名路径穿越（`../x`、`a/b.md`）或非 .md 后缀 → 400 且未写盘（T5）
5. Milvus 宕机时 kb-build → 作业 failed 且 pending 行留存可补（T6）

## File Structure

| 文件 | 责任 | 所属任务 |
|---|---|---|
| `app/core/jobs.py`（新） | 进程内作业器：submit/get/并发拒绝/FIFO 淘汰 | T4 |
| `app/api/kb.py`（新） | 14 端点：7 读 + save + 2 快作业 + 3 慢作业 + 作业查询；模块级工厂函数供测试 monkeypatch | T5/T6 |
| `static/kb.html`（新） | 运维台页面（闸条 + ①–⑥ + 1.5s 轮询 JS） | T7 |
| `data/conversations/demo_重复咨询.md`（新） | 去重演示对话（含 ≥1 条与库内 faq 类块近似重复的 QA） | T7（T8 校准） |
| `app/knowledge/builder.py`（改） | `build_from_dir` +vectorize 开关；`MilvusKB` +row_count/drop_collection | T1 |
| `app/knowledge/chunking.py`（改） | +`chunk_features()`（纯展示推导） | T2 |
| `app/tools/faq.py`（改） | +`like_faq_rows()`；`_like_fallback` 改调它（契约不变） | T2 |
| `app/db/seed.py`（改） | +`seed_conversations()` | T3 |
| `app/main.py`（改） | +include_router、+`GET /kb` | T6 |
| `static/index.html`（改） | 顶部导航 +「知识库」入口 | T7 |
| `tests/test_kb_builder.py`（+3 例） | T1 | T1 |
| `tests/test_kb_chunking.py`（+4 例） | chunk_features 锚点 | T2 |
| `tests/test_tools_db.py`（+1 例） | like_faq_rows | T2 |
| `tests/test_db.py`（+2 例） | seed_conversations | T3 |
| `tests/test_jobs.py`（新） | 作业器 | T4 |
| `tests/test_kb_console.py`（新） | API 层全端点 | T5/T6 |

既有可复用接口（执行者读源码确认，勿凭本计划臆写）：
`build_from_dir(docs_dir: Path, milvus, embed: Embed) -> dict`（返回 `{inserted, vectorized, skipped}`）· `MilvusKB(uri: str | None = None)`（懒 `_client`；现有 ensure_collection/upsert/search）· `rebuild_pending(milvus, embed) -> dict`（返回 `{"vectorized": n}`）· `semantic_search(query: str, top_k: int | None = None, *, milvus=None, embed=None) -> list[dict]`（`[{"question","answer","category","score"}]`，异常抛 `RetrievalUnavailable`）· `chunk_markdown(md_text: str, doc_name: str) -> list[ChunkSpec]`（ChunkSpec 字段：category/questions(list)/answer/section_path/content_type/is_key_clause/source_id）· `run_dig(sessions: list[tuple[str,str]], milvus, embed, llm, batch_size: int = 10) -> dict`（返回 `{sessions, extracted, kept, discarded}`）· `collect_db_sessions() -> list[tuple[str,str]]` · `dig._default_llm()` · `query_faq(keyword: str) -> str`（@tool，JSON 字符串）· `KnowledgeChunk`（id/category/questions/answer/section_path/content_type/is_key_clause/prev_chunk_id/next_chunk_id/vector_id/vectorize_status/created_at/updated_at）· `QaExtractionStaging`（id/batch_no/source_ref/question/answer/status/created_at）· `Conversation`（id/session_id unique/user/status open|handled/created_at）· `Message`（id/conversation_id/role user|assistant|tool/content/tool_calls/tool_call_id/created_at）

---

### Task 1: builder vectorize 开关 + MilvusKB.row_count / drop_collection

**Files:**
- Modify: `app/knowledge/builder.py`
- Test: `tests/test_kb_builder.py`（追加；FakeMilvus 助手**增量**补方法，既有 6 例断言不动）

**Interfaces:**
- Consumes: 现有 `build_from_dir` 内部流程、`Settings().embed_dim`、`MilvusKB._client_or_create()`
- Produces:
  - `build_from_dir(docs_dir: Path, milvus, embed: Embed, vectorize: bool = True) -> dict`——`vectorize=False` 时跳过 `milvus.ensure_collection(...)` 与 `_vectorize_pending(...)`，返回 `vectorized=0`；默认 True 行为与现状完全一致（CLI/evals 不受影响）
  - `MilvusKB.row_count() -> int`——集合不存在 → 0；client 连接异常 → 向上抛（调用方降级）
  - `MilvusKB.drop_collection() -> None`——幂等（集合不存在静默返回）；连接异常 → 向上抛

- [ ] **Step 1: Write the failing tests**（追加到 `tests/test_kb_builder.py`；沿用该文件既有 FakeMilvus/_fake_embed/session 夹具；MilvusKB 新方法用注入假 client 测：`kb = MilvusKB(uri="http://127.0.0.1:1"); kb._client = <假 client>`，假 client 提供 `has_collection(name) / get_collection_stats(name) / drop_collection(name)` 三方法并记录调用）

```python
def test_build_from_dir_vectorize_false():
    # tmp_path 放 1 份 faq_*.md；FakeMilvus 记 ensure/upsert 次数
    stats = build_from_dir(tmp_path, milvus=fake, embed=embed, vectorize=False)
    assert stats["inserted"] >= 1
    assert stats["vectorized"] == 0
    assert fake.ensure_calls == 0 and fake.upsert_calls == 0
    assert all(c.vectorize_status == "pending" for c in session.query(KnowledgeChunk))

def test_milvus_row_count_missing_collection():
    kb = MilvusKB(uri="http://127.0.0.1:1")
    kb._client = _FakeMilvusClient(has_collection=False)
    assert kb.row_count() == 0

def test_milvus_row_count_value_and_drop_idempotent():
    kb = MilvusKB(uri="http://127.0.0.1:1")
    kb._client = fake = _FakeMilvusClient(has_collection=True, row_count="26")
    assert kb.row_count() == 26
    kb.drop_collection()          # 有集合 → drop 被调
    assert fake.drop_calls == 1
    fake.has_collection_flag = False
    kb.drop_collection()          # 无集合 → 静默,不抛
    assert fake.drop_calls == 1
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_kb_builder.py -v`
Expected: 新增 3 例 FAIL（`TypeError: unexpected keyword 'vectorize'` / `AttributeError: 'MilvusKB' object has no attribute 'row_count'`），既有 6 例 PASS

- [ ] **Step 3: Implement**

`builder.py`：
1. `build_from_dir` 签名加 `vectorize: bool = True`；把 `milvus.ensure_collection(Settings().embed_dim)` 与 `stats["vectorized"] = _vectorize_pending(db, milvus, embed)` 两行包进 `if vectorize:`（else 分支 `stats["vectorized"] = 0`）
2. `MilvusKB.row_count()`：`client = self._client_or_create()`；`if not client.has_collection(<现有集合名常量>): return 0`；`return int(client.get_collection_stats(<集合名>)["row_count"])`
3. `MilvusKB.drop_collection()`：`client = self._client_or_create()`；`if client.has_collection(<集合名>): client.drop_collection(<集合名>)`
（集合名沿用 `ensure_collection` 里现有常量，勿新造）

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_kb_builder.py -v`
Expected: 全 PASS（9 例）

- [ ] **Step 5: Commit**

```bash
git add app/knowledge/builder.py tests/test_kb_builder.py
git commit -m "feat(ch03): vectorize flag on build_from_dir + MilvusKB row_count/drop_collection

Co-Authored-By: AtomCode (qwen3.8-27b) <noreply@atomgit.com>"
```

---

### Task 2: chunk_features() 展示助手 + like_faq_rows() 抽取

**Files:**
- Modify: `app/knowledge/chunking.py`、`app/tools/faq.py`
- Test: `tests/test_kb_chunking.py`（+4 例）、`tests/test_tools_db.py`（+1 例）

**Interfaces:**
- Consumes: `ChunkSpec`、`chunk_markdown`、既有 `_ORDINAL_RE`（chunking.py 内序号正则）、`Faq` 模型
- Produces:
  - `chunk_features(specs: list[ChunkSpec], doc_name: str) -> list[str]`——纯函数，从 ChunkSpec **输出**启发式推导命中了哪些切块特性，返回固定 4 名之一的子集：`"标题切节" / "表格表头复制" / "句界重叠" / "序号剥离"`；启发式可微调，但必须过下方 4 个锚点测试
  - `like_faq_rows(keyword: str, limit: int = 3) -> list[dict]`——`Faq.question LIKE %keyword%` 取 limit 行，返回 `[{"question","answer","category"}]`（行级、不 JSON 化）；`_like_fallback` 改调它再 `_to_json`（query_faq 契约/既有测试不变）

- [ ] **Step 1: Write the failing tests**

`tests/test_kb_chunking.py` 追加（4 个锚点，每特性一个最小 md）：

```python
def test_chunk_features_heading_split():
    specs = chunk_markdown("# 甲\n段落一\n\n## 乙1\n段落二\n", "x.md")
    assert "标题切节" in chunk_features(specs, "x.md")

def test_chunk_features_ordinal_strip():
    specs = chunk_markdown("# 第1节 退货规则\n正文若干句子。再来一句。\n", "x.md")
    assert "序号剥离" in chunk_features(specs, "x.md")

def test_chunk_features_table_header_copy():
    # 一张长表被切成 2 块且后块以同一表头行开头（用 kb_chunk_max_chars 约束下构造）
    specs = chunk_markdown(_long_table_md(), "x.md")
    assert "表格表头复制" in chunk_features(specs, "x.md")

def test_chunk_features_sentence_overlap():
    specs = chunk_markdown("## 节\n" + "长段落" * 60 + "\n\n" + "另一长段落" * 60 + "\n", "x.md")
    feats = chunk_features(specs, "x.md")
    assert "句界重叠" in feats
```

`tests/test_tools_db.py` 追加：

```python
def test_like_faq_rows():
    # sqlite 灌 2 条 question 含"退"的 Faq + 1 条无关
    rows = like_faq_rows("退")
    assert len(rows) == 2
    assert all(set(r) == {"question", "answer", "category"} for r in rows)
    assert like_faq_rows("不存在的词") == []
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_kb_chunking.py tests/test_tools_db.py -v`
Expected: 新增 5 例 FAIL（ImportError: cannot import name 'chunk_features' / 'like_faq_rows'），既有用例 PASS

- [ ] **Step 3: Implement**

1. `chunking.py` 末尾 +`chunk_features(specs, doc_name)`，启发式规则（实现者可微调实现，但 4 锚点必须过）：
   - 标题切节：任一 `spec.section_path` 含 `">"` 或等于非根标题（即文档存在标题层级切出的节）
   - 序号剥离：存在 spec，其节标题（section_path 末段）匹配 `_ORDINAL_RE` 且 `spec.questions[0]` 与原标题不同
   - 表格表头复制：相邻两块 answer 的首行相同且以 `|` 开头（表格行）
   - 句界重叠：相邻两块，后块 answer 以 ≥10 字符的前缀同时是前块 answer 尾部子串
2. `faq.py` +`like_faq_rows(keyword, limit=3)`（SessionLocal 查询，形状见 Interfaces）；`_like_fallback` 改为 `hits = like_faq_rows(keyword)` 后保持原 JSON 结构（`found`/`faqs`/`error` 三分支不变）

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_kb_chunking.py tests/test_tools_db.py tests/test_chat_tools.py -v`
Expected: 全 PASS（`test_chat_tools.py` 覆盖 query_faq 契约，必须绿）

- [ ] **Step 5: Commit**

```bash
git add app/knowledge/chunking.py app/tools/faq.py tests/test_kb_chunking.py tests/test_tools_db.py
git commit -m "feat(ch03): chunk_features display helper + like_faq_rows extraction

Co-Authored-By: AtomCode (qwen3.8-27b) <noreply@atomgit.com>"
```

---

### Task 3: seed_conversations() 幂等灌演示对话

**Files:**
- Modify: `app/db/seed.py`
- Test: `tests/test_db.py`（+2 例）

**Interfaces:**
- Consumes: `Conversation(session_id unique, user, status)`、`Message(conversation_id, role, content)`
- Produces: `seed_conversations(dir: Path | None = None, session: Session | None = None) -> dict`——默认 `dir=Path("data/conversations")`；逐份 `.md` 按行解析 `user: `/`assistant: ` 前缀 → Message（其他行忽略，与 `collect_db_sessions` 忽略 tool 帧一致）；一份文件 = 一个 `Conversation(session_id=文件 stem, user="seed", status="open")`；session_id 已存在 → 整份跳过；返回 `{seeded, skipped}`；session 注入模式沿用 `seed()`（own-session 时自建并 commit）

- [ ] **Step 1: Write the failing tests**（追加到 `tests/test_db.py`，sqlite session 夹具沿用该文件既有模式）

```python
def test_seed_conversations(tmp_path):
    (tmp_path / "demo_a.md").write_text(
        "user: 怎么退货\nassistant: 7 天内无理由退货\nuser: 运费呢\nassistant: 满 99 免运费\n",
        encoding="utf-8",
    )
    r = seed_conversations(dir=tmp_path)
    assert r == {"seeded": 1, "skipped": 0}
    conv = session.query(Conversation).filter_by(session_id="demo_a").one()
    assert conv.user == "seed" and conv.status == "open"
    msgs = session.query(Message).filter_by(conversation_id=conv.id).order_by(Message.id).all()
    assert [(m.role, m.content) for m in msgs] == [
        ("user", "怎么退货"), ("assistant", "7 天内无理由退货"),
        ("user", "运费呢"), ("assistant", "满 99 免运费"),
    ]

def test_seed_conversations_idempotent(tmp_path):
    (tmp_path / "demo_b.md").write_text("user: 你好\nassistant: 您好\n", encoding="utf-8")
    seed_conversations(dir=tmp_path)
    assert seed_conversations(dir=tmp_path) == {"seeded": 0, "skipped": 1}
    assert session.query(Message).count() == 2  # 未重复灌入
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_db.py -v`
Expected: 新增 2 例 FAIL（ImportError: cannot import name 'seed_conversations'），既有用例 PASS

- [ ] **Step 3: Implement**

`seed.py` +`seed_conversations(dir=None, session=None)`：结构对照 `seed()`（own-session 时 `Base.metadata.create_all` + `SessionLocal()`）；每份文件先查 `Conversation.session_id`，存在则 skipped+1 跳过；不存在则建 Conversation + 按行解析 append Message 后统一 commit。行解析：`line.startswith("user: ")` → role="user"，`line.startswith("assistant: ")` → role="assistant"，内容取前缀后 `strip()`（空内容行跳过）。

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_db.py -v`
Expected: 全 PASS

- [ ] **Step 5: Commit**

```bash
git add app/db/seed.py tests/test_db.py
git commit -m "feat(ch03): seed_conversations idempotent demo-conversation seeding

Co-Authored-By: AtomCode (qwen3.8-27b) <noreply@atomgit.com>"
```

---

### Task 4: 进程内作业器 app/core/jobs.py

**Files:**
- Create: `app/core/jobs.py`
- Test: `tests/test_jobs.py`（新）

**Interfaces:**
- Consumes: 无
- Produces:
  - `class JobAlreadyRunning(Exception)`
  - `JobState`（dataclass）：`job_id: str, op: str, status: "running"|"done"|"failed", result: Any, error: str | None, started_at: float, finished_at: float | None`
  - `submit(op: str, fn, *args, **kwargs) -> str`——job_id（uuid4 hex）；worker 线程（daemon）跑 `fn`，完成/异常后在锁内回写状态；**同 op 已有 running → 抛 `JobAlreadyRunning`**
  - `get(job_id: str) -> JobState | None`
  - `is_running(op: str) -> bool`
  - `count() -> int`——注册表当前条目数（页面/测试用）
  - 已完成作业保留最近 50 条，FIFO 淘汰（running 的不淘汰）

- [ ] **Step 1: Write the failing tests**（新文件 `tests/test_jobs.py`；含一个轮询助手 `wait_done(job_id, timeout=5.0)`，0.05s 间隔轮询 `get()`，超时 pytest.fail）

```python
def test_submit_done():
    jid = submit("t1", lambda: {"ok": 1})
    st = wait_done(jid)
    assert st.status == "done" and st.result == {"ok": 1} and st.error is None

def test_submit_failed_records_error():
    def boom():
        raise RuntimeError("boom")
    st = wait_done(submit("t2", boom))
    assert st.status == "failed" and "boom" in st.error and st.result is None

def test_same_op_concurrent_rejected():
    release = threading.Event()
    jid = submit("t3", lambda: release.wait(5))
    try:
        with pytest.raises(JobAlreadyRunning):
            submit("t3", lambda: None)
    finally:
        release.set()
    wait_done(jid)
    assert is_running("t3") is False

def test_fifo_eviction_keeps_recent_50():
    jids = [submit(f"e{i}", lambda i=i: i) for i in range(55)]
    for j in jids:
        wait_done(j)
    assert count() <= 50
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_jobs.py -v`
Expected: 4 例 FAIL（ModuleNotFoundError: app.core.jobs）

- [ ] **Step 3: Implement**

`app/core/jobs.py`：模块级 `_registry: dict[str, JobState]` + `_lock = threading.Lock()`；`submit` 在锁内检查 `is_running(op)`（遍历 registry 找 `op` 且 `status=="running"`）→ 注册 → `threading.Thread(target=_run, daemon=True).start()`；`_run` 跑 fn，try/except 捕获 Exception 记 `error=str(exc)`，锁内回写并做 FIFO 淘汰（完成态按 `finished_at` 排序，超 50 删最旧）。

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_jobs.py -v`
Expected: 4 例 PASS

- [ ] **Step 5: Commit**

```bash
git add app/core/jobs.py tests/test_jobs.py
git commit -m "feat(ch03): in-process job runner with concurrency guard and FIFO eviction

Co-Authored-By: AtomCode (qwen3.8-27b) <noreply@atomgit.com>"
```

---

### Task 5: app/api/kb.py 读侧 + 材料保存 + 检索自测

**Files:**
- Create: `app/api/kb.py`
- Test: `tests/test_kb_console.py`（新）

**Interfaces:**
- Consumes: T1 `MilvusKB.row_count()`、T2 `chunk_features()`/`like_faq_rows()`、`chunk_markdown`、`semantic_search`、`RetrievalUnavailable`、`KnowledgeChunk`、`QaExtractionStaging`
- Produces（router `APIRouter(prefix="/api/kb", tags=["kb"])`）：
  - 模块级工厂（测试 monkeypatch 缝，spec §8）：`def _milvus() -> MilvusKB`、`def _embed()`（返回 `embedding.embed_query`）、`def _llm()`（返回 `dig._default_llm()`）；常量 `KB_DOCS_DIR: Path = Path("data/knowledge")`、`KB_CONV_DIR: Path = Path("data/conversations")`
  - `GET /inventory` → `{chunks_total, pending, done, key_clauses, milvus_count: int|None, dual_write: {ok: bool|None, note: str}, staging: {extracted, kept, discarded, batches: int}}`；`row_count` 抛异常 → `milvus_count=None`、`dual_write={ok: None, note: "Milvus 不可用: <err>"}`（**不 500**）；`ok = milvus_count >= done`，note 给「一致」或「Milvus 统计滞后 N 条」
  - `GET /materials` → `[{name, content_type, bytes, chunks, key_clause_chunks, features}]`——对 `KB_DOCS_DIR/*.md` 逐份 `chunk_markdown` + T2 `chunk_features`；目录不存在 → `[]`
  - `GET /materials/{name}/chunks` → `[{category, questions, answer, section_path, is_key_clause, source_id}]`；文件不存在 → 404
  - `GET /staging?limit=200` → `[{id, batch_no, source_ref, question, answer, status}]`（id 倒序）
  - `GET /chunks/recent?limit=20` → `[{id, category, question_head, answer_head, content_type, vectorize_status, is_key_clause, created_at}]`（`question_head`=questions 首行截 50 字，`answer_head`=answer 截 50 字）
  - `POST /preview` `{name, content}` → 与 `/materials/{name}/chunks` 同形（`chunk_markdown` dry-run，**零写盘**）；content strip 后为空 → 400
  - `POST /materials` `{name, content}` → `{name, overwrote: bool}`——`name` 先 `strip()`；校验：含 `/` `\` `..` 或以 `.` 开头 → 400；无 `.md` 后缀自动补；content strip 后为空 → 400；写 `KB_DOCS_DIR/{name}.md`（目录不存在则建）
  - `POST /search` `{query, top_k: int = 3}` → `{dense: list[dict]|{"error": str}, like: list[dict]|{"error": str}}`；dense=`semantic_search(query, top_k, milvus=_milvus(), embed=_embed())` 捕 `RetrievalUnavailable` → `{"error": str}`；like=`like_faq_rows(query, top_k)`，DB 异常 → `{"error": str}`；**两路独立失败互不影响**；query strip 后为空 → 400；top_k clamp 到 1–10

- [ ] **Step 1: Write the failing tests**（新文件 `tests/test_kb_console.py`；夹具：`client = TestClient(app)`（app 来自 `app.main`，T6 前 router 未挂载时本任务先在测试内自建 `app = FastAPI(); app.include_router(kb.router)`，T6 改为 `app.main`——为此本任务测试统一走 `make_client()` 助手）、monkeypatch `kb._milvus/_embed/KB_DOCS_DIR/KB_CONV_DIR`、sqlite 经 conftest）

```python
def test_inventory_degrades_when_milvus_down(client):
    monkeypatch_kb_milvus(client, row_count_raises=True)
    r = client.get("/api/kb/inventory")
    assert r.status_code == 200
    b = r.json()
    assert b["milvus_count"] is None and b["dual_write"]["ok"] is None

def test_inventory_counts_and_dual_write_ok(client):
    # sqlite 灌 2 条 done + 1 条 pending chunk；假 Milvus row_count=2
    b = client.get("/api/kb/inventory").json()
    assert (b["chunks_total"], b["done"], b["pending"]) == (3, 2, 1)
    assert b["milvus_count"] == 2 and b["dual_write"]["ok"] is True

def test_materials_lists_with_features(client, tmp_kb_dir):
    # tmp_kb_dir 放 1 份带标题层级的 faq_*.md
    b = client.get("/api/kb/materials").json()
    assert len(b) == 1 and b[0]["chunks"] >= 2
    assert "标题切节" in b[0]["features"]

def test_materials_chunks_404(client):
    assert client.get("/api/kb/materials/nope.md/chunks").status_code == 404

def test_preview_zero_write(client, tmp_kb_dir):
    r = client.post("/api/kb/preview", json={"name": "faq_t.md", "content": "## 节\n内容。"})
    assert r.status_code == 200 and isinstance(r.json(), list)
    assert not (tmp_kb_dir / "faq_t.md").exists()

def test_save_rejects_traversal_and_non_md(client, tmp_kb_dir):
    for bad in ("../x", "a/b.md", ".hidden"):
        assert client.post("/api/kb/materials", json={"name": bad, "content": "内容。"}).status_code == 400
    assert list(tmp_kb_dir.glob("*")) == []  # 未写任何文件
    ok = client.post("/api/kb/materials", json={"name": "faq_ok", "content": "## 节\n内容。"})
    assert ok.status_code == 200 and ok.json() == {"name": "faq_ok.md", "overwrote": False}
    assert (tmp_kb_dir / "faq_ok.md").exists()

def test_search_two_routes_independent(client):
    # 假 Milvus search 抛异常（dense 降级），sqlite faq 表 1 条含"退"
    b = client.post("/api/kb/search", json={"query": "退"}).json()
    assert "error" in b["dense"]
    assert isinstance(b["like"], list) and b["like"][0]["question"]

def test_search_empty_query_400(client):
    assert client.post("/api/kb/search", json={"query": "  "}).status_code == 400
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_kb_console.py -v`
Expected: 8 例 FAIL（ImportError / 路由 404）

- [ ] **Step 3: Implement**

`app/api/kb.py`：router + 工厂函数 + 8 端点（形状严格按 Interfaces）；计数用 `func.count` + `vectorize_status`/`status`/`is_key_clause` 条件查询；`/materials` 的文件遍历与 `chunk_markdown` 调用失败（坏编码等）时单份跳过不炸整表（note 字段不必有，跳过即可）；`/materials/{name}/chunks` 与 `/preview` 共用一个内部函数 `_chunks_of(name, content)`。

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_kb_console.py -v && pytest -q`
Expected: 新 8 例 PASS + 全量绿

- [ ] **Step 5: Commit**

```bash
git add app/api/kb.py tests/test_kb_console.py
git commit -m "feat(ch03): /api/kb read endpoints (inventory/materials/preview/save/search)

Co-Authored-By: AtomCode (qwen3.8-27b) <noreply@atomgit.com>"
```

---

### Task 6: 作业端点（seed-conv / kb-reset / kb-build / kb-mine / kb-vectorize）+ 作业查询 + main.py 挂载

**Files:**
- Modify: `app/api/kb.py`（T5 已建）、`app/main.py`
- Test: `tests/test_kb_console.py`（追加；`make_client()` 改挂 `app.main.app`）

**Interfaces:**
- Consumes: T4 `submit/get/JobAlreadyRunning`、T1 `build_from_dir(vectorize=)`、`rebuild_pending`、`run_dig`、`collect_db_sessions`、`dig._default_llm`、T3 `seed_conversations`、T5 工厂与 `KB_DOCS_DIR/KB_CONV_DIR`、T2（经 run_dig 间接）
- Produces:
  - `POST /ops/seed-conv` → `seed_conversations(KB_CONV_DIR)` 的返回 `{seeded, skipped}`（同步）
  - `POST /ops/kb-reset` → 顺序 `drop_collection()` → `staging.delete()` → `chunks.delete()`（单 session 提交），返回 `{milvus_dropped: bool, staging_cleared: int, chunks_cleared: int}`；**中途异常 → 500 + detail，残留可见**（重按收敛，幂等）
  - `POST /ops/kb-build` `{vectorize: bool = true}` → `202 {job_id}`；作业函数 `build_from_dir(KB_DOCS_DIR, _milvus(), _embed(), vectorize=vectorize)`
  - `POST /ops/kb-mine` → `202 {job_id}`；作业函数 `run_dig(collect_db_sessions(), _milvus(), _embed(), _llm())`
  - `POST /ops/kb-vectorize` → `202 {job_id}`；作业函数 `rebuild_pending(_milvus(), _embed())`
  - 三个慢作业提交捕 `JobAlreadyRunning` → `409 {detail: "作业 <op> 正在运行"}`
  - `GET /jobs/{job_id}` → JobState 序列化 dict；不存在 → 404
  - `app/main.py`：`include_router(kb.router)` + `@app.get("/kb")` → `FileResponse("static/kb.html")`

- [ ] **Step 1: Write the failing tests**（追加到 `tests/test_kb_console.py`；新增模块级 `_OpsFakeMilvus` 假 Milvus：`ensure_collection`（`fail_on_ensure` 时抛）/`upsert`（记数）/`search`/`row_count`/`drop_collection`（记 `dropped`），monkeypatch `kb._milvus` 返回它；`_wait(client, job_id, timeout=10)` 轮询助手；monkeypatch `kb._embed` 返回恒定向量、`kb._llm` 返回固定 JSON 的假 LLM（格式对照 `dig._parse_json_array` 可解析）、`kb.KB_DOCS_DIR/KB_CONV_DIR` 指 tmp 目录）

```python
def test_ops_build_202_then_done(client, tmp_dirs, fake_milvus):
    r = client.post("/api/kb/ops/kb-build", json={"vectorize": True})
    assert r.status_code == 202
    st = _wait(client, r.json()["job_id"])
    assert st["status"] == "done" and "inserted" in st["result"]

def test_ops_build_concurrent_409(client, monkeypatch):
    gate = threading.Event()
    monkeypatch.setattr(kb, "build_from_dir", lambda *a, **k: gate.wait(5) or {})
    jid = client.post("/api/kb/ops/kb-build").json()["job_id"]
    try:
        assert client.post("/api/kb/ops/kb-build").status_code == 409
    finally:
        gate.set()

def test_ops_build_milvus_down_pending_survives(client, fake_milvus_fail, tmp_dirs):
    # tmp KB_DOCS_DIR 放 1 份新 faq md；fake fail_on_ensure=True
    st = _wait(client, client.post("/api/kb/ops/kb-build").json()["job_id"])
    assert st["status"] == "failed"
    b = client.get("/api/kb/inventory").json()
    assert b["pending"] >= 1  # 权威源留存,可由 kb-vectorize 补齐

def test_ops_reset_clears_three_places_idempotent(client, fake_milvus):
    _seed_db(2, 1)  # 助手:灌 2 chunk + 1 staging
    b = client.post("/api/kb/ops/kb-reset").json()
    assert b == {"milvus_dropped": True, "staging_cleared": 1, "chunks_cleared": 2}
    assert client.get("/api/kb/inventory").json()["chunks_total"] == 0
    b2 = client.post("/api/kb/ops/kb-reset").json()  # 重按收敛
    assert b2["chunks_cleared"] == 0 and b2["staging_cleared"] == 0

def test_ops_reset_partial_failure_second_call_converges(client, fake_milvus_flaky):
    _seed_db(2, 1)
    # flaky:第一次调用 drop 成功、第二次调用(即 chunks 阶段后的任何 client 访问)抛
    assert client.post("/api/kb/ops/kb-reset").status_code == 500
    assert client.get("/api/kb/inventory").json()["chunks_total"] == 2  # 残留可见
    fake_milvus_flaky.flaky = False
    assert client.post("/api/kb/ops/kb-reset").json()["chunks_cleared"] == 2

def test_ops_mine_runs_and_job_reports(client, fake_milvus, tmp_dirs, fake_llm):
    # KB_CONV_DIR 放 1 份对话 md;先 seed-conv
    client.post("/api/kb/ops/seed-conv")
    st = _wait(client, client.post("/api/kb/ops/kb-mine").json()["job_id"])
    assert st["status"] == "done"
    assert {"sessions", "extracted", "kept", "discarded"} <= set(st["result"])

def test_ops_vectorize_job(client, fake_milvus):
    _seed_db(1, 0)  # 1 条 pending chunk
    st = _wait(client, client.post("/api/kb/ops/kb-vectorize").json()["job_id"])
    assert st["status"] == "done" and st["result"]["vectorized"] == 1
    assert fake_milvus.upsert_calls == 1

def test_jobs_404(client):
    assert client.get("/api/kb/jobs/nope").status_code == 404

def test_kb_route_registered():
    from app.main import app
    assert any(r.path == "/kb" for r in app.routes)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_kb_console.py -v`
Expected: 新增 9 例 FAIL（路由 404 / 405），T5 的 8 例仍 PASS

- [ ] **Step 3: Implement**

1. `app/api/kb.py`：5 个 ops 端点 + `GET /jobs/{job_id}`；慢作业统一 `try: jid = submit(op, fn, ...) except JobAlreadyRunning: raise HTTPException(409, ...)`；reset 端点单 session 顺序执行、删除计数用 `session.execute(delete(...)).rowcount`
2. `app/main.py`：`from app.api.kb import router as kb_router` + `app.include_router(kb_router)` + `GET /kb` 返回 `FileResponse("static/kb.html")`
3. `tests/test_kb_console.py`：`make_client()` 改为 `TestClient(app.main 的 app)`

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_kb_console.py -v && pytest -q`
Expected: 17 例 PASS + 全量绿

- [ ] **Step 5: Commit**

```bash
git add app/api/kb.py app/main.py tests/test_kb_console.py
git commit -m "feat(ch03): /api/kb ops endpoints (seed-conv/reset/build/mine/vectorize) + /kb route

Co-Authored-By: AtomCode (qwen3.8-27b) <noreply@atomgit.com>"
```

---

### Task 7: 页面 static/kb.html + 导航入口 + 去重演示对话

**Files:**
- Create: `static/kb.html`、`data/conversations/demo_重复咨询.md`
- Modify: `static/index.html`（顶部导航 +「知识库」→ `/kb` 入口，样式沿用既有 nav）

**Interfaces:**
- Consumes: T5/T6 全部端点（形状见两任务 Interfaces）
- Produces: 无后端接口（纯前端 + 数据文件）；`kb.html` 区块锚点供验证：`#gate`（闸条）、`#sec-entry`（①）、`#sec-materials`（②）、`#sec-mine`（③）、`#sec-vector`（④）、`#sec-search`（⑤）、`#sec-recent`（⑥）

- [ ] **Step 1: 写 `static/kb.html`**

结构（spec §6.6，视觉沿用 `index.html` 的星露谷变量/字体/木纹面板——先读 `index.html` 再写）：
1. 顶部 `#gate` 库存闸条：知识块 / 待向量化 / Milvus 条数 / 关键条款 / 双写状态（ok 时绿、滞后时黄 + note、null 时灰 + note）
2. ① `#sec-entry`：文件名输入（前缀 `faq_`/`policy_`/`manual_` 实时提示将判定的 content_type，非法名即时红字）+ Markdown 文本域 + 「切块预览」→ 预览区（块序号/section_path/questions 列表/answer/is_key_clause 徽标）+「录入」按钮（勾选框：顺手向量化，默认开）
3. ② `#sec-materials`：材料表格（name/content_type/大小/块数/关键条款块数/features 徽标/「送预览」按钮）+ kb-build 作业按钮
4. ③ `#sec-mine`：三态计数（抽出/保留/丢弃）+ 批次数 + 可展开 staging 表 + seed-conv、kb-mine 按钮
5. ④ `#sec-vector`：pending / done / Milvus 三数并排 + kb-vectorize、kb-reset 按钮（`confirm()` 二次确认）
6. ⑤ `#sec-search`：查询输入 + top_k 选择（1–10，默认 3）+「检索」→ 左右两栏 A/B（dense 带 score 徽标 / like 无分；各栏独立显示错误）
7. ⑥ `#sec-recent`：最近入库表（id/category/问题摘要/状态徽标/时间）
JS 规则：统一 `api()` fetch 封装；慢作业 → 按钮置灰 + 记 job_id → **1.5s 间隔并行轮询 `GET /jobs/{id}` 与 `GET /inventory`**（库存数增长即进度）→ done 时 toast + 全区块刷新、failed 时红 toast 显示 error（截 200 字）；409 → toast「作业正在运行」并恢复按钮；初始加载拉一次全区块数据。

- [ ] **Step 2: 写 `data/conversations/demo_重复咨询.md`**

格式对照既有 `data/conversations/demo_*.md`（`user: `/`assistant: ` 行）。内容：≥1 条 QA **与 `data/knowledge/faq_商品.md` 的某 faq 块近义**（措辞尽量贴近目标块文本，cosine ≥0.92 留 T8 真实链路校准）+ ≥1 条库外新 QA（应 kept）。文件头用注释行说明用途（非 user:/assistant: 前缀，seed 会忽略）。

- [ ] **Step 3: `static/index.html` 导航加入口**

顶部 nav 加「知识库」链接 → `/kb`（样式与既有入口一致）。

- [ ] **Step 4: Verify**

Run: `pytest -q`（后端全量绿，页面不影响）
Run（开发服务器若未开则 `bash_start` 起 `python -m uvicorn app.main:app --port 8000`）: `curl -s http://127.0.0.1:8000/kb | grep -c 'id="sec-'` → Expected: ≥6
Run: `curl -s http://127.0.0.1:8000/ | grep -c '/kb'` → Expected: ≥1
人工（请用户过一眼）：六区块渲染、① 一轮预览+录入、⑤ 一次 A/B 检索。

- [ ] **Step 5: Commit**

```bash
git add static/kb.html static/index.html data/conversations/demo_重复咨询.md
git commit -m "feat(ch03): /kb console page, nav entry, dedup demo conversation

Co-Authored-By: AtomCode (qwen3.8-27b) <noreply@atomgit.com>"
```

---

### Task 8: e2e 验收（真实链路，6 项）

**Files:**
- 不改产品代码；如验收 2 需校准 `data/conversations/demo_重复咨询.md` 措辞则 amend 该文件；结果记入 `dev-notes/ch03.md`（滚动追加）与 `.superpowers/sdd/ch03-plan/progress.md`

**Interfaces:**
- Consumes: T1–T7 全部；真实 `.env`（MaaS 端点 + SiliconFlow + Milvus 192.168.1.101:19530 + MySQL）

- [ ] **Step 1: 基线重置**

页面或 API 执行 kb-reset → 库存闸条归零；`kb-build {vectorize: true}` 重建 3 份既有材料 → 闸条恢复（记录块数基线 N0）。

- [ ] **Step 2: 验收 1（手工录入）**

① 贴新文档 `faq_配送.md`（含库外新事实，如自提点信息）→ 预览切块正确 → 录入（勾选向量化）→ 闸条 +N、⑥ 见新块、⑤ 用新事实查询可召回。

- [ ] **Step 3: 验收 2（挖掘 + 去重演示）**

seed-conv（5 份对话，含 demo_重复咨询）→ kb-mine → staging：`extracted>0`、`kept>0`、**`discarded>0`**；若 `discarded==0`，校准 demo_重复咨询.md 中重复 QA 的措辞（对目标 faq 块实测 cosine ≥0.92）后重跑：`kb-reset` 会清 staging（conversations/messages 不受影响，kb-mine 以 DB 为源可直接重挖全部会话）→ `kb-build` → `kb-mine`。

- [ ] **Step 4: 验收 3（pending 补齐）**

① 以「不向量化」录入另一份小文档 → pending>0 → kb-vectorize → pending=0。

- [ ] **Step 5: 验收 4（全量重置）**

kb-reset → 三处清零、Milvus 集合消失（`row_count` 接口报 null 或 0）→ kb-build 重建恢复至 N0+（新文档在盘则一并重建）。

- [ ] **Step 6: 验收 5（检索自测 A/B）**

⑤ 查「邮费是多少」→ dense 命中 KB（score ≥0.55）；like **无命中**（旧 faq 表故意无邮费条目）——截图/记录两栏输出。

- [ ] **Step 7: 验收 6（回归）**

Run: `pytest -q` → 全量绿
Run: `python evals/run_eval.py` → 检索段结果与 Ch03 交付时一致
`/chat` 手测一轮（工具调用 + SSE 正常）。

- [ ] **Step 8: 收尾提交**

```bash
git add data/conversations/demo_重复咨询.md dev-notes/ch03.md .superpowers/sdd/ch03-plan/progress.md
git commit -m "chore(ch03): /kb e2e acceptance passed; dev-notes + ledger updated

Co-Authored-By: AtomCode (qwen3.8-27b) <noreply@atomgit.com>"
```