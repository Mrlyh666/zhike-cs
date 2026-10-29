# Ch04 RAG 进阶 实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 客服系统检索质量升级——Milvus 原生 BM25 混合检索 + RRF 融合 + bge-reranker 精排 + 生成质量控制(引用/拒答/低置信池) + 四策略评估体系。

**Architecture:** 检索只挂 query_faq 工具链路(query 改写 → dense+BM25 hybrid_search RRF → rerank Top-10 → 首尾交错组装)；生成后二次结构化自评 useful,不足则拒答并落池；评估脚本参数化四策略对比,裁判判编造落 faith_cases 台账。

**Tech Stack:** Milvus 2.5.12(原生 BM25 + hybrid_search RRFRanker)、pymilvus 2.6.15、SiliconFlow(BGE-M3 embedding + bge-reranker-v2-m3 rerank)、FastAPI + LangChain + SQLAlchemy(MySQL 权威)。

**Spec:** `docs/ch04-spec.md`(拍板 1–13 + builder check 处置);需求权威 `docs/ch04-requirements.md`(含用户 DDL)。

## Global Constraints

- Milvus 服务端 2.5.12 已部署(192.168.1.101:19530,DaoCloud arm64 镜像);pymilvus 2.6.15 客户端。
- 混合检索:dense 向量与 BM25 各召回 **Top-50**,`hybrid_search` 配 `RRFRanker(k=60)` 融合。
- BM25:text 字段挂 `Function(FunctionType.BM25)`,中文分词用内置中文 tokenizer(`analyzer_params={"tokenizer": "jieba"}`;需求所写"内置 chinese analyzer"在 Milvus 2.5 的 API 名即 jieba);sparse 路检索直接传 query 原文,服务端转稀疏。
- rerank:`POST https://api.siliconflow.cn/v1/rerank`,model `BAAI/bge-reranker-v2-m3`(已实测 200);精排 **Top-10**;组装 prompt 按 `1,3,5,…,6,4,2` 首尾交错。
- `kb_min_score=0.55` 只作用于 rerank 后相关分;检索不到/低于阈值 → 显式拒答,**不入池**(拍板 7);入池仅 `self_check`(useful=false)。
- `query_faq` 契约不变(Ch02 评估集 + 其余 4 工具不动);引用编号/自评/落池/改写仅在 query_faq 工具路径生效(拍板 12)。
- useful 自评 = 生成后**二次结构化调用**(with_structured_output,同 /extract 套路);二次调用异常 → 默认 useful=true 不落池(宁漏不误)。
- citations 快照 K=10(喂给模型的全集),字段 `{n, chunk_id, section_path, source_id, question, answer}`;SSE 新帧 `{type:"citations", items:[...]}`,旧前端不受影响。
- 评估集 ~48 题,四桶 `A_policy/B_model/C_colloquial/E_multi` 各 ~12(桶内嵌难度梯度);四策略 `pure_dense/pure_bm25/hybrid/hybrid_rerank`;检索段 Recall@5/Recall@10 + MRR 分桶,生成段 Faithfulness 主模型自判;报告落 `evals/reports/`。
- faith_cases 一题一行(`uk_eval_id`)幂等:重复判编造刷新快照 + `seen_count+1`;「已解决/无需解决」复发自动退回「未解决」且 `resolution` 清空,`resolved_at` 保留。
- 两张新表 DDL 以用户原文为权威(`docs/ch04-requirements.md`),远程 MySQL 执行,SQLAlchemy 模型对齐;测试一律 conftest sqlite 覆盖,不触真实外部服务。
- 新增 .env 项只允许 `RERANK_MODEL`(默认 BAAI/bge-reranker-v2-m3),不得加其他配置。
- 分支 `feat/ch04-rag-advanced`;Conventional Commits scope `ch04`;提交尾部 `Co-Authored-By: AtomCode (glm5.3-flash) <noreply@atomgit.com>`;每任务粒度提交。
- 涉及 FastAPI/SQLAlchemy/LangChain/Milvus API 实现前先查最新文档(本计划已核实 pymilvus hybrid/BM25 用法,见上)。
- 前端(static/index.html)是 Vibe Coding 例外:不做 TDD/评审,用户描述效果直接改。

## Review Focus

spec 暗示但任务测试之外最容易咬人的输入类(每条已指派钉测试):

1. **改写 LLM 输出畸形/超时/拒答式回复** → `rewrite_query` 必须兜底回退原 query,绝不抛到 /chat。→ 钉于 T4 Step 1 测试。
2. **rerank API 失败/超时/限流** → hybrid 管线降级返回 RRF 融合结果(不 rerank),不炸 /chat。→ 钉于 T5 Step 1 测试。
3. **答案角标越界**([n] > 证据条数) → citations 映射容错,前端显示"来源 n"占位不炸。→ 钉于 T7 Step 1 测试(映射函数)。
4. **自评二次调用异常** → 捕获后按 useful=true 处理,不落池不拒答。→ 钉于 T7 Step 1 测试。
5. **faith_cases 幂等与复发** → 同 eval_id 二次判编造:快照刷新 + seen_count+1;已解决复发退回未解决且 resolution 清空、resolved_at 保留。→ 钉于 T9 Step 1 测试。
6. **BM25 查询纯符号/改写后为空** → milvus sparse 路行为未定,hybrid_search 调用须捕获并降级 dense-only。→ 钉于 T5 Step 1 测试。

---

### Task 1: DDL 执行 + 两张新表的 SQLAlchemy 模型

**Files:**
- Modify: `app/db/models.py`(追加两个模型)
- Test: `tests/test_ch04_models.py`(新)
- 远程 MySQL: 执行 `docs/ch04-requirements.md` 内 DDL 原文(权威)

**Interfaces:**
- Consumes: `app/db/models.py` 既有 Base/Conversation。
- Produces: `LowConfidenceQuestion`(字段: id/conversation_id/raw_question/source/reason/created_at;source 取值 `retrieval_low_conf|self_check|user_feedback`)、`FaithCase`(字段: id/eval_id/bucket/query/strategy/answer/reason/citations/judge_model/status/seen_count/first_seen_at/last_seen_at/resolution/resolved_at;status 取值 `未解决|已解决|无需解决`)。后续任务按此引用。

- [ ] **Step 1: 写失败测试** `tests/test_ch04_models.py`

```python
def test_low_confidence_question_roundtrip():
    # sqlite create_all 下插入 + 读回:source 枚举值、reason 可空、created_at 默认非空
def test_faith_case_defaults():
    # 默认 status="未解决"、seen_count=1、strategy="hybrid_rerank"、citations=None
```

- [ ] **Step 2: 跑测试确认失败**(ImportError: cannot import name 'LowConfidenceQuestion')
- [ ] **Step 3: 实现两个模型**——列名/类型/默认值与用户 DDL 逐列对齐(BIGINT→BigInteger, ENUM→.Enum, JSON→JSON, DATETIME→DateTime server_default=func.now());sqlite 下 create_all 兼容(ENUM 走 VARCHAR)。远程 MySQL 用 mysql client 带 `--default-character-set=utf8mb4` 执行 DDL(ENUM 中文值防 double-encode,DDL 内已含 `SET NAMES utf8mb4`)。
- [ ] **Step 4: 远程库验证** `mysql -h 192.168.1.101 -uroot -p1234 --default-character-set=utf8mb4 mewhelp -e "SHOW CREATE TABLE faith_cases\G"` → 中文 ENUM 值无乱码。
- [ ] **Step 5: 跑测试 PASS + `pytest -q` 全量绿**
- [ ] **Step 6: Commit** `feat(ch04): low-confidence pool and faith-case ledger models`

---

### Task 2: Milvus collection schema 重建(text + sparse + BM25 function)

**Files:**
- Modify: `app/knowledge/builder.py`(ensure_collection 的 schema 定义、insert 行带 text)
- Modify: `docker-compose.milvus.yml`(若需注释补充)
- Test: `tests/test_kb_builder.py`(追加)

**Interfaces:**
- Consumes: 既有 `MilvusKB`(ensure_collection/upsert/row_count/drop_collection/search)与 `_vector_text`。
- Produces: `ensure_collection(dim)` 建 `knowledge` collection:保留 `id`(pk)/`vector`(FLOAT_VECTOR dim, COSINE/HNSW)/元数据字段,新增 `text`(VARCHAR max_length=4096, enable_analyzer + `{"tokenizer":"jieba"}`)+ `sparse`(SPARSE_FLOAT_VECTOR, BM25 function 输出,`input_field_names=["text"]`);`upsert(ids, vectors, rows)` 的 rows 必须含 `text`(服务端自动生成 sparse,**insert 行不传 sparse**)。

- [ ] **Step 1: 写失败测试**

```python
def test_upsert_rows_carry_text(fake_milvus):
    # build_from_dir 后 fake 收到的 rows 每行含 text=_vector_text(chunk),不含 sparse 键
def test_schema_has_bm25_function(fake_milvus_schema_capture):
    # fake 记录 ensure_collection 的 schema 构造参数:含 SPARSE_FLOAT_VECTOR 字段与 BM25 function(jieba analyzer)
```

- [ ] **Step 2: 跑测试确认失败**(rows 无 text 键 / schema 无 function)
- [ ] **Step 3: 实现**——pymilvus API(已核实官方 2.5 文档):`schema.add_field("text", DataType.VARCHAR, max_length=4096, enable_analyzer=True, analyzer_params={"tokenizer": "jieba"})`;`schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)`;`schema.add_function(Function(name="bm25", function_type=FunctionType.BM25, input_field_names=["text"], output_field_names="sparse"))`。实现前用 Context7/web 复核 pymilvus 2.6.15 的 `Function` 导入路径。
- [ ] **Step 4: 跑测试 PASS + 全量绿**
- [ ] **Step 5: Commit** `feat(ch04): milvus schema with native bm25 (jieba analyzer)`

---

### Task 3: rerank 客户端(SiliconFlow bge-reranker-v2-m3)

**Files:**
- Create: `app/knowledge/reranker.py`
- Modify: `app/core/config.py`(+`rerank_model: str = "BAAI/bge-reranker-v2-m3"`,唯一新增 .env 项)
- Test: `tests/test_reranker.py`(新)

**Interfaces:**
- Consumes: embedding.py 的重试/错误约定(httpx,瞬时失败重试 1 次,错误信息不含 key)。
- Produces: `rerank(query: str, documents: list[str], top_n: int, *, client: httpx.Client | None = None) -> list[dict]`——按 relevance_score 降序,每项 `{"index": int(原 documents 下标), "score": float}`;key 未配置/不可重试失败抛 `RerankUnavailable`(新异常,与 EmbeddingUnavailable 同级)。

- [ ] **Step 1: 写失败测试**(httpx.MockTransport 桩,不出网)

```python
def test_rerank_orders_and_maps_index():
    # 桩返回 results=[{index:1,score:0.9},{index:0,score:0.1}] → 输出按 score 降序 [{index:1,...},{index:0,...}]
def test_rerank_unavailable_when_no_key():
def test_rerank_retries_once_on_5xx_then_raises():
```

- [ ] **Step 2: 跑测试确认失败**(模块不存在)
- [ ] **Step 3: 实现** `reranker.py`(端点 `https://api.siliconflow.cn/v1/rerank`,payload 含 `model/query/documents/top_n`)
- [ ] **Step 4: 跑测试 PASS + 全量绿**
- [ ] **Step 5: Commit** `feat(ch04): siliconflow rerank client (bge-reranker-v2-m3)`

---

### Task 4: Query 改写归一(LLM)

**Files:**
- Create: `app/knowledge/query_rewrite.py`
- Test: `tests/test_query_rewrite.py`(新)

**Interfaces:**
- Consumes: `get_llm()`(app/core/llm.py);System/PromptTemplate 风格沿用 app/prompts。
- Produces: `rewrite_query(query: str, *, llm=None) -> str`——返回归一改写后的标准问法(含同义词扩展,如"这玩意咋清洗"→"保温杯怎么清洗 消毒 洗涤方式");**任何异常(LLM 超时/输出畸形/空串/拒绝回复)都回退返回原 query,绝不抛**;输入 strip 后为空直接原样返回。

- [ ] **Step 1: 写失败测试**(桩 LLM)

```python
def test_rewrite_normalizes_colloquial():
    # 桩返回 "保温杯怎么清洗 消毒" → 原样返回
def test_rewrite_falls_back_on_bad_llm_output():
    # 桩抛异常/返回空串/返回 JSON 垃圾 → 均返回原 query
def test_rewrite_passthrough_empty():
```

- [ ] **Step 2: 跑测试确认失败**
- [ ] **Step 3: 实现**(prompt 要求单行输出改写问法;`try/except Exception` 全兜底)
- [ ] **Step 4: 跑测试 PASS + 全量绿**
- [ ] **Step 5: Commit** `feat(ch04): llm query rewrite with fail-open fallback`

---

### Task 5: retriever.hybrid_search(dense + BM25 → RRF → rerank)

**Files:**
- Modify: `app/knowledge/retriever.py`(追加 hybrid 检索;既有 `semantic_search`/`RetrievalUnavailable` 不动)
- Test: `tests/test_kb_retriever.py`(追加)

**Interfaces:**
- Consumes: T2 schema(sparse/text)、T3 `rerank`、`embed_query`、`MilvusKB`。
- Produces:
  - `hybrid_search(query: str, top_k: int = 5, *, milvus, embed, rerank_fn=None, filter_expr: str | None = None) -> list[dict]`——dense(embed(query), Top-50) + sparse(query 原文, Top-50) → `hybrid_search([reqs], RRFRanker(k=60), limit)` → rerank 精排 Top-k(rerank_fn=None 则跳过,直接 RRF 前 k);命中项 `{"id", "score", "question", "answer", "category", "content_type", "section_path", "source_id", "chunk_id"}`(score 为 rerank 分或 RRF 分,字段随策略)。
  - 失败语义:embed/milvus 异常 → 抛 `RetrievalUnavailable`(沿用);**rerank_fn 抛异常 → 降级返回 RRF 前 k,不抛**(Review Focus 2);sparse 路异常(纯符号/空词) → 降级 dense-only(Review Focus 6)。
  - `AnnSearchRequest` 构造:dense `{"metric_type": "COSINE"}`、sparse `{"metric_type": "BM25"}`,两路同 `expr=filter_expr`。

- [ ] **Step 1: 写失败测试**(fake milvus 的 `hybrid_search` 记录 reqs 并返回固定 hits;fake embed;fake rerank_fn)

```python
def test_hybrid_fuses_two_requests_with_rrf(fake_milvus):
    # 断言 fake 收到 2 个 AnnSearchRequest(dense+sparse)、ranker 为 RRFRanker、limit=50
def test_hybrid_applies_rerank_and_top_k():
    # rerank_fn 重排后取 top_k,输出 score=rerank 分,index 映射回原 hit
def test_hybrid_degrades_to_rrf_when_rerank_fails():
def test_hybrid_degrades_to_dense_when_sparse_errors():
def test_hybrid_passes_filter_expr_to_both_requests():
```

- [ ] **Step 2: 跑测试确认失败**(hybrid_search 未定义)
- [ ] **Step 3: 实现**(pymilvus `AnnSearchRequest/RRFRanker` 已核实;fake milvus 接口在本文件既有 fake 上扩展)
- [ ] **Step 4: 跑测试 PASS + 全量绿**
- [ ] **Step 5: Commit** `feat(ch04): hybrid_search with rrf fusion and rerank degrade paths`

---

### Task 6: query_faq 升级(改写 → hybrid+rerank → 阈值拒答)

**Files:**
- Modify: `app/tools/faq.py`(query_faq 内部管线;函数签名与 JSON 契约不变)
- Test: `tests/test_chat_tools.py`(追加桩测试;既有 5 例必须原样绿)

**Interfaces:**
- Consumes: T4 `rewrite_query`、T5 `hybrid_search`、`kb_min_score=0.55`。
- Produces: query_faq 行为——①`rewrite_query` 归一;②`hybrid_search(..., rerank_fn=rerank)`;③全部命中分 < 0.55 或无命中 → `{"found": False}`(沿用现有"查不到"语义,**不入池**);④命中 → `{"found": True, "faqs":[...]}`,faqs 项扩展 `{"question", "answer", "category", "score", "chunk_id", "section_path", "source_id"}`(新增字段向后兼容,旧字段不动);⑤ LIKE 降级路径与 `RetrievalUnavailable` 处理沿用 Ch03;⑥ registry 超时覆盖不变。

- [ ] **Step 1: 写失败测试**(桩 rewrite/hybrid/rerank,monkeypatch faq 模块命名空间)

```python
def test_query_faq_hybrid_hit_with_score_and_refs():
def test_query_faq_rejects_below_threshold():
    # 全部命中 0.4x → found=False
def test_query_faq_keeps_contract_when_kb_unavailable():
    # hybrid 抛 RetrievalUnavailable → LIKE 降级(既有行为)
```

- [ ] **Step 2: 跑测试确认失败**
- [ ] **Step 3: 实现**(复用 hybrid_search,不复制管线逻辑;LIKE 降级代码不动)
- [ ] **Step 4: 跑测试 PASS + 全量绿(Ch02 评估集相关既有测试必须全绿)**
- [ ] **Step 5: Commit** `feat(ch04): query_faq upgraded to rewrite + hybrid + rerank pipeline`

---

### Task 7: 生成质量控制(引用编号 + citations 帧 + useful 自评落池)

**Files:**
- Modify: `app/api/chat.py`(query_faq 工具路径:证据组装 [n] 首尾交错、SSE citations 帧、生成后二次自评、落池)
- Modify: `app/prompts/system.py`(负面知识清单 + 引用编号规则 + 证据块格式)
- Create: `app/db/pool.py`(`add_low_confidence_question(session_id, raw_question, reason) -> None`,source='self_check',conversation_id 可空;独立小模块,chat.py 不直接写 ORM)
- Test: `tests/test_chat_qc.py`(新);`tests/test_system_prompt.py`(追加)

**Interfaces:**
- Consumes: T6 query_faq 的扩展 faqs 字段(chunk_id/section_path/source_id)、LowConfidenceQuestion(T1)、既有 /chat SSE 帧协议。
- Produces:
  - 证据组装:`build_evidence_block(hits: list[dict]) -> tuple[str, list[dict]]`——交错排序 `[1,3,5,7,9,10,8,6,4,2]` 规则(不足 10 条按同规则截断),返回 (prompt 证据文本, citations items `[{n, chunk_id, section_path, source_id, question, answer}]`)。
  - SSE 新帧:`{"type":"citations","items":[...]}`(工具路径命中时推一次);`{"type":"refuse","reason": str}`(自评不足时推)。
  - 自评:`judge_usefulness(question: str, answer: str, evidence_block: str, *, llm=None) -> bool`——with_structured_output 结构化(useful: bool, reason: str);**任何异常 → True(宁漏不误,Review Focus 4)**;useful=False → 推 refuse 帧 + `add_low_confidence_question`。
  - System Prompt 增量:负面知识清单(不承诺具体到账时间/退款金额/维修结果,以页面与人工客服为准)+ 仅依据证据回答 + 关键句尾标 [n] + 证据不足输出拒答话术。

- [ ] **Step 1: 写失败测试**

```python
def test_build_evidence_block_interleaves_and_captures_citations():
    # 3 条命中 → 顺序 [1,3,2] 或按规则;items 的 n 与文本块 [n] 一一对应
def test_citation_mapping_tolerates_out_of_range():
    # 映射函数对 n>len(items) 返回占位不抛(Review Focus 3)
def test_judge_usefulness_defaults_true_on_error():
def test_refuse_path_persists_low_confidence_row():
    # 桩链路:useful=False → sqlite 出现一行 source='self_check', raw_question=原话
```

- [ ] **Step 2: 跑测试确认失败**
- [ ] **Step 3: 实现**(自评 prompt 单独小模板放 app/prompts;SSE 帧发射点在第二枪收敛后)
- [ ] **Step 4: 跑测试 PASS + 全量绿(既有 /chat 契约测试原样绿)**
- [ ] **Step 5: Commit** `feat(ch04): evidence citations, refusal and self-check pool entry`

---

### Task 8: 数据资产(B_model 型号文档 + 评估集 48 题)

**Files:**
- Create: `data/knowledge/faq_保温杯型号.md`(演示型号 FAQ:ST-500/ST-800 等,含型号/容量/材质/售后,内容为虚构演示数据,拍板 11)
- Create: `evals/ch04_evalset.json`(48 题:A_policy/B_model/C_colloquial/E_multi 各 ~12;字段 `{"id","bucket","difficulty","query","ground_truth_chunk_ids","expected_bucket_behavior"}`;ground_truth 对应 build 后 MySQL chunk 的 id——由构造脚本回填)
- Create: `evals/build_ch04_evalset.py`(造集辅助:读取 build 后的 chunk id,把 ground_truth 以 section_path/question 前缀定位回填成 chunk_id;同时校验字段完整性)
- Test: `tests/test_ch04_evalset.py`(新,结构校验)

**Interfaces:**
- Consumes: T2 新 schema 的 kb-build(型号文档入库后才有 chunk_id)。
- Produces: 48 题评估集(每题含 bucket/difficulty/query/ground_truth_chunk_ids);B_model 题的 query 含具体型号(ST-500 等),供 pure_bm25 路验证(验收 2)。

- [ ] **Step 1: 写失败测试**(结构校验:48 题、四桶各≥10、字段齐、difficulty∈易/中/难、ground_truth 非空)

```python
def test_evalset_shape_and_buckets():
```

- [ ] **Step 2: 跑测试确认失败**(文件不存在)
- [ ] **Step 3: 造数据**——①写型号文档;②真实链路 kb-reset+kb-build(含型号文档);③`build_ch04_evalset.py` 按四桶×难度梯度造 48 题(逐题手写 query + 指定目标 section_path),回填 ground_truth_chunk_ids;④结构测试转绿。
- [ ] **Step 4: 抽查验证**——`python evals/build_ch04_evalset.py --check`:每题 ground_truth 均能在库中定位到 chunk。
- [ ] **Step 5: Commit** `feat(ch04): model-faq knowledge doc and 48-item graded evalset`

---

### Task 9: 四策略评估(Recall@K/MRR 分桶 + Faithfulness 裁判落台账)

**Files:**
- Modify: `evals/run_eval.py`(新增四策略检索对比与生成段;既有 14 例样本段保留不删)
- Modify: `app/knowledge/faith.py`(新:faith_cases 台账写入 `upsert_faith_case(...)`,uk_eval_id 幂等 + 复发退回)
- Test: `tests/test_faith_ledger.py`(新);`tests/test_eval_report.py`(新,报告结构)

**Interfaces:**
- Consumes: T5 hybrid_search(strategy 参数化: `pure_dense`=semantic_search / `pure_bm25`=仅 sparse 路 / `hybrid`=RRF / `hybrid_rerank`=RRF+rerank)、T7 证据组装与生成链、FaithCase(T1)、`get_llm`。
- Produces:
  - `run_retrieval_eval(evalset, strategy) -> dict`(Recall@5/Recall@10、MRR,按桶分组)。
  - `run_faithfulness_eval(evalset, strategy) -> list[dict]`(四策略全量生成不拒答;主模型逐句核对引用判编造;判编造 → `upsert_faith_case`,citations 存当轮喂给模型的全集快照)。
  - `upsert_faith_case(case: dict) -> None`——同 eval_id:刷新 answer/reason/citations/strategy/last_seen_at + seen_count+1;status∈{已解决,无需解决} → 退回"未解决"、resolution 清空、resolved_at 保留(Review Focus 5)。
  - 报告:`evals/reports/ch04_<YYYYMMDD>.md`(四策略 × 四桶矩阵)。

- [ ] **Step 1: 写失败测试**(sqlite 桩)

```python
def test_upsert_faith_case_creates_then_updates_seen_count():
def test_faith_case_relapse_resets_status_and_clears_resolution():
def test_report_renders_strategy_bucket_matrix():
```

- [ ] **Step 2: 跑测试确认失败**
- [ ] **Step 3: 实现**(裁判 prompt:输入答案+citations 全集,逐句判"证据里没有"的句子,输出 JSON;judge_model=Settings().model_name)
- [ ] **Step 4: 跑测试 PASS + 全量绿**
- [ ] **Step 5: Commit** `feat(ch04): four-strategy eval with faithfulness ledger`

---

### Task 10: 前端引用弹层 + 满意度反馈(Vibe Coding,无 TDD/评审)

**Files:**
- Modify: `static/index.html`(仅前端)

**Interfaces:**
- Consumes: T7 的 `{"type":"citations","items":[...]}` SSE 帧。
- Produces: ①回答气泡内 `[n]` 渲染为可点角标,点击弹层显示来源 chunk 的 question/answer 原文 + section_path(n 越界显示占位);②每段回答左下角满意度反馈 👍/👎:点击点亮所选、显示「已反馈」并一次性锁定(禁用再点),**纯前端状态,不发请求**(数据飞轮入口留 ch09)。

- [ ] **Step 1: 实现**(SSE citations 帧缓存到气泡;角标解析用文本正则,esc() 覆盖弹层内容)
- [ ] **Step 2: 人工过页**(用户验收时一并过)
- [ ] **Step 3: Commit** `feat(ch04): clickable citations and feedback widget on chat page`

---

### Task 11: e2e 验收(需求 4 项)+ 交付

**Files:**
- Modify: `dev-notes/ch04.md`(滚动追记);台账 `.superpowers/sdd/ch04-plan/progress.md`

- [ ] **Step 1: 真实链路重灌**——`/api/kb/ops/kb-reset` → `kb-build`(新 schema:含型号文档,6 份材料)
- [ ] **Step 2: 四策略报告**——`python evals/run_eval.py --strategy all` → `evals/reports/ch04_*.md` 四策略×四桶数字(验收 1)
- [ ] **Step 3: BM25 型号命中**——评估报告 B_model 桶 × pure_bm25 的 Recall 证据;或直接 curl query_faq 问"ST-500 容量多少"(验收 2)
- [ ] **Step 4: 引用定位**——`/chat` SSE 问库内问题 → citations 帧 n→section_path 映射正确;前端点角标见原文(验收 3)
- [ ] **Step 5: 拒答入池**——问库外问题(如"你们公司注册地址在哪") → 明确拒答帧 + `SELECT * FROM low_confidence_questions WHERE source='self_check'` 有该原话(验收 4)
- [ ] **Step 6: 回归**——`pytest -q` 全量绿;Ch03 14 例检索样本结果不劣化
- [ ] **Step 7: 收尾提交 + dev-notes 收口**

---

## 任务依赖图

```
T1(models) ─────────────┬──────────────→ T7(落池) → T9(台账)
T2(schema) → T5(hybrid) → T6(query_faq) → T7(qc) → T9(生成段) → T11
T3(rerank) ↗   ↖ T4(rewrite) ↗
T8(数据) ────────────────────────────────────────────────→ T11
T10(前端,依赖 T7 帧协议,可与 T8-T9 并行)
```

**执行顺序**:T1 → T2 → T3 → T4 → T5 → T6 → T7 → T8 → T9 → T10(可提前) → T11。



