# Ch03 · 知识库与向量检索 实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 给 mewhelp 建知识库:Markdown 结构感知切分 + 历史对话挖知识,双写 MySQL(权威源)+ Milvus(BGE-M3 向量),`query_faq` 从 LIKE 查表换成 dense 向量 Top-K 检索,工具契约不变。

**Architecture:** 拍板见 `docs/ch03-spec.md` §4(12 项)——Milvus standalone 跑 192.168.1.101 Docker;BGE-M3 走 SiliconFlow OpenAI 兼容接口(1024 维);Milvus 主键显式对齐 MySQL 自增 id、只当索引,命中回 MySQL 取原文;双写按主键幂等(pending→done),中断重跑补漏;挖掘走暂存表+向量阈值去重(仅 faq/qa 类互比);旧 faq 表迁移保留。

**Tech Stack:** Python 3 / FastAPI / SQLAlchemy 2.x + PyMySQL / MySQL 8(远程 192.168.1.101) / Milvus standalone(docker, pymilvus) / SiliconFlow BAAI/bge-m3 / LangChain `@tool`(契约不变) / pytest(asyncio_mode=auto)。

**Spec:** `docs/ch03-spec.md`(计划从 spec 出发,执行者须同时读它)

## Global Constraints

- 技术栈定死:BGE-M3 + Milvus + MySQL 权威源;实现中发现矛盾或走不通,**停下问用户,不得自行换方案**
- 表结构以 `docs/ch03-requirements.md` 里的 **DDL 原文**为准,逐字段对齐;建表在远程 MySQL 192.168.1.101(沿用 Ch02 拍板)
- `query_faq` 入参出参契约不变(Ch02 评估集与其余四个工具不动);旧 Faq 模型/seed/测试**全部保留**,本章只增不改删
- `SILICONFLOW_API_KEY` 未配置时的降级:切分/MySQL 双写/挖知识暂存照常,Milvus 写入与在线检索返回明确错误"嵌入服务未配置"(spec 拍板 2)
- 涉及 Milvus/pymilvus、SiliconFlow、SQLAlchemy 写法,该任务实现前先 Context7 查最新文档(用户工作要求 3)
- 测试一律走 `tests/conftest.py` 的 sqlite:// 覆盖 + 外部桩(SiliconFlow/Milvus 不得出现在单测网络路径);真实链路只在评估集与验收阶段跑
- 每任务完成即 commit;`.env` 不入库
- 纯 Prompt/数据类任务(切分规则验证、检索召回、挖掘抽取)用评估集/标注样例验证替代 TDD,其余 TDD 照走

## Review Focus

1. **双写幂等**:任意一步中断(写完 MySQL 未写 Milvus / 写完 Milvus 未回填)重跑后终态一致,且不重复写 Milvus(主键 upsert)。测试见 Task 4。
2. **切分不留半截话**:重叠裁到最近句号;表格按行切每块带头。测试见 Task 3。
3. **契约不变**:`query_faq(keyword)->str` 签名、`{"found": false}` 语义、错误路径(超时/失败→tool_error)与 Ch02 完全一致。测试见 Task 5。
4. **挖知识吸收重复**:重抽产生的重复暂存行必须被去重阶段标 discarded,不污染 knowledge_chunks。测试见 Task 6。
5. **降级路径**:无 key/无 Milvus 时各入口的错误信息可判定、不炸进程。测试见 Task 2/4/5。

---

### Task 1: 基建——DDL 建表(远程 MySQL)+ 模型 + 配置增量 + Milvus compose

**Files:**
- Create: `app/knowledge/__init__.py`、`app/knowledge/models.py`、`app/knowledge/config.py`
- Create: `docker/milvus/docker-compose.yml`(milvus-standalone + etcd + minio)
- Modify: `app/core/config.py`(只增 Settings 字段:`milvus_uri`/`siliconflow_api_key`/`embed_model`/`embed_dim`/`kb_top_k`/`kb_min_score`/`kb_dedupe_threshold`/`kb_chunk_max_chars`/`kb_overlap_chars`)、`.env.example`(对应行)、`requirements.txt`(增 `pymilvus`,版本 pip freeze 锁定)
- Test: `tests/test_kb_models.py`

**Interfaces:**
- Consumes: `app/db/session.py` 的 engine/SessionLocal(sqlite 测试覆盖沿用)
- Produces: 模型 `KnowledgeChunk` / `QaExtractionStaging`(字段/枚举/索引逐字对齐 DDL 原文;`vectorize_status`/`status` 用 Python 侧 str + CheckConstraint 模拟 ENUM 以兼容 sqlite);`app.knowledge.config` 无独立单例——全部进 `app.core.config.Settings`(现读,与 Ch02 一致)
- 运维步(非测试):远程 MySQL 执行 DDL 原文建表;`docker compose -f docker/milvus/docker-compose.yml up -d` 由用户在 192.168.1.101 执行(控制器把 compose 文件给用户,连不通即 BLOCKED 上报)

- [ ] **Step 1: Context7 查 pymilvus 当前版本的连接/集合创建 API**
- [ ] **Step 2: 写失败测试** `tests/test_kb_models.py`(sqlite):建两表;插入/回读 KnowledgeChunk(含 prev/next 自关联、vectorize_status 默认 pending)、Staging 行(status 默认 extracted)
- [ ] **Step 3: 跑测试确认失败** `pytest tests/test_kb_models.py -v` → FAIL
- [ ] **Step 4: 实现** models.py(DDL 对齐)、config 增量、compose 文件、requirements
- [ ] **Step 5: 跑测试确认通过**;全量 pytest 无回归
- [ ] **Step 6: 远程 MySQL 执行 DDL(SET NAMES utf8mb4)**,回读 `SHOW CREATE TABLE` 核对;compose 交给用户起 Milvus
- [ ] **Step 7: Commit** `feat(ch03): kb tables + models + config + milvus compose`

### Task 2: embedding.py——SiliconFlow BGE-M3 客户端

**Files:**
- Create: `app/knowledge/embedding.py`
- Modify: `requirements.txt`(若需 `httpx` 已有,不新增)
- Test: `tests/test_kb_embedding.py`

**Interfaces:**
- Consumes: `Settings.siliconflow_api_key` / `embed_model` / `embed_dim`
- Produces:
  - `embed_texts(texts: list[str]) -> list[list[float]]`——批量调 SiliconFlow `/v1/embeddings`(OpenAI 兼容),入参校验非空,维度断言==`embed_dim`,瞬时失败重试 1 次
  - `embed_query(text: str) -> list[float]`——单条便捷封装
  - 未配置 key:抛 `EmbeddingUnavailable("嵌入服务未配置")`(调用方按 Review Focus 5 转错误路径)

- [ ] **Step 1: Context7 查 OpenAI 兼容 embeddings 接口的批量入参/返回结构**
- [ ] **Step 2: 写失败测试**(httpx MockTransport 桩,不出网):正常批量返回维度一致;未配置 key 抛 EmbeddingUnavailable;5xx 重试 1 次后成功;持续 5xx 抛错
- [ ] **Step 3: 跑测试确认失败** → FAIL
- [ ] **Step 4: 实现 embedding.py**
- [ ] **Step 5: 跑测试确认通过**;全量无回归
- [ ] **Step 6: Commit** `feat(ch03): siliconflow bge-m3 embedding client`

### Task 3: chunking.py——Markdown 结构感知切分(纯函数,TDD)

**Files:**
- Create: `app/knowledge/chunking.py`
- Create: `tests/fixtures/sample_policy.md`(含多级标题/超长段落/Markdown 表格/关键条款句)
- Test: `tests/test_kb_chunking.py`

**Interfaces:**
- Consumes: `Settings.kb_chunk_max_chars`(默认 500)/`kb_overlap_chars`(默认 80)
- Produces:
  - `ChunkSpec` dataclass:`category` / `questions` / `answer` / `section_path` / `content_type` / `is_key_clause` / `source_id`(文档内唯一,如 `policy:退货政策:sec3#p2`)
  - `chunk_markdown(md_text: str, doc_name: str) -> list[ChunkSpec]`:
    - 按 `#`~`######` 标题树切节;section_path=上级标题路径;questions 无天然问法时=所在章节标题;category=上级标题路径(根文档名兜底)
    - 超长段落递归二分(段落→句→字);相邻块重叠 ≤kb_overlap_chars 且裁到最近句号(无句号退化为段落边界)
    - Markdown 表格:按行组块,每块首部复制表头行+分隔行
    - `is_key_clause`:块内含「必须/禁止/不得/不可/视为」任一强义务词
    - `content_type` 按文件名前缀约定:`faq_*.md`→faq、`policy_*.md`→policy、`manual_*.md`→manual

- [ ] **Step 1: 写失败测试**(至少 7 例):多级标题切出多节且 section_path 正确;超长节被递归切且任意块 ≤max_chars;重叠区文本两块间出现且**裁在句号后**(断言重叠首字符到下一个句号边界);表格两块各自以表头行开头;关键条款句 is_key_clause=1;faq 前缀文档 questions=真实问法(以 `**问:**` 行约定)、policy 前缀 questions=章节标题;块 source_id 唯一
- [ ] **Step 2: 跑测试确认失败** → FAIL
- [ ] **Step 3: 实现 chunking.py**(纯函数,零外部依赖)
- [ ] **Step 4: 跑测试确认通过**;全量无回归
- [ ] **Step 5: Commit** `feat(ch03): structure-aware markdown chunking`

### Task 4: builder.py——双写幂等 + migrate_faq(TDD,Milvus 桩)

**Files:**
- Create: `app/knowledge/builder.py`
- Test: `tests/test_kb_builder.py`

**Interfaces:**
- Consumes: Task 1 模型、Task 2 `embed_texts`、Task 3 `chunk_markdown`
- Produces:
  - `class MilvusKB`(可注入桩):`ensure_collection(dim)` / `upsert(ids, vectors, rows)` / `search(query_vec, top_k) -> list[dict]`;默认实现用 pymilvus 连 `MILVUS_URI`,测试注入内存桩
  - `build_from_dir(docs_dir: Path, milvus: MilvusKB, embed) -> dict`:读 `data/knowledge/*.md` → chunk_markdown → MySQL upsert(pending,按 `source_id` 幂等:已存在则跳过 MySQL 插入但**仍确保 Milvus 有该 id**)→ embed → milvus.upsert → 回填 vector_id+done;返回统计 {inserted, vectorized, skipped}
  - `rebuild_pending(milvus, embed) -> dict`:只捞 `vectorize_status='pending'` 补 Milvus+回填(**验收 2 的重跑入口**)
  - `migrate_faq() -> dict`:旧 `faq` 表 → knowledge_chunks(source_id=`legacy_faq:<id>`,content_type='faq',questions=[question]),幂等跳过;迁移后走同一双写
  - 全程 embed 异常:MySQL 已写 pending 即停,Milvus 不写;错误信息含"嵌入服务未配置"(降级契约)

- [ ] **Step 1: Context7 查 pymilvus MilvusClient upsert/search 显式主键集合写法**
- [ ] **Step 2: 写失败测试**(sqlite + 内存 Milvus 桩记录调用):首跑插入 pending→upsert→回填 done 全链;**中断模拟**(只跑 MySQL 段)后 `rebuild_pending` 把漏块补齐且 Milvus 对该 id 仅一次 upsert;同目录重跑 source_id 幂等 skipped;`migrate_faq` 幂等且 content_type=faq;embed 抛 EmbeddingUnavailable 时 MySQL 有 pending 行且函数向上抛出带"嵌入服务未配置"的错误
- [ ] **Step 3: 跑测试确认失败** → FAIL
- [ ] **Step 4: 实现 builder.py**
- [ ] **Step 5: 跑测试确认通过**;全量无回归
- [ ] **Step 6: Commit** `feat(ch03): dual-write kb builder with idempotent rebuild`

### Task 5: retriever.py + faq 改造 + registry 超时覆盖(TDD,Milvus/嵌入桩)

**Files:**
- Modify: `app/tools/faq.py`(内部实现替换,签名/返回契约不变)、`app/tools/registry.py`(按工具覆盖 timeout)
- Create: `app/knowledge/retriever.py`
- Test: `tests/test_kb_retriever.py`(并保证 `tests/test_tools_db.py` 旧契约用例仍绿)

**Interfaces:**
- Consumes: Task 2 embed、Task 4 `MilvusKB.search`、`Settings.kb_top_k`/`kb_min_score`
- Produces:
  - `semantic_search(query: str, top_k: int | None = None) -> list[dict]`:embed→milvus.search→**回 MySQL 按 id 取原文**→过滤 score<kb_min_score;返回 `[{"question":…, "answer":…, "category":…, "score":…}]`;EmbeddingUnavailable/Milvus 异常 → 返回空列表并记日志(由 faq 层转 `{"found": false}`?否——见下)
  - `query_faq` 改造:内部调 `semantic_search`;**契约保持**——命中若干条 → 返回 JSON(结构沿用 Ch02 的 faqs 数组+found=true);无命中或服务不可用 → `{"found": false, "error": …}`(沿用 Ch02 的"DB 故障可区分"语义:不可用时报 `kb 检索失败` 而非伪 found=false)
  - registry:`_TOOL_TIMEOUTS = {"query_faq": 15.0}`,`run_tool` 读表覆盖默认 5s

- [ ] **Step 1: 写失败测试**:semantic_search 桩链路(向量→id→MySQL 原文→score 过滤);低分全滤掉→空;EmbeddingUnavailable→faq 返回 `{"found": false, "error": "kb 检索失败"}`(非伪无命中);**契约回归**:faq 的 name/args_schema/返回 JSON 键与 Ch02 用例断言一致;registry 对 query_faq 用 15s(慢桩不触发超时)、其他工具仍 5s
- [ ] **Step 2: 跑测试确认失败** → FAIL
- [ ] **Step 3: 实现 retriever.py + faq 改造 + registry 超时表**
- [ ] **Step 4: 跑测试确认通过**;全量无回归(重点 Ch02 的 test_tools_db/test_registry)
- [ ] **Step 5: Commit** `feat(ch03): semantic retrieval replaces like in query_faq`

### Task 6: dig.py——对话挖知识 CLI(TDD,LLM/嵌入桩)

**Files:**
- Create: `app/knowledge/dig.py`、`docs/kb/dig-prompt.md`(抽取指令 + 输出 JSON schema 规格)
- Test: `tests/test_kb_dig.py`

**Interfaces:**
- Consumes: `messages` 表(按 session_id 聚合 user/assistant 对,忽略 tool 帧)、`data/conversations/*.md`(样例对话,格式:分隔线切轮,user:/assistant: 前缀)、Task 2 embed、Task 4 双写、`get_llm()`(拍板 9)
- Produces:
  - `extract_qa(session_text: str) -> list[dict]`:LLM 严格 JSON 数组输出 `[{"question":…, "answer":…}]`;解析失败返回 `[]` 并记日志(单会话失败不中断批)
  - `run_dig(batch_size: int = 10, milvus, embed, llm) -> dict`:取未处理会话(暂存表无该 source_ref 记录且…见拍板 8:按 source_ref 是否已有 staging 行跳过——重抽仅发生在中断批)→ 逐会话 extract → 写 staging(extracted, batch_no=时间戳批次) → 全量 extracted 去重(embed 余弦 ≥kb_dedupe_threshold vs 库内 faq/qa 类 + 批内;**policy/manual 永不作靶子**)→ kept 入 knowledge_chunks(双写同 Task 4)→ 返回 {sessions, extracted, kept, discarded}
  - CLI:`python -m app.knowledge.dig`

- [ ] **Step 1: 写抽取 Prompt 规格** `docs/kb/dig-prompt.md`(指令:只抽真实问答、忽略工具调用过程、输出 JSON 数组、单会话最多 5 对)
- [ ] **Step 2: 写失败测试**(LLM/嵌入全桩):正常批抽取→staging 落 extracted;解析失败会话跳过不中断;去重——与库内 faq 相似度超阈值→discarded,批内互重→保留首条 discarded 后续;**policy 类不作靶子**(库内 policy 高相似,挖出 QA 仍 kept);kept 行进 knowledge_chunks 并双写;**重复重跑同 source_ref 跳过**(拍板 8 的 source_ref 粒度去重)
- [ ] **Step 3: 跑测试确认失败** → FAIL
- [ ] **Step 4: 实现 dig.py**(Prompt 从 docs/kb/dig-prompt.md 落成常量)
- [ ] **Step 5: 跑测试确认通过**;全量无回归
- [ ] **Step 6: Commit** `feat(ch03): conversation qa-mining cli with staging dedupe`

### Task 7: 评估集——检索召回(评估替代 TDD,真实链路)

**Files:**
- Create: `evals/retrieval_samples.json`(≥10 条:换说法问句→期望命中内容要点;**必含**「邮费是多少」→运费说明、若干同义改写、2 条知识库外问题→期望 found=false)
- Create: `data/knowledge/faq_商品.md`、`data/knowledge/policy_退货政策.md`(含运费说明+关键条款)、`data/knowledge/manual_售后手册.md`(含表格)
- Modify: `evals/run_eval.py`(增 `run_retrieval()`:真实链路 build→检索,断言期望要点被 Top-K 命中,统计命中率)

**Interfaces:**
- Consumes: Task 4 builder(真实建库)、Task 5 retriever(真实检索)
- Produces: `python evals/run_eval.py` 输出检索命中率;验收 1 的量化证据

- [ ] **Step 1: 编写知识文档与评估集**(邮费说明必须存在且问法多样)
- [ ] **Step 2: 实现 run_retrieval()**
- [ ] **Step 3: 真实链路跑通**(需 SiliconFlow key + Milvus + 远程 MySQL 就绪;缺任一则 BLOCKED 上报)
- [ ] **Step 4: Commit** `feat(ch03): retrieval eval set + knowledge docs`

### Task 8: 演示对话样例 + 端到端验收(评估替代 TDD)

**Files:**
- Create: `data/conversations/demo_退货.md`、`data/conversations/demo_物流.md`(3~5 轮真实感对话,含可挖的问答对)
- Modify: `evals/run_eval.py`(或独立脚本)端到端演示入口

**Interfaces:**
- Consumes: Task 6 dig(真实 LLM+嵌入)、Task 5 检索
- Produces: 验收 2 的演示证据——跑 dig→人工 kill 中断→重跑→`rebuild_pending` 补齐(pending=0)

- [ ] **Step 1: 编写演示对话文件**
- [ ] **Step 2: 端到端跑通**:建库→挖知识(中途 kill)→重跑→断言 knowledge_chunks 无 pending 残留;浏览器/HTTP 问「邮费是多少」→ 命中运费说明并答对
- [ ] **Step 3: 结果记 dev-notes**
- [ ] **Step 4: Commit** `feat(ch03): demo conversations + e2e acceptance`

### Task 9: 终审与交付

- [ ] **Step 1: 全量 pytest** → 全绿
- [ ] **Step 2: 整分支终审(Superpowers code review)**
- [ ] **Step 3: dev-notes/ch03.md 补齐各阶段;交付演示命令+测试结果+dev-notes 路径**
