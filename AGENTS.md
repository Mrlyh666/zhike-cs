# AGENTS.md · zhike-cs 项目指令

## 项目是什么
"知客"电商智能客服的求职项目。FastAPI + LangChain + LangGraph，四个端点：`GET /`（星露谷风聊天页）、`POST /chat`（SSE 逐 token 流式多轮对话 + 工具调用 + 图管线分流，含 resume 入参）、`POST /tickets`（建工单，C9 后端唯一建单入口）、`POST /extract`（售后结构化提取）。Ch01–Ch03：纯对话 → 五工具 Agent（query_order / query_product / query_logistics / query_faq / create_ticket，会话/工单落 MySQL）→ 向量检索（BGE-M3 + Milvus，MySQL 权威源 + Milvus 双写，另有对话挖知识 CLI）。Ch05：LangGraph 七节点 Workflow（coref→intent→route→retrieval/gate/agent→logging，checkpointer 跨轮持久化，trace 统一落库）。Ch06：分流器正式版（LLM 指代消解+改写合一、八类意图含「其他」+ 双层模型、退款退货/售后走确定性子流程 order_inject→policy_search→agent_refund、Query 扩写检索、槽位暂停-恢复、前端订单卡片+退款表单）。Ch07：会话上下文管理（三层结构：层1原文/层2截短/层3异步梗概摘要，锚点 summary_upto/layer1_from 只挪 id 不搬数据，预算从模型窗口倒推 app/core/budget.py，摘要 asyncio 后台任务 uk_conv_seq 幂等，拼装顺序 system打头→层2→层1→用户句→梗概+证据，model_ctx/history_ctx 可观测日志，前端会话侧栏+两个只读接口）。Ch08：即插即用工具系统（ToolRegistry 注册中心内置+MCP 动态发现、jsonschema 参数校验拦截回灌、写权限把门仅 create_ticket 经 LangGraph interrupt 前端确认、统一执行引擎 execute_tool 六段管线超时/分诊重试/净化/审计 fail-open、两个自建 MCP Server 物流/售后 FastMCP Streamable HTTP、query_logistics 下线由 MCP 接管、tool_audit_logs 审计表）。Ch09：Langfuse 可观测性与数据飞轮（langfuse:2+Postgres 本地 Docker 自部署 make langfuse-up，SDK 锁 v2 系 fail-open 挂接 per-request callbacks 不可达对话照常、intent 写进 RunnableConfig.metadata 按意图聚合 token 花销 /api/observability/cost-by-intent、置信度闸升级 evidence_confidence 三信号合成阈值 0.40 拿 ch04 评估集校准、三入口落池统一走 pool.py 带 source 与召回快照 Top5×200 截断、飞轮流水线标准化/LLM 查重→review_queue 待审→人工通过走 add_single_knowledge 单条双写写回知识库、eval_runs 评估趋势 make eval + /api/eval/trend、/review 与 /observability 两个后台页）。Ch09a：CSAT 满意度调查（姊妹功能，👍/👎 接后端状态机，👎 置 tickets.status=csat_pending 临时态并弹追询问卷，评价落独立 csat_surveys 表与工单生命周期解耦，csat_pending 提交评价后回 processing，低分问卷同时落池 source=user_feedback）。无鉴权。规格见 `docs/ch0X-spec.md`（X=01–09，ch09a 姊妹功能见 docs/ch09a-csat-spec.md）。

## 常用命令
```bash
# 运行(开发模式)
uvicorn app.main:app --port 8000 --reload

# 全量测试(不需要真实模型端点,435 个用例全用桩,不触真实外部服务)
pytest

# 评估集验证(需要 .env 配好真实可用端点;检索段另需 SILICONFLOW_API_KEY + Milvus 在跑,缺则优雅 SKIP)
python evals/run_eval.py

# 挖知识:历史对话 → LLM 抽 QA → 去重入库(可重跑;--dir 缺省读 messages 表)
python -m app.knowledge.dig [--dir data/conversations]

# 建知识库(data/knowledge/*.md → 双写)幂等可重跑,走 run_eval 的检索段真实链路,
# 或脚本内 from app.knowledge.builder import build_from_dir, MilvusKB
```
Milvus 部署：仓库根 `docker-compose.milvus.yml`（standalone + embedded etcd + GHCR minio，面向 ARM64 板；可复现步骤与踩坑见 `dev-notes/ch03.md` 阶段 2）。`.env` 的 `MILVUS_URI` 指向服务主机（本项目实机 192.168.1.101:19530）。

## 模型接入约定（关键）
- 后端无关：统一 OpenAI 协议，`base_url` / `model_name` / `api_key` / `max_context_tokens` 全在 `.env`（模板见 `.env.example`），换模型只改 `.env`，**代码不动**。`.env` 不入库，不要把密钥写进任何提交。
- `get_llm()` 每次调用都现读 `Settings()`，不做模块级缓存——这是评审定下的，避免测试拿到过期配置；改配置相关代码时勿退回缓存写法。嵌入入口 `app/knowledge/embedding.py` 同约定。
- 端点可能是阿里云 MaaS 等兼容模式，`MODEL_NAME` 必须与部署上实际存在的模型名一致，否则上游报 `Model not exist`（不是密钥问题）。
- 流式 chunk：思考模型的推理 chunk `content` 为空，`/chat` 里必须跳过空 chunk 再推送。
- **事件循环阻塞禁令**（2026-12-28 排障）：async 端点/图节点内的同步 I/O——远程 MySQL、Langfuse flush、`get_llm()` 首构（ChatOpenAI 类级缓存，首构 ~29s）——直接跑在事件循环上会把并发请求整体冻结 30s+。一律 `asyncio.to_thread` 挪走（logging 节点 = `_persist_logging` 同步体 + async 壳）；ChatOpenAI 与 DB 连接在 lifespan 预热（只热身不缓存实例，`get_llm()` 仍每次现读 Settings）；非 sqlite 的 engine 加 `pool_pre_ping`。心跳回归测试 `tests/test_loop_blocking.py`。
- 嵌入走 SiliconFlow 的 BGE-M3：`SILICONFLOW_API_KEY` / `EMBED_MODEL`(BAAI/bge-m3) / `EMBED_DIM`(1024) 在 `.env`；不可用时抛 `EmbeddingUnavailable`，由调用方降级（见下）。

## 知识库双写与幂等（易忽略）
- MySQL `knowledge_chunks` 是权威源，Milvus 是向量索引（主键 = MySQL id）。双写顺序固定：MySQL pending 先 commit → embed → Milvus upsert → 回填 done；中断留 pending，`rebuild_pending()` 按 pending 补齐（验收 2 机制，勿改顺序）。
- 幂等身份是**应用层内容判重** `(content_type, section_path, answer)`——DDL 无唯一键/source_id 列且 DDL 是权威源，勿加列改表（需远程迁移，越界）。
- 挖掘链 dig：对话 → LLM 抽 QA → `qa_extraction_staging`(extracted) → 向量去重（靶子仅 faq/qa 类，cosine ≥ `kb_dedupe_threshold`）→ kept 入 `knowledge_chunks`(content_type=qa)。`source_ref` 已有 staging 行 = 该会话已处理（重跑只补中断批，不重抽）。
- 旧 faq 表 / Faq 模型 / seed / 相关测试**全部保留**：检索不可用时 query_faq 降级 LIKE 查旧表，Ch02 契约不变。
- 三种"查不到"语义不可混：`RetrievalUnavailable`（服务不可用）→ LIKE 降级；真无命中/全低分 → `{"found":false}`；DB 故障 → `{"found":false,"error":...}`。混了会让模型把宕机当成"没有相关 FAQ"。

## 提取链的防编造边界（易忽略）
`extract_after_sales()` 有两层护栏：提取前注入引导 SystemMessage 禁止占位值；之后校验 `order_id` 必须是用户原文子串，否则归 `null`。改动 `/extract` 或评估集时保持这两层语义——历史教训：模型曾编造 UUID 或填 `'1'`/`'unknown'` 占位。

## 架构边界
- `app/core/llm.py` 是唯一对话模型入口；`app/api/chat.py` 的 `extract_after_sales()` 同时服务 `/extract` 和 `evals/run_eval.py`（评估必须与线上同路径，勿复制逻辑）。
- `app/knowledge/` 六件套：`chunking`（结构感知切分）/ `builder`（双写 MilvusKB，可注入桩）/ `retriever`（semantic_search）/ `dig`（挖掘 CLI）/ `embedding`（嵌入）/ `models`；`app/tools/faq.py` 的 query_faq 语义优先、LIKE 保底。
- Ch08 工具系统三件套：`app/tools/registry.py`（ToolRegistry 注册中心，重名拒绝/factory 形态）/ `app/tools/executor.py`（execute_tool 六段管线，唯一执行入口）/ `app/api/mcp_client.py`（McpManager，MCP 动态发现+refresh）；`mcp_servers/` 两个自建业务 Server（logistics/aftersales，FastMCP Streamable HTTP，mock 数据独立进程）；`app/tools/validate.py`（jsonschema 参数校验）。
- Ch09 数据飞轮：`app/db/pool.py`（落池统一出口，source+召回快照参数）/ `app/flywheel/pipeline.py`（标准化→LLM 查重→归并；process_pending 由 /review 列表接口触发，不在对话链路同步跑）/ `app/knowledge/builder.py add_single_knowledge`（审核通过单条双写，section_path=manual_review）/ `app/api/flywheel_api.py`（/review 后台 API）/ `evals/calibrate_gate.py`（阈值校准，跑评估集定 evidence_confidence_threshold）/ `evals/run_ch09_eval.py`（评估流水线落 eval_runs）/ `app/api/observability_api.py`（Langfuse handler fail-open 工厂 + cost-by-intent + /api/eval/trend）。
- Ch09a 满意度闭环：`app/api/csat.py`（feedback 状态机 + survey 提交，校验走 pydantic/FastAPI 标准 422）；`csat_surveys` 独立表与 tickets 解耦（ticket_id 可空 FK ON DELETE SET NULL），评分 1-5 只在 API 层校验、模型层不设约束（方便脏数据排查）。
- Milvus 侧用 **pymilvus ≥2.6 API**：`add_field` 的 datatype 是必传位置参数（`DataType` 枚举，旧 `dtype=` 关键字已失效）；索引显式 **HNSW+COSINE**（pymilvus 自动索引默认 IP，勿退回——`kb_min_score=0.55` 是余弦值）。
- MilvusClient.search 在 Ch04 起的**双向量字段集合**（vector+sparse）上必须显式 `anns_field="vector"`，否则报 `multiple anns_fields exist`（2026-12-24 排障发现：kb 控制台 A 路与 hybrid 的 dense 兜底曾静默降级）。
- Milvus `get_collection_stats` 的 row_count 有 growing segment 统计滞后，核对数据量以检索实测为准。
- System Prompt 用 `PromptTemplate` 管理（`app/prompts/system.py`），评估集 `system_prompt_samples.json` 依赖其行为关键词。
- 测试约定：`pytest.ini` 已设 `asyncio_mode=auto`、`pythonpath=.`；异步桩要用 async 生成器（曾因同步生成器桩返工）。`tests/conftest.py` 在导入期覆盖 `DB_URL=sqlite://` 与 Ch03 外部服务（`SILICONFLOW_API_KEY=""`、`MILVUS_URI=http://127.0.0.1:1`）——**单测永不触真实外部服务**（.env 有真实 key 时会泄漏，2026-10-28 踩坑）；需要"已配置"场景的用例在各自 fixture 里显式覆盖。Ch05 起图级用例需 autouse 建表 fixture（conftest 只设 DB_URL 不建表，logging 落库前先建表）。
- 涉及 FastAPI / LangChain / pymilvus / LangGraph API 写法，实现前先用 Context7 查最新文档（项目需求明确要求）。LangGraph 条件边 mapping 以本地已装版本为准（当前 langgraph 1.2.0）。

## 文档分工
- `dev-notes/ch0X.md`：随阶段滚动追记的开发日志（用户原话/产出/纠偏/翻车），不做收尾补记。
- `.superpowers/sdd/ch0X-plan/progress.md`：逐任务实现台账（本地文件，不入库）。
- `docs/ch0X-{requirements,spec,plan}.md`：各章需求/规格/计划（X=01–06）。
- `README.md`：项目总览（章节结构/快速开始/CLI 演示/测试/架构边界/文档索引），面向人读。

## Git 约定
每章开工先建独立分支（如 `feat/ch03-knowledge-rag`），任务粒度提交（Conventional Commits），收尾终审通过后 FF 合回 main；**分支保留作章节标记**（`ch01-pure-dialogue` / `ch02-tool-calling` / `feat/ch03-knowledge-rag` / `feat/ch03-kb-console` / `feat/ch04-rag-advanced` / `feat/ch05-workflow-agent` / `feat/ch06-router-refinement` / `feat/ch07-context-layers` / `feat/ch08-plugin-tools` / `feat/ch08-collab-guardrails` / `feat/ch09-csat` / `feat/ch09-langfuse` / `feat/ch10-topic-classifier`）。远端 AtomGit：`https://atomgit.com/2601_95863559/zhike-cs`（git 认证用 PAT，已存 Windows 凭据管理器，直接 push 即可）；GitHub 镜像：`https://github.com/Mrlyh666/zhike-cs`（私有，2026-12-29 自 AtomGit 全量迁移，14 分支 + tag；直连 github.com 不通，`remote.github.proxy` 已配本地代理 127.0.0.1:7890，直接 `git push github` 即可，两个远端都要推）。

## 维护规则
项目结构、构建/测试命令、架构边界、开发约定或本文件记录的其他事实发生变化时，必须在同一次改动中同步更新本文件：用当前事实替换过期表述，不逐次追加变更历史。本文件保留当前规则、命令、架构边界和非显然注意事项；详细事故复盘、性能对比、实验过程和已完成迁移记录放入 `docs/` 等有链接的文档，仅在任务相关时读取。不得为控制篇幅而丢弃用户已有规则或静默截断已有指令；如需迁移或删除已有长文件内容，先提出方案并取得用户明确同意。
