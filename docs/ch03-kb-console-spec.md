# Ch03 扩展 · 知识库运维台 `/kb` 设计

> 状态：设计稿（待批准）。Ch03 完整态（main @ 540ec55）之上的扩展，不是新章节回退。
> 拍板记录见 §5；方式选型见 §4。

## 1. 意图与为什么

Ch03 的建库链目前全是离线形态（文件 + CLI）：录入要放 md 文件跑脚本、向量化补齐要写 python one-liner、检索验证只能看 eval 输出、库状态没有可视化。

目标：**把整条建库链搬进浏览器**——库状态一屏可见、具名作业一键可跑、切块/召回结果当场可见。对教学/求职演示而言，这是"知识库运维"这一完整能力的展示面：面试官能看着库从空到满、能现场贴一段文档看它切块入库、能现场比语义检索和关键词检索的差距。

## 2. 目标 / 非目标 / 反目标

**目标**
- G1 库存闸条：知识块数 / 待向量化 / Milvus 条数 / 关键条款数 / 双写是否一致
- G2 手工录入：贴 Markdown → dry-run 切块预览 → 录入入库（可勾选顺手向量化）
- G3 建库材料：`data/knowledge/*.md` 清单 + 就地切块统计（各切多少块、关键条款几块、触发哪些切块特性），逐份送预览区细看
- G4 对话挖知识：staging 三态计数（抽出/保留/丢弃）+ 批次数，可展开逐条；作业 seed-conv / kb-mine
- G5 向量化与双写：pending / done / Milvus 三个数 + 「向量化待补块」；作业 kb-vectorize / kb-reset
- G6 检索自测：输一句话、选路线、取 Top-K，当场看召回哪几块、各多少分
- G7 最近入库：按 id 倒序看最近的块与状态

**非目标**
- 不做块级编辑/删除（只读浏览 + 整库重置；CRUD 留后续章节）
- 不做挖掘人工审核流（kept 仍自动入库，维持 Ch03 现状）
- 不做鉴权/多用户（与项目现状一致）
- 不做作业持久化（进程内作业状态，服务重启即丢——作业幂等可重跑，教学项目可接受）
- 不做 Milvus 集合/索引管理（固定单集合 `knowledge`）

**反目标**
- 不把它做成通用任务调度平台（作业就是那 6 个具名作业，不开放任意命令）
- 不动 `/chat` 主链路行为（唯一例外：`_like_fallback` 的小重构，契约不变）

## 3. 约束

- 复用 builder / dig / retriever / chunking 现有函数，不复制逻辑（与 evals 同一条规则）
- DDL 不变：不新增表、不加列
- `/chat`、`/extract` 契约不变；既有测试只增不改删，全量保持绿
- 单测不触真实外部服务（conftest 三件套 + 桩注入模式）
- 页面风格沿用 `static/index.html`（星露谷风同套配色/字体/面板）
- 不新增 .env 配置项

## 4. 方式选型（approaches）

争议点在**慢作业执行模型**（kb-build / kb-mine / kb-vectorize 调嵌入/LLM，耗时 30–120s；快作业 kb-preview 纯函数 / seed-conv 灌数 / kb-reset 删除均为秒回，不受影响）：

| 方式 | 取舍 | 结论 |
|---|---|---|
| A · 同步请求 | 代码最少；但 30–120s 作业必被浏览器/代理超时掐死，页面卡死无反馈 | 否决 |
| **B · 进程内作业器 + 页面 1.5s 轮询** | 无新依赖（不起 Redis/celery）；进度可见；任意时长作业都行；服务重启丢作业状态（作业幂等可重跑，可接受） | **采纳（用户拍板 2026-10-29）** |
| C · SSE 作业进度流 | 体验最顺（复用 /chat 的 SSE 经验）；多一套 SSE 消费逻辑，对 1.5s 轮询已够平滑的场景属过度设计 | 否决 |

页面/API 结构无争议（不作为选项）：`app/api/kb.py` 新路由 + `static/kb.html` + `GET /kb`；作业调 CLI 同一套后端函数，离线入口（CLI / evals）保留原样。

## 5. 拍板（用户确认，2026-10-29）

1. **材料目录保留 `data/knowledge/`**（不改成 `data/kb/`；run_eval / AGENTS.md / 3 份文档都引用它）
2. **kb-reset = 全量重置**：清 `knowledge_chunks` + drop Milvus 集合 + 清 `qa_extraction_staging` 三处，回空库；页面二次确认
3. **⑤ 检索自测"选路线" = dense 语义（Milvus）vs 旧表 LIKE 做 A/B**：同一句查询两条路线并排看召回与分数
4. **seed-conv = `data/conversations/*.md` 四份演示对话灌 messages 表**（session_id 判重，幂等），给 kb-mine 的 DB 模式提供源
5. **执行模型 = B**（进程内作业器 + 轮询）
6. **kb-mine 验收强制演示去重**：新增第 5 份演示对话（含近似重复 QA，措辞按 cosine ≥0.92 校准），验收断言 `discarded>0`；近似靶子必须是 faq/qa 类库内块（policy/manual 永不作去重靶子）

## 6. 设计

### 6.1 API 面（`app/api/kb.py`，router 前缀 `/api/kb`）

**读（同步，秒回）**

| 端点 | 返回 | 说明 |
|---|---|---|
| `GET /inventory` | `{chunks_total, pending, done, key_clauses, milvus_count, dual_write:{ok, note}, staging:{extracted, kept, discarded, batches}}` | 库存闸条；`dual_write.ok = (milvus_count >= done)`（row_count 只滞后向下、不会向上），note 给出滞后条数 |
| `GET /materials` | `[{name, content_type, bytes, chunks, key_clause_chunks, features[]}]` | `chunk_markdown` 实时算（纯函数、毫秒级）；`features` 由 `chunk_features()` 启发式推导（见 6.7，展示用、允许偶尔不准：标题切节/表格表头复制/句界重叠/序号剥离） |
| `GET /materials/{name}/chunks` | `[{category, questions, answer, section_path, is_key_clause, source_id}]` | 送预览区细看 |
| `GET /staging` | staging 行（三态 + batch_no + source_ref + 问答） | ③ 展开逐条 |
| `GET /chunks/recent?limit=20` | 按 id 倒序最近块（id/category/摘要/content_type/vectorize_status/is_key_clause/created_at） | ⑥ |
| `POST /search` `{query, top_k=3}` | `{dense:[{question,answer,category,score}], like:[{question,answer,category}]}` | ⑤ A/B：dense=`semantic_search`（RetrievalUnavailable 时该路返回错误字段，另一路不受影响）；like=旧表 LIKE（复用见 6.7） |
| `POST /preview` `{name, content}` | 与 `/materials/{name}/chunks` 同形 | ① dry-run：`chunk_markdown` 纯计算，零写入 |

**作业·快（同步，秒回）**

| 端点 | 行为 |
|---|---|
| `POST /ops/seed-conv` | `seed_conversations()`（见 6.5） |
| `POST /ops/kb-reset` | 全量重置（见 6.4），幂等 |

**作业·慢（作业器；POST → 202 `{job_id}`）**

| 端点 | 行为 |
|---|---|
| `POST /ops/kb-build` `{vectorize: bool = true}` | `build_from_dir(data/knowledge, ...)`；`vectorize=false` = 只落 pending 不向量化（新开关，见 6.7） |
| `POST /ops/kb-mine` | `run_dig(collect_db_sessions(), ...)` |
| `POST /ops/kb-vectorize` | `rebuild_pending(...)` |

**作业查询**：`GET /jobs/{job_id}` → `{status: running|done|failed, result, error}`。
② 的「kb-preview」按钮 = 页面侧调 `GET /materials`（刷新语义），无后端作业。

### 6.2 作业器（`app/core/jobs.py`）

- 内存注册表 `{job_id: JobState}`，`threading.Lock` 保护；每作业一个 worker 线程（daemon）。
- `submit(op, fn, *args) -> job_id`；**同 op 并发拒绝**（409，防双击/重复跑）；已完成作业保留最近 50 条、FIFO 淘汰。
- 作业函数调 CLI 同一套函数，不写新逻辑。**进度展示策略：不改 dig/builder 签名加回调**——页面轮询 jobs 的同时每 1.5s 轮询 `/inventory`，staging extracted 数（kb-mine）、pending/done 数（kb-build/kb-vectorize）实时增长本身就是进度，比假进度文案更真实。
- SQLAlchemy `SessionLocal()` 逐次创建，线程安全（worker 不共享 session）；httpx/LLM 均同步调用，无事件循环问题。
- 服务重启丢状态（非目标，作业幂等可重跑）。

### 6.3 手工录入流程（①）

1. 贴 Markdown + 输文件名（页面实时提示：前缀 `faq_`/`policy_`/`manual_` 决定 content_type，其余 → other）
2. 「切块预览」→ `POST /preview` → 预览区展示（块内容 / questions 列表 / 关键条款标记）
3. 「录入」(勾选:顺手向量化，**默认开**) → 覆写写 `data/knowledge/{name}.md` → `POST /ops/kb-build {vectorize}`

- **覆盖边界（已知、记录在案）**：同名文件内容变化时，重切后旧块（内容身份不同）会作为"孤儿块"留在库中——本版不做块删除（非目标），孤儿块只能靠 kb-reset 清；页面在覆盖同名时提示"旧块可能残留"。
- 粘贴产生的文件是仓库 untracked 新文件，用户可随手 commit（特性，非泄漏）。

### 6.4 kb-reset 顺序与边界

- 顺序：**drop Milvus 集合 → 清 staging → 清 knowledge_chunks**。每步幂等，部分失败重按即可（库存闸条显示残留数）。
- **只清 KB 链自身三处**；不碰旧 faq 表 / conversations / messages / tickets。
- 页面二次确认（浏览器 `confirm()`）。

### 6.5 `seed_conversations()`（`app/db/seed.py` 新增）

- 逐行解析 `data/conversations/*.md`：`user: `/`assistant: ` 前缀 → Message(role, content)；一份文件 = 一个 Conversation（session_id=文件 stem，user="seed"，status="open"）。
- 幂等：session_id 已存在整份跳过；返回 `{seeded, skipped}`。
- 沿用 `seed()` 的 session 注入模式（sqlite 可测）。
- **第 5 份演示对话**（新增 `data/conversations/demo_重复咨询.md`，拍板 6）：含与库内 faq 类块近似重复的 QA；具体措辞由实现者在真实链路上校准（对目标块 cosine ≥0.92 必须成立；去重靶子只认 faq/qa 类）

### 6.6 页面（`static/kb.html`）

- 沿用 `index.html` 星露谷风（同字体/木纹面板/配色）；`index.html` 顶部导航加「知识库」入口指向 `/kb`。
- 布局（用户指定）：库存闸条（顶部，5 数 + 双写状态）→ ① 手工录入（粘贴+文件名+预览+录入）→ ② 建库材料（清单+就地统计+「送预览」+ kb-build 按钮）→ ③ 对话挖知识（三态计数+批次+可展开表 + seed-conv/kb-mine 按钮）→ ④ 向量化与双写（三数 + kb-vectorize/kb-reset 按钮）→ ⑤ 检索自测（输入 + top_k + dense/LIKE A/B 结果面板）→ ⑥ 最近入库（表）。
- 交互：慢作业按钮 → 置灰 → 202 job_id → 1.5s 轮询 `GET /jobs/{id}` + `GET /inventory` → done/failed 提示 → 自动刷新相关区块。
- 错误展示：failed 作业显示 error 文本（截 200 字）+「查看服务日志」提示。

### 6.7 现有代码改动面（最小 diff）

| 文件 | 改动 |
|---|---|
| `app/knowledge/builder.py` | `build_from_dir(..., vectorize: bool = True)`——False 时跳过 `ensure_collection`/`_vectorize_pending`（pending 留 MySQL）；默认 True，**CLI/evals 行为不变**；另 `MilvusKB` + `row_count()`（集合不存在→0，容忍 stats 滞后）/ `drop_collection()`（幂等）两个方法（builder check 确认：inventory 双写数与 kb-reset 都依赖它们，且必须走 MilvusKB 注入缝才可测；fakes 只在新测试文件定义，既有测试只增不改） |
| `app/knowledge/chunking.py` | + `chunk_features()` 纯新增：从 ChunkSpec 输出启发式推导命中了哪些切块特性（供 ② features 展示；`chunk_markdown` 签名/返回不动，既有测试不受影响） |
| `app/tools/faq.py` | 抽出 `like_faq_rows(keyword, limit) -> list[dict]`，`_like_fallback` 改调它（契约/测试不变） |
| `app/db/seed.py` | + `seed_conversations()` |
| `app/main.py` | + `include_router(kb.router)`、+ `GET /kb` → `static/kb.html` |
| 新增 | `app/api/kb.py`、`app/core/jobs.py`、`static/kb.html`、`data/conversations/demo_重复咨询.md`（去重演示对话，见 6.5） |
| 测试（新增，全 sqlite+桩） | `tests/test_kb_console.py`（API 层：inventory/materials/preview/search A/B/reset/seed-conv，TestClient + FakeMilvus + _fake_embed 注入）；`tests/test_jobs.py`（作业器：submit/poll/并发 409/淘汰）；`tests/test_kb_builder.py` 补 `vectorize=False` 用例 |

## 7. 验收（e2e，真实链路，本机跑）

1. 贴一份新文档（如 `faq_配送.md`，含库外新事实）→ 预览切块正确 → 录入+向量化 → 库存闸条 +N、⑥ 见新块、⑤ 自测可召回
2. seed-conv（5 份对话，含去重演示专供的第 5 份）→ kb-mine：staging extracted>0、kept>0、**discarded>0**（近似重复 QA 被去重丢弃），新块入库
3. `vectorize=false` 录入 → pending>0 → kb-vectorize 补齐 → pending=0（呼应 Ch03 验收 2 机制）
4. kb-reset → 三处清零、Milvus 集合消失 → kb-build 重建恢复
5. 检索自测 A/B：「邮费是多少」→ dense 命中 KB（score ≥0.55）；LIKE **无命中**（旧表故意无邮费条目——直接演示 Ch03 的价值）
6. 全量 pytest 绿；`/chat` `/extract` 行为不变（既有测试全绿）；`python evals/run_eval.py` 检索段结果不变

## 8. 留给实现者

- 页面视觉细节（区块内网格、间距、截断样式）沿用 `index.html` 现有变量
- 错误/空态文案措辞（与聊天页风格一致）
- top_k 校验范围（1–10）
- 作业注册表细节（锁粒度、50 条淘汰边界）
- ⑤ A/B 面板的加载态（1–3s 等待要不要转圈）
- Milvus 不可用 / 集合未创建时的降级：`milvus_count=null`、`dual_write.note` 说明原因（不 500，呼应 kb-reset 后的"集合消失"态）
- 手工录入文件名服务端校验（禁路径分隔符 / `..`，强制 `.md` 后缀）
- `POST /search` 两条路线独立失败（一路错误不影响另一路返回）
- `app/api/kb.py` 暴露模块级工厂函数（MilvusKB / embed / llm），测试 monkeypatch 用
