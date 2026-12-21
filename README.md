# 喵帮忙 · 电商智能客服

>求职项目 · FastAPI + LangChain + LangGraph + Milvus · 无鉴权

---

## 项目结构

| 章节 | 核心能力 | 文档 |
|---|---|---|
| Ch01 | 星露谷风聊天前端 + SSE 流式多轮对话 | `docs/ch01-spec.md` |
| Ch02 | 五工具调用 Agent（query_order / query_product / query_logistics / query_faq / create_ticket）+ 会话/工单落 MySQL | `docs/ch02-spec.md` |
| Ch03 | 向量语义检索（BGE-M3 + Milvus）+ MySQL 权威源双写 + 对话挖知识 CLI | `docs/ch03-spec.md` |
| Ch04 | 混合检索（dense + BM25 + RRF + 精排）+ query_faq 升级语义优先 | `docs/ch04-spec.md` |
| Ch05 | LangGraph 七节点 Workflow（coref → intent → route → retrieval/gate/agent → logging）+ checkpointer 跨轮持久化 + trace 落库 | `docs/ch05-spec.md` |
| Ch06 | 分流器正式版：指代消解+改写合一、八类意图+其他+双层模型、退款退货/售后确定性子流程（order_inject → policy_search → agent_refund）、槽位暂停-恢复（订单选择器）、Query 扩写检索 | `docs/ch06-spec.md` |
| Ch07 | 会话上下文管理：三层结构（层1原文/层2截短/层3异步梗概摘要）+ 锚点只挪 id 不搬数据 + 预算从窗口倒推 + model_ctx/history_ctx 可观测 + 前端会话侧栏 | `docs/ch07-spec.md` |
| Ch08 | 即插即用工具系统：统一注册中心（内置+MCP 动态发现）+ JSON Schema 校验拦截回灌 + 写权限把门（interrupt 确认流）+ 统一执行引擎（超时/分诊重试/净化/审计 fail-open）+ 两个自建 MCP Server（物流/售后, Streamable HTTP）+ LangGraph interrupt 建单确认 | `docs/ch08-spec.md` |
| Ch09 | Langfuse 可观测性与数据飞轮：全链路 trace（fail-open）+ 按意图 token 花销 + 置信度闸升级（evidence_confidence 三信号、评估集校准）+ 三入口落池（召回快照 Top5×200）+ 标准化/LLM 查重 → review_queue 待审 → 人工审核写回知识库 + eval_runs 评估趋势 + /review 与 /observability 后台页 | `docs/ch09-spec.md` |
| Ch09a | CSAT 满意度调查（姊妹功能）：👍/👎 接后端状态机 + csat_pending 临时态 + 独立调查表 + 追询问卷 | `docs/ch09a-csat-spec.md` |
| Ch10 | 主题分类器：RoBERTa-wwm-ext 全参微调 17 类多标签（确定性 seed 数据 17 类×10 条 + 样本级迭代分层 80/10/10）+ 阈值校准（sigmoid 0.2 扫描定优）+ 旁路批量归类落 topic_classifications（fail-open）+ `/topics` 分布页 + `/acceptance` 验收三页（评测详情/数据产物/错例复核） | `docs/ch10-spec.md` |

## 框架结构图

```text
┌─────────────────────────── 用户层 ────────────────────────────┐
│  聊天页 /(星露谷风,SSE 流式+引用角标+会话侧栏+订单卡片+CSAT)     │
│  后台: /admin 总览 · /kb 知识库 · /review 飞轮 · /observability │
│        · /rag-eval 评估 · /topics 分布 · /acceptance 三页(吸顶导航) │
└──────────────┬───────────────────────────────┬───────────────┘
               │ POST /chat (SSE)              │ 旁路批跑
┌──────────────▼───────────────┐  ┌────────────▼───────────────┐
│  LangGraph Workflow (Ch05-08)│  │  主题分类器 (Ch10)          │
│  coref → intent → route      │  │  RoBERTa-wwm-ext 17类多标签 │
│   ├─ retrieval ─┐            │  │  CPU 全参微调(sigmoid 0.2)  │
│   ├─ gate ──────┼─ 置信度闸  │  │  问题池 → topic_classif.    │
│   ├─ agent ─────┘            │  │  (fail-open,不进对话主链路)  │
│   ├─ 退款子流程 order_inject  │  └────────────┬───────────────┘
│   │   → policy_search →      │               │
│   │     agent_refund         │               ▼
│   ├─ 建单确认 ticket_check → │        topic_classifications
│   │   interrupt → ticket_...  │        /topics /acceptance 展示
│   └─ logging (trace 落库)    │
└──────┬──────────────┬────────┘
       │ 工具调用      │ 置信度<0.40 拦截落池
┌──────▼──────────────▼─────────────────────────────────────────┐
│  工具系统 (Ch08): registry 注册中心                             │
│   ├─ 内置: query_order / query_product / query_faq            │
│   ├─ MCP 动态发现: logistics:8901 / aftersales:8902           │
│   └─ executor 执行引擎(JSON Schema 校验/超时/重试/审计)          │
└──────────────┬────────────────────────────────────────────────┘
               │ 检索请求
┌──────────────▼────────────────────────────────────────────────┐
│  知识检索 (Ch03-04): hybrid_search                              │
│   dense(BGE-M3 嵌入) + BM25 → RRF 融合 → 精排 rerank           │
│   kb_min_score=0.55 门槛;低分无命中 → query_faq 降级 LIKE        │
└──────┬───────────────────────────┬────────────────────────────┘
       │ 向量                       │ 权威源
┌──────▼───────────┐   ┌───────────▼────────────────────────────┐
│  Milvus (HNSW    │   │  MySQL (SQLAlchemy)                     │
│  cosine 1024维)  │◄──┤  conversations / tickets / review_queue │
└──────────────────┘双写│  knowledge_chunks / csat_surveys /      │
  双写: pending→embed   │  topic_classifications / eval_runs      │
  →upsert→done         └─────────────────────────────────────────┘

┌─────────────────────────── 数据飞轮 (Ch09) ───────────────────┐
│  三来源落池: 检索低置信度(<0.40) / 用户点踩 / 自检              │
│   ↓ 标准化 + AI 建议答案 → LLM 查重 → 归并(review_queue)       │
│  人工核准(/review) → 单条双写回知识库 ──► 知识检索层            │
└───────────────────────────────────────────────────────────────┘

┌─────────────────────────── 可观测 (Ch09) ─────────────────────┐
│  Langfuse trace 树(per-request callbacks,fail-open)           │
│   → 按意图 token 花销 / 成本按天 / 最近对话                    │
│  eval_runs 评估趋势(make eval 定时) → /observability 展示      │
└───────────────────────────────────────────────────────────────┘
```

## 目录结构

```text
mewhelp/
├── app/
│   ├── main.py                 # FastAPI 入口(路由挂载 + 静态后台页)
│   ├── core/                   # 配置 Settings / get_llm 模型入口 / token 预算倒推
│   ├── agent/                  # LangGraph: workflow 拓扑 + nodes 节点 + naive_loop(Ch02)
│   ├── context/                # 三层会话上下文(Ch07): 组装/截短/异步梗概摘要
│   ├── knowledge/              # 检索(Ch03-04): hybrid_search/嵌入/重排/改写/切块/双写/挖知识/faith 台账
│   ├── tools/                  # 工具系统(Ch08): registry/executor/validate + 内置工具
│   ├── flywheel/               # 数据飞轮流水线(Ch09): 标准化→LLM 查重→归并
│   ├── observability/          # Langfuse 自定义回调(fail-open)
│   ├── topics/                 # 主题分类器(Ch10): 类目表/seed 数据/预标/训练/评测/推理
│   ├── prompts/                # 各节点 PromptTemplate(system/intent/coref/扩写/飞轮)
│   ├── api/                    # chat/kb/context/csat/flywheel/mcp_client/observability/rag_eval/tools/topics
│   ├── db/                     # SQLAlchemy 模型 / 会话 / 落池 / seed
│   └── schemas/                # pydantic 请求模型
├── static/                     # 聊天页 + 后台页(纯静态单文件,统一吸顶导航)
├── docs/                       # ch01–ch10 需求/规格/计划
├── dev-notes/                  # 逐章开发日志(含翻车复盘)
├── evals/                      # 评估脚本 + 金标样例 + 验收报告
├── tests/                      # pytest 全桩(不触真实外部服务)
├── mcp_servers/                # 自建 MCP Server(logistics:8901 / aftersales:8902)
├── migrations/                 # 增量 DDL(ch07 层表 / ch08 审计 / ch09 CSAT+观测 / ch10 主题表)
├── data/                       # 知识库源 md / 评估集 / ch10 模型产物(不入库)
├── docker-compose.yml          # 应用编排
├── docker-compose.langfuse.yml # Langfuse:2 + Postgres
├── docker-compose.milvus.yml   # Milvus standalone(ARM64 板)
└── Makefile · requirements*.txt · AGENTS.md
```

## 快速开始

> 按 4 步走，5 分钟内跑起来。只有第 2 步需要你动脑子（填模型配置），其余都是复制粘贴。

### 第 0 步 · 前置条件

- **Python 3.12+**（`python --version` 确认）
- **一个 OpenAI 协议的模型端点**：阿里云 MaaS / vLLM 自部署均可，只要 `base_url + api_key + 模型名`
- **MySQL 8.x 一个空库**（本地 Docker 或局域网机器均可，库名如 `mewhelp`；首次启动自动建表）
- 可选：Milvus（语义检索要用）、Langfuse（观测要用）——没有也能启动，对应功能自动降级

### 第 1 步 · 安装依赖

```bash
git clone https://atomgit.com/2601_95863559/mewhelp.git
cd mewhelp
pip install -r requirements.txt
# 可选:要训练/评测主题分类器(Ch10)再装训练依赖
pip install -r requirements-ch10.txt
```

### 第 2 步 · 配置 `.env`（唯一需要动脑的一步）

```bash
cp .env.example .env
```

打开 `.env`，**必填**这三项（模型端点换一家只改这里，代码不动）：

```ini
BASE_URL=https://xxx/v1        # 模型端点地址
MODEL_NAME=你部署里实际存在的模型名   # 名字不对会报 Model not exist(不是密钥问题)
API_KEY=sk-xxx                 # 对应密钥
```

**数据库**（默认本地，改成你的）：

```ini
DB_URL=mysql+pymysql://root:密码@localhost:3306/mewhelp?charset=utf8mb4
```

**可选功能**（不填则自动降级，不影响启动）：

| 配置项 | 用途 | 不配会怎样 |
|---|---|---|
| `MILVUS_URI` | 向量语义检索 | FAQ 退化为数据库 LIKE 查询 |
| `SILICONFLOW_API_KEY` | BGE-M3 嵌入 | 同上 |
| `LANGFUSE_PUBLIC_KEY` 等 | 观测 trace | 观测静默关闭,对话照常 |
| `MCP_LOGISTICS_URL` 等 | MCP 工具 | 只用内置工具 |

### 第 3 步 · 启动

```bash
uvicorn app.main:app --port 8000 --reload
```

首次启动会**自动建全部表**（create_all），无需手动执行 SQL。

### 第 4 步 · 验证

浏览器逐个打开：

| 地址 | 应该看到 |
|---|---|
| `http://localhost:8000` | 星露谷风聊天页——发一句"你好"，流式回复带引用角标 |
| `http://localhost:8000/admin` | 后台总览——五模块卡片(不可达的模块显示 —,属正常降级) |
| `http://localhost:8000/kb` | 知识库运维台——录入一段 md 建库后再聊天,回复会带引用 |

聊天页试一句业务问题（如"冻干鸡肉粒 1001 能退吗"）触发工具调用；更多命令行验证见下面的 CLI 快速验证。

### 进阶 · 可选组件

#### MCP Server（Ch08，验收 2/3 需要）

```bash
# 物流 Server（端口 8901）
python -m mcp_servers.logistics_server &
# 售后 Server（端口 8902）
python -m mcp_servers.aftersales_server &
```

`.env` 里 `MCP_LOGISTICS_URL` / `MCP_AFTERSALES_URL` 指向这两个端口；留空则客服系统自动跳过 MCP，只用内置工具。

#### 常见问题

| 现象 | 原因与解法 |
|---|---|
| 报 `Model not exist` | `MODEL_NAME` 与部署里实际模型名不一致——不是密钥问题，改名字 |
| 聊天无回复且无报错 | 模型端点不通，`curl $BASE_URL/models` 先验证连通 |
| FAQ 检索不到 | Milvus/嵌入未配置（降级 LIKE），或知识库还没建——去 `/kb` 录入材料建库 |
| 测试报连接数据库失败 | 测试走内存 sqlite 不碰真实库；确认用的是 `pytest` 而非手动跑脚本 |
| Windows 下 curl 发中文报 body parse 错 | Git Bash 的 argv 编码问题——把中文写成文件用 `curl -d @file` |

### 前端功能亮点

- **Ch01**：天露谷风聊天页（流式 token + 引用角标可点）
- **Ch02**：五工具 Agent 流式输出（订单 / 商品 / 物流 / FAQ / 建单），工具轨迹小徽章
- **Ch03**：知识库运维台（抽屉式六区块）
- **Ch04**：混合检索评测台 + 调试台引用
- **Ch05**：转人工 / 建工单双按钮（聊天流内）
- **Ch06**：缺订单号退款 → 聊天流弹出订单卡片（点选自动回填）→ Agent 输出后挂「申请退款」按钮 → 弹表单（原因固定类目下拉自选）→ 提交后回工单号
- **Ch07**：聊天页左侧多会话侧栏（点切换 / 新建 / 历史回载）
- **Ch08**：建单预览卡片（工单类型 + 问题描述 + 确认提交 / 取消按钮）；MCP 工具挂载后工具徽章可见
- **Ch10**：`/topics` 主题分布页（17 类条形 + 归类触发 + 点击下钻类目问题）；`/acceptance` 验收三页（评测详情含 F1 表与训练曲线 / 数据产物含 split 概览与样例 / 错例复核含逐样本判定）

### CLI 快速验证

> 前提：服务已启动（第 3 步）。每条命令都标了成功标志，对不上就查上面的常见问题表。
> 带 `-N` 的 SSE 命令会持续输出，看完按 `Ctrl+C` 断开即可。

#### 1. 流式对话（先验证模型连通，Ch05 图管线）

```bash
curl -N -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id":"demo1","message":"你好"}'
```

✓ 成功标志：持续输出 `data: {...}` 帧，每帧是一个 JSON（`type` 为 `token` 的是流式文字），最后一条是 `data: [DONE]`。
✗ 卡住无输出 → 模型端点不通，见常见问题表。

#### 2. 工具调用与退款全链路（Ch06 验收 3）

```bash
curl -N -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id":"demo1","message":"冻干鸡肉粒 1001 能退吗"}'
```

✓ 成功标志：输出里先出现工具轨迹帧（query_order / query_product），最终回复包含商品名与退款政策依据（引用角标）。

#### 3. 订单选择器（Ch06 验收 4，槽位暂停-恢复）

```bash
curl -N -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id":"demo2","message":"我要退款"}'
```

✓ 成功标志：SSE 返回订单列表数据帧（前端渲染成可点选卡片；CLI 只能看到 JSON）。

#### 4. 建工单（直接建，不走确认流）

```bash
curl -X POST http://localhost:8000/tickets \
  -H "Content-Type: application/json" \
  -d '{"session_id":"demo1","description":"测试","ticket_type":"after_sales"}'
```

✓ 成功标志：JSON 返回带 `"id": 数字` 的工单对象。

#### 5. 建单确认流（Ch08 验收 4/5，interrupt 两步走，同一 session_id）

```bash
# 第一步：触发建单 → SSE 返回 ticket_preview 帧（chat 页渲染预览卡片）
curl -N -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id":"demo8","message":"帮我建个工单,商品买的冻干鸡肉粒有质量问题"}'
# 第二步：chat 页点「确认提交」(或下面这条手动模拟) → 恢复 interrupt,执行建单,回复带工单号
#         cancel 同理——工单不建,审计记 permission 拒绝
curl -N -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id":"demo8","message":"","resume_ticket":"confirm"}'
```

✓ 第一步成功标志：SSE 出现 `ticket_preview` 帧（含工单类型与描述预览）。
✓ 第二步成功标志：回复带新工单号；改 `resume_ticket:"cancel"` 则工单不建。

#### 6. 工具清单（Ch08 验收 3）

```bash
curl http://localhost:8000/api/tools
```

✓ 成功标志：JSON 列出内置工具；启动两个 MCP Server 后 `POST /api/tools/refresh` 再看，会多出物流/售后工具。

#### 7. 满意度反馈（Ch09a，工单状态机）

```bash
# 👎 置工单待评价
curl -X POST http://localhost:8000/api/tickets/1/feedback \
  -H "Content-Type: application/json" \
  -d '{"action":"unresolved"}'
# 提交 3 星问卷 → 工单回处理中
curl -X POST http://localhost:8000/api/csat/survey \
  -H "Content-Type: application/json" \
  -d '{"ticket_id":1,"score":3,"comment":"回复不够详细"}'
```

✓ 成功标志：第一条调用后工单状态变 `csat_pending`；第二条提交后回到 `processing`。

#### 8. 观测栈与数据飞轮（Ch09，可选组件）

```bash
make langfuse-up        # 启动 Langfuse:2 + Postgres，浏览器开 http://localhost:3000(首次注册账号,.env 填公钥/私钥)
make dev                # 应用 :8000
make eval               # 手动跑一轮评估落 eval_runs(需 Milvus+嵌入可用;不可达则 SKIP)
# Windows 计划任务每日定时跑: schtasks /create /tn "mewhelp-eval" /tr "make eval" /sc daily
```

✓ 成功标志：浏览器 `/review` 出现待审队列（详情含用户原话 + 召回快照分数分档）；`/observability` 出现汇总卡 + 按意图 token 花销 + 评估趋势。
💡 想让问题进入飞轮：聊天里问一个知识库没有的问题（回答会被置信度闸拦截），或对回答点 👎 提交低分问卷。

#### 9. 主题分类器（Ch10，可选训练链路）

```bash
python -m app.topics.seed_demo_data        # 确定性数据集 170 条(17 类×10,可复现)
python -m app.topics.train                 # CPU 全参微调(需 requirements-ch10.txt 的训练依赖)
python -m app.topics.evaluate --threshold 0.2   # 测试集 F1 报告(阈值扫描定优)
```

✓ seed 成功标志：输出 `[seed] 共 170 条 ... train=140 val=16 test=14` 与各类条数表。
✓ train 成功标志：输出 `[train] 完成,总耗时 ...s` 与 `[save] 模型落盘 data/ch10/model`（CPU 约 5-15 分钟）。
✓ evaluate 成功标志：输出 17 类 P/R/F1 表与 `micro`/`macro` F1 汇总（演示级 170 条数据 micro-F1 约 0.22 属正常）。
💡 训练完成后：浏览器 `/topics` 点「归类一批」把问题池归类落表；`/acceptance` 三页看验收详情。

## 测试

```bash
# 全量测试（432 passed + 1 skipped，不需要真实模型端点，全用桩，约 17 分钟）
pytest

# 意图/指代消解评估（需要 .env 配好真实可用端点）
python evals/run_ch06_eval.py
```

> Ch10 训练依赖单独装：`pip install -r requirements-ch10.txt`（transformers/accelerate/torch CPU 等，不进主 requirements）。

## 架构边界

- `app/core/llm.py` 是唯一模型入口，`get_llm()` 每次现读 `Settings()`
- `app/agent/workflow.py` 图拓扑（Ch05 七节点 + Ch06 退款三节点 + Ch08 建单两节点）
- `app/agent/nodes.py` 节点实现（coref / intent / route / retrieval / gate / agent / order_inject / policy_search / agent_refund / ticket_check / ticket_confirm / logging）
- `app/knowledge/` 检索器（hybrid_search / embedding / reranker / chunking / builder / dig）
- `app/tools/` 工具系统（registry 注册中心 / executor 执行引擎 / validate 参数校验；内置 query_order / query_product / query_faq + create_ticket，物流/售后经 MCP 动态接入）
- `app/api/chat.py`：`/chat`（SSE 图管线）、`/tickets`、`/extract`、`/api/tools`（工具清单查看）、`/api/tools/refresh`（MCP 重发现）
- `app/topics/`：Ch10 六件套（taxonomy 17 类类目表 / seed_demo_data 确定性数据集 / labeling 预标 / train 微调 / evaluate 评测 / service fail-open 推理）；`app/api/topics_api.py` 旁路归类 + 验收三端点
- 后台页族：`/admin` 总览 + `/kb` 知识库 + `/review` 飞轮审核 + `/observability` 观测成本 + `/rag-eval` RAG 评估 + `/topics`、`/acceptance/*` 分类器验收——统一吸顶导航（纯静态单文件，无构建工具）
- Milvus：`docker-compose.milvus.yml`（standalone + embedded etcd + GHCR minio）
- MySQL 权威源 + Milvus 双写，双写顺序：MySQL pending → embed → Milvus upsert → 回填 done

## 文档索引

- 需求/规格/计划：`docs/ch0X-*.md`（X=01–10，每章 2–3 件：ch01–05 三件套，ch06 缺 plan，ch07–10 为 plan+spec；另有 ch03-kb-console、ch09a-csat 补充文档与 docs/kb/dig-prompt.md）
- 开发日志：`dev-notes/ch0X.md`（X=01–10，另有 ch09a-csat.md）
- 验收报告：`evals/reports/`（ch04_20261030 / ch05_acceptance / ch06_acceptance / ch06_eval）
- 项目指令：`AGENTS.md`（给 AI 协作者的项目规则）
