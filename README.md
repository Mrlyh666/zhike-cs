# 喵帮忙 · 电商智能客服

> 教学/求职项目 · FastAPI + LangChain + LangGraph + Milvus · 无鉴权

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

## 快速开始

```bash
pip install -r requirements.txt
cp .env.example .env  # 填入模型端点配置
uvicorn app.main:app --port 8000 --reload
```

浏览器打开 `http://localhost:8000`——星露谷风聊天页。

### 前端功能亮点

- **Ch05**：转人工 / 建工单双按钮（聊天流内）
- **Ch06**：缺订单号退款 → 聊天流弹出订单卡片（点选自动回填）→ Agent 输出后挂「申请退款」按钮 → 弹表单（原因固定类目下拉自选）→ 提交后回工单号

### CLI 快速验证

```bash
# SSE 流式对话（Ch05 图管线）
curl -N -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id":"demo1","message":"你好"}'

# 退款全链路（验收 3）
curl -N -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id":"demo1","message":"冻干鸡肉粒 1001 能退吗"}'

# 订单选择器触发（验收 4）
curl -N -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id":"demo2","message":"我要退款"}'

# 建工单
curl -X POST http://localhost:8000/tickets \
  -H "Content-Type: application/json" \
  -d '{"session_id":"demo1","description":"测试","ticket_type":"after_sales"}'
```

## 测试

```bash
# 全量测试（258 passed，不需要真实模型端点，全用桩）
pytest

# 意图/指代消解评估（需要 .env 配好真实可用端点）
python evals/run_ch06_eval.py
```

## 架构边界

- `app/core/llm.py` 是唯一模型入口，`get_llm()` 每次现读 `Settings()`
- `app/agent/workflow.py` 图拓扑（Ch05 七节点 + Ch06 退款三节点）
- `app/agent/nodes.py` 节点实现（coref / intent / route / retrieval / gate / agent / order_inject / policy_search / agent_refund / logging）
- `app/knowledge/` 检索器（hybrid_search / embedding / reranker / chunking / builder / dig）
- `app/tools/` 工具注册（query_order / query_product / query_logistics / query_faq / create_ticket）
- `app/api/chat.py`：`/chat`（SSE 图管线）、`/tickets`、`/extract`
- Milvus：`docker-compose.milvus.yml`（standalone + embedded etcd + GHCR minio）
- MySQL 权威源 + Milvus 双写，双写顺序：MySQL pending → embed → Milvus upsert → 回填 done

## 文档索引

- 需求/规格/计划：`docs/ch0X-{requirements,spec,plan}.md`（X=01–06）
- 开发日志：`dev-notes/ch0X.md`（X=01–06）
- 验收报告：`evals/reports/ch0X_acceptance.md`（X=05、06）
- 项目指令：`AGENTS.md`（给 AI 协作者的项目规则）
