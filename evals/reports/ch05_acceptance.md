# Ch05 验收报告 · Workflow 确定性编排 + 主力 Agent 节点

> 日期:2026-11-03。分支 `feat/ch05-workflow-agent`(计划基线 `5e91a6c` → T7 `5ea6cf0`)。
> 全量回归:**226 passed**(Ch04 200 − 3 退役 refuse + Ch05 新增 29)。

## 功能演示命令

```bash
uvicorn app.main:app --port 8000 --reload   # 聊天页 http://127.0.0.1:8000/
python evals/run_ch05_intent_eval.py         # 意图评估集(需真实端点,缺 key 优雅 SKIP)
```

## 验收五条(机器验收,均钉在测试)

| # | 验收项 | 机器证据 | 状态 |
|---|--------|----------|------|
| 1 | 政策类问题,日志可见强制检索节点 | `test_trace_rows_written`——商品咨询出口 trace 表含 `retrieval` + `intent` 行(retrieval payload 含 hits/max_score);gate 判定行 payload 含 passed/threshold | ✅ 绿 |
| 2 | 「订单 1001 的物流」Agent 自调工具 | `test_tool_call_full_flow`——tool 帧含 query_order、落库 tool 角色消息;`test_react_multi_step` 工具序列钉死 | ✅ 绿 |
| 3 | 投诉双按钮各自行为 | 后端:`test_complaint_emits_handoff_options`——handoff 帧 options=["human","ticket"]、fixed_response=COMPLAINT_TEXT;前端:renderHandoff 独立按钮 + 转人工模拟气泡 + 建工单确认框 POST /tickets(JS 语法校验通过);`test_tickets.py` 契约 2 passed(tickets 表新行 + conversations.status=handled);都不点 → 无任何动作(帧协议无副作用) | ✅ 绿(后端钉死,前端过页确认) |
| 4 | 闲聊固定话术 | `test_chat_streams_fixed_chitchat`——content 帧 = CHITCHAT_TEXT;trace 无 agent 节点行(chitchat 出口不进 Agent) | ✅ 绿 |
| 5 | 先查订单再查物流 ReAct 多步 | `test_react_multi_step_and_handoff_marker`——tool 帧序列 = [query_order, query_logistics](≥2 步);agent_steps 落 trace | ✅ 绿 |

## 意图识别评估集

30 条标注样例(七类各 4 条)评估脚本 `evals/run_ch05_intent_eval.py`:

**[SKIP] 真实端点不可用**——`.env` 配的 qwen3.8-max 免费配额耗尽(上游 403 `insufficient_quota`,非密钥/配置问题)。脚本本身验证过:请求真实发出、解析/容错/SKIP 路径逻辑正确;配额恢复后重跑即可。**这是本次验收唯一未真实跑通的部分,待复验。**

## 测试结果

- 全量 `pytest`:**226 passed**(0 失败)
- 新增测试文件 5 个(test_naive_loop / test_ch05_workflow / test_ch05_intent / test_ch05_gate / test_ch05_agent / test_tickets)+ 迁移 3 个(test_chat / test_chat_tools / test_chat_qc,删 3 个 refuse 用例)
- 单测全程不触真实外部服务(conftest 隔离约定)

## 真实链路待复验项

- 五条验收的端到端版本(真实模型发消息看 SSE 帧流 + trace 表 + tickets 表)——需 .env 端点配额可用
- 意图评估集准确率数字

复验步骤:恢复端点配额 → `uvicorn app.main:app --port 8000 --reload` → 逐条发验收问题看 SSE 帧与 trace 表;跑 `python evals/run_ch05_intent_eval.py` 拿准确率。
