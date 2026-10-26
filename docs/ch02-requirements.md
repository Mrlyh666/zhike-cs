# Ch02 需求 · 给客服系统装上查数据的能力（Function Calling）

> 用户原始提示词存档(2026-10-26)。上游:Ch01 纯对话内核(见 `ch01-spec.md`)。

## 原始提示词

我要用 Superpowers 模式给现有的客服系统装上查数据的能力，用 Function Calling 让模型自己决定调什么工具。

### 功能需求

1. 项目基建搭正式：FastAPI 加 SQLAlchemy 的分层骨架；Docker 起 MySQL；建四张表灌测试数据——
   - `faq`（问题、答案、分类）
   - `conversations`（会话壳：用户、处理状态、创建时间）
   - `messages`（消息流水：会话 id、role 取 user/assistant/tool、内容、工具调用申请与 tool_call_id、创建时间）
   - `tickets`（工单号主键、关联会话、问题描述、工单类型、处理状态、创建时间）
2. 用 LangChain 的 `@tool` 装饰器定义五个业务工具：
   - `query_order` 查订单、`query_product` 查商品、`query_logistics` 查物流：真实场景该调公司电商系统和物流系统的 API，演示起见在工具内部随机生成数据返回，不接真实接口、不建表
   - `query_faq` 查常见问题：用 SQL LIKE 关键词查 `faq` 表
   - `create_ticket` 创建人工工单：写入 `tickets` 表
3. 工具基础设施：注册管理、参数 Schema 校验、执行错误处理、超时重试，工具结果回灌给模型组织回答
4. 工具链接进现有客服聊天入口：那个 SSE 流式聊天页，用户问一句后端就走「模型定工具 → 执行 → 回灌收敛」；最终回答仍 token 流式吐出，工具执行那一段先推个状态帧；聊天记录（含工具调用与结果）落 `conversations`/`messages` 表；聊天页在气泡里显示这轮调了哪个工具（工具轨迹小徽章）
5. 只做单轮调用：模型调一次工具就收敛

### 技术栈

- FastAPI + SQLAlchemy + MySQL（Docker 起）
- LangChain `@tool` 装饰器

### 本章不做

- 多轮自动循环的 Agent Loop
- 向量检索、RAG

### 验收标准

1. 浏览器打开聊天页，问「订单 1001 的物流到哪了」，能看到模型选中工具（气泡带工具徽章）并按返回结果作答
2. 问「退货政策是什么」，`query_faq` 查到并作答
3. 换个说法问「邮费是多少」，确认关键词查表查不出来——这个漏召回是预期结果，记下来留给下一步升级

### 工作要求

1. 全程走 Superpowers 流程，技能自动触发；产出不是可单测代码的任务（纯 Prompt、数据类），把 TDD 那步换成拿标注样例或评估集跑一遍验证，其余步骤照走；聊天页改造是例外，用 Vibe Coding 方式直接做，我描述效果你改，不套 brainstorm、TDD、code review 那套流程
2. 过程留痕：在仓库 `dev-notes/ch02.md` 里追记开发过程，每完成一个阶段
3. Context7 查最新库 / API 文档再动手
4. 技术选型定死，走不通停下问我
5. 完结交付：功能演示命令、测试结果、dev-notes 路径
