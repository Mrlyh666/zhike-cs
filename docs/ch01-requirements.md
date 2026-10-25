# Ch01 · 电商智能客服系统 —— 纯对话跑通（需求规格）

> 来源：用户提示词（2026-10-25）。本文件是 Ch01 的需求规格，作为 Superpowers 流程（brainstorm → plan → TDD → code review → finish）的输入。
> 开发过程日志见 `dev-notes/ch01.md`。

## 1. 目标
用 **Superpowers 流程**开发一个电商智能客服系统。Ch01 只做一件事：**先跑通纯对话**——流式多轮对话 + Prompt 管理 + 结构化输出 + 最简上下文管理。

## 2. 功能需求

| # | 需求 | 说明 |
|---|------|------|
| 1 | 对话接口 | 支持多轮对话；**SSE 流式输出、逐 token 推送** |
| 2 | Prompt 管理 | 用 LangChain **`PromptTemplate`** 模板化；System Prompt 写清客服**角色设定**与**行为约束** |
| 3 | 结构化输出 | 把用户的售后描述提取成**固定字段**（订单号、诉求类型、期望方案）；用 **`with_structured_output`** 实现 |
| 4 | 多轮上下文（最简版） | 历史消息**裁剪** + **token 预算控制** |

## 3. 技术栈（定死，实现中不可自行更换）

- **语言 / 框架**：Python + FastAPI + LangChain
- **模型接入**：直连上游；应用侧统一说 **OpenAI 协议**；**地址、模型名、密钥全部放 `.env`**
- **可替换后端**：GPT、Claude、DeepSeek、Ollama 都能换着接（通过改 `.env`）

## 4. 本章不做

- 工具调用（tool calling）
- Agent 循环
- （先跑通纯对话，以上留给后续章节）

## 5. 验收标准

1. `curl` 调对话接口能看到**流式回复**
2. 连续问两轮，第二轮能**接住第一轮的上下文**
3. 发一段售后描述，能拿到**结构化 JSON**（订单号 / 诉求类型 / 期望方案）

## 6. 工作要求

1. **流程**：全程走 Superpowers 流程，技能自动触发。
   - 产出不是可单测代码的任务（**纯 Prompt、数据类**）→ 把 **TDD 那步换成拿标注样例或评估集跑一遍验证**，其余步骤照走。
   - **聊天页面是例外** → 用 **Vibe Coding** 方式直接做：用户描述效果、我改，不套 brainstorm / TDD / code review 那套流程。
2. **过程留痕**：在仓库 `dev-notes/ch01.md` 追记开发过程。每完成一个阶段（**brainstorm 定稿、计划评审通过、每个任务完成、code review 结论、finish**）就补一段，记四样：
   1. 我这一步发的**关键原话**
   2. 你的**关键产出**（spec / plan 路径、评审结论）
   3. 我**拒绝或纠偏**了什么
   4. **翻车与返工**
   - ⚠️ **不许收尾时一次性补记**，必须随阶段滚动追记。
3. **查文档**：涉及具体库 / 框架 / API 的用法（FastAPI、SQLAlchemy、LangChain、LangGraph、Milvus、Langfuse 等），**一律先用 Context7 MCP 查最新官方文档和接口定义再动手**，别凭记忆写（版本对不上的 API 是返工重灾区）。
4. **选型不可自行更换**：上面点名的技术选型是定死的；实现中发现矛盾或走不通，**停下来问用户**，不要自行换方案。
5. **完结交付**：功能演示命令、测试结果、dev-notes 路径。

## 7. 交付物清单

- 可运行的 **FastAPI + LangChain** 服务（纯对话，无工具调用 / Agent）
- `.env`（模型地址 / 模型名 / 密钥，统一 OpenAI 协议）
- 需求文档：`docs/ch01-requirements.md`（本文件）
- 开发日志：`dev-notes/ch01.md`
- 演示命令 + 测试结果（见 finish 阶段）

## 8. 依赖与前置

- 需要一个可用的上游模型端点（OpenAI 协议）+ API Key，写入 `.env`
- Context7 MCP 已挂载（`mcp__context7__query-docs` / `mcp__context7__resolve-library-id`），用于查证最新 API
