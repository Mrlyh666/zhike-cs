# AGENTS.md · mewhelp 项目指令

## 项目是什么
"喵帮忙"电商智能客服的教学/求职项目（Ch01：纯对话内核）。FastAPI + LangChain，三个端点：`GET /`（星露谷风聊天页）、`POST /chat`（SSE 逐 token 流式多轮对话）、`POST /extract`（售后结构化提取）。会话存内存、不持久化；无鉴权。规格见 `docs/ch01-spec.md`，需求见 `docs/ch01-requirements.md`。

## 常用命令
```bash
# 运行(开发模式)
uvicorn app.main:app --port 8000 --reload

# 全量测试(不需要真实模型端点,19 个用例全用桩)
pytest

# 评估集验证(需要 .env 配好真实可用端点)
python evals/run_eval.py
```

## 模型接入约定（关键）
- 后端无关：统一 OpenAI 协议，`base_url` / `model_name` / `api_key` / `max_context_tokens` 全在 `.env`（模板见 `.env.example`），换模型只改 `.env`，**代码不动**。`.env` 不入库，不要把密钥写进任何提交。
- `get_llm()` 每次调用都现读 `Settings()`，不做模块级缓存——这是评审定下的，避免测试拿到过期配置；改配置相关代码时勿退回缓存写法。
- 端点可能是阿里云 MaaS 等兼容模式，`MODEL_NAME` 必须与部署上实际存在的模型名一致，否则上游报 `Model not exist`（不是密钥问题）。
- 流式 chunk：思考模型的推理 chunk `content` 为空，`/chat` 里必须跳过空 chunk 再推送。

## 提取链的防编造边界（易忽略）
`extract_after_sales()` 有两层护栏：提取前注入引导 SystemMessage 禁止占位值；之后校验 `order_id` 必须是用户原文子串，否则归 `null`。改动 `/extract` 或评估集时保持这两层语义——历史教训：模型曾编造 UUID 或填 `'1'`/`'unknown'` 占位。

## 架构边界
- `app/core/llm.py` 是唯一模型入口；`app/api/chat.py` 的 `extract_after_sales()` 同时服务 `/extract` 和 `evals/run_eval.py`（评估必须与线上同路径，勿复制逻辑）。
- System Prompt 用 `PromptTemplate` 管理（`app/prompts/system.py`），评估集 `system_prompt_samples.json` 依赖其行为关键词。
- 测试约定：`pytest.ini` 已设 `asyncio_mode=auto`、`pythonpath=.`；异步桩要用 async 生成器（曾因同步生成器桩返工）。
- 涉及 FastAPI / LangChain API 写法，实现前先用 Context7 查最新文档（项目需求明确要求）。

## 文档分工
- `dev-notes/ch01.md`：随阶段滚动追记的开发日志（用户原话/产出/纠偏/翻车），不做收尾补记。
- `.superpowers/sdd/ch01-plan/progress.md`：逐任务实现台账。
- 工具调用 / Agent / 持久化 / RAG 是后续章节内容，本章明确不做，勿顺手添加。

## 维护规则
项目结构、构建/测试命令、架构边界、开发约定或本文件记录的其他事实发生变化时，必须在同一次改动中同步更新本文件：用当前事实替换过期表述，不逐次追加变更历史。本文件保留当前规则、命令、架构边界和非显然注意事项；详细事故复盘、性能对比、实验过程和已完成迁移记录放入 `docs/` 等有链接的文档，仅在任务相关时读取。不得为控制篇幅而丢弃用户已有规则或静默截断已有指令；如需迁移或删除已有长文件内容，先提出方案并取得用户明确同意。
