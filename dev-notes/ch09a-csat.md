# Ch09 开发日志 · CSAT 满意度调查与数据闭环

## 阶段 0 · brainstorm 定稿(2026-11-06)

- **① 用户关键原话**:满意度调查消费闭环问"你推荐什么/你建议怎么选/这两个组合你推荐哪一个"——最终拍板「点'未解决'后才追询 + 独立满意度调查表」。
- **② 关键产出**:spec 定稿 `docs/ch09-spec.md`(8 节:现状三缺口/目标边界反目标/已定决策/csat_surveys 表+工单状态机/两个 API/前端交互/六条验收/实现裁定);实施计划 `docs/ch09-plan.md`(T0-T5 + Self-Review 五项全过)。
- **③ 拒绝/纠偏**:用户否掉了"会话结束主动弹窗"与"满意度挂工单表加字段"两个方案(我给出的备选被拒),理由:打扰用户 + 锁死核心表结构。
- **④ 翻车/返工**:无。

## 阶段 1 · T0-T5 执行(2026-11-06)

- **① 用户关键原话**:「继续」(批准计划后进入执行)。
- **② 关键产出**(分支 feat/ch09-csat):
  - T0: CsatSurvey 模型 + tickets 枚举扩展 csat_pending + DDL 存档(8779e24)
  - T1: POST /api/tickets/{no}/feedback——状态机(👍 resolved 直达/👎 csat_pending),5 测试(5c287d6)
  - T2: POST /api/csat/survey——pydantic 校验/ticket 404 防孤儿/重复评价幂等,5 测试(1437d6d)
  - T3: 验收 e2e 四条(👍落 resolved 无调查行/👎 pends/评价闭环落库含 comment/关闭不阻塞可再 👍)
  - T4: 前端反馈接后端 + 追询问卷浮层(Vibe):addFeedback 加 ticketNo(回复文本正则提取,无工单轮次不渲染),👍/👎 走 API,👎 成功后弹 1-5 星+文字浮层,提交 201 后「感谢反馈」;conversation_id 兜底链(显式 > 工单反查 > 422)
- **③ 拒绝/纠偏**:无。
- **④ 翻车/返工**:
  - 计划写"校验失败 400"与 FastAPI 默认冲突 → 裁定改 422(不加全局 handler),测试/计划同步修订。
  - 全量回归 11 failed(Foreign Key constraint failed)——测试造工单挂 conversation_id=1 但会话行不存在,单独跑侥幸绿(依赖建表顺序);修为造工单前先建会话行。
  - 枚举断言 `str(Enum.type)` 不含值列表 → 改用 `type.enums`。
- **⑤ 测试**:ch09 单独 18 passed;全量回归见阶段 2。

_(下一步:全量回归确认 → README/AGENTS 同步 → 合回 main)_
