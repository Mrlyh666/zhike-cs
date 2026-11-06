# Ch09 Spec · 满意度调查(CSAT)与数据闭环

> 用户拍板(2026-11-06):「点'未解决'后才追询 + 独立满意度调查表」——本 spec 按此定稿。

## 1. 意图与背景

Ch08 完成后,客服系统具备多轮对话、工单建单、多会话管理能力。本章节解决**服务质量的量化与追踪**:用户对服务是否满意,目前只在工单表里有 `status` 字段(open/processing/resolved),没有独立的满意度评价。本章引入 **CSAT(Customer Satisfaction Score)机制**,当用户表达不满时主动追询,把评价落到独立调查表,给后续服务质量分析提供数据底座。

## 2. 现状缺口(Ch09 探索结论)

| # | 缺口 | 影响 |
|---|------|------|
| 1 | 满意度调查链路:用户点"解决/未解决"只落日志,没更新工单状态 | 反馈断链,工单状态与真实体验脱节 |
| 2 | 无独立调查表:满意度数据没有归档载体 | 无法按客服/按问题类型切片分析 |
| 3 | 追询机制缺失:用户表达不满后没有二次确认 | 一次误触即定案,数据噪声大 |

## 3. 目标 / 非目标 / 反目标

**目标**:
1. 用户点「未解决」→ 工单标记 `csat_pending` → 前端弹出追询问卷(1-5 星 + 可选文字)
2. 用户提交评价 → 落独立调查表 `csat_surveys` → 清除工单 `csat_pending` 标记
3. 用户点「解决」→ 工单直接标记 `resolved`,不追询,不落调查表
4. 追询问卷超时(用户关闭/未响应)→ 工单标记保留,不阻塞用户继续对话
5. 每次评价记录完整上下文:`conversation_id`、`ticket_id`、评分、文字反馈、时间

**非目标**:
- 不做主动推送(会话结束弹窗、短信召回)
- 不做评价数据的实时分析面板(后续章节)
- 不做多语言问卷

**反目标**:
- 把满意度字段塞回工单表(锁死扩展)
- 在用户未表达不满时主动打扰
- 追询问卷阻塞主对话流(用户必须答完才能继续聊)

## 4. 已定决策(用户拍板)

| 决策点 | 选择 | 理由 |
|--------|------|------|
| 触发时机 | 点"未解决"后才追询 | 不打扰无问题用户,反馈质量高,实现简单 |
| 落库位置 | 独立 `csat_surveys` 表 | 生命周期不同(工单会归档,CSAT 长期留存),维度可扩展 |

## 5. 数据模型

### 5.1 新表 `csat_surveys`

```sql
CREATE TABLE csat_surveys (
  id              BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
  conversation_id BIGINT UNSIGNED NOT NULL COMMENT '关联会话',
  ticket_id       BIGINT UNSIGNED NULL COMMENT '关联工单,可空(无工单会话也可评价)',
  score           TINYINT UNSIGNED NOT NULL COMMENT '1-5 星',
  comment         TEXT NULL COMMENT '文字反馈,可空',
  created_at      DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (id),
  KEY idx_conv (conversation_id),
  KEY idx_ticket (ticket_id),
  CONSTRAINT fk_csat_ticket FOREIGN KEY (ticket_id) REFERENCES tickets (ticket_no) ON DELETE SET NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='满意度调查独立表';
```

### 5.2 工单表改动

`tickets.status` 枚举扩展:`open / processing / resolved / csat_pending`。
`csat_pending` 是临时态:用户提交评价后自动回 `resolved`(若此前是 processing 则保持)。

**状态机**:
```
open ──用户点解决──> resolved (终态,不追询)
open ──用户点未解决──> csat_pending ──提交评价──> resolved
processing ──用户点解决──> resolved
processing ──用户点未解决──> csat_pending ──提交评价──> processing (回原态)
```

## 6. 接口设计

### 6.1 `POST /api/csat/survey`

```json
{
  "conversation_id": 42,
  "ticket_id": 1001,
  "score": 3,
  "comment": "客服回复太快,没看清楚"
}
```

**行为**:
1. 校验 `score` ∈ [1,5],越界返回 400
2. 插入 `csat_surveys` 一行
3. 若 `ticket_id` 非空且工单 `status == 'csat_pending'` → 工单状态回退(processing→processing,open→resolved)
4. 返回 `{"survey_id": <id>}`

### 6.2 `POST /api/tickets/{ticket_no}/feedback`

```json
{ "action": "unresolved" }
```

**行为**:
1. 工单状态置 `csat_pending`
2. 返回 `{"ticket_no": <no>, "status": "csat_pending"}`

### 6.3 前端交互(Ch07 反馈按钮改造)

- 用户点 👍 → 直接调 `POST /api/tickets/{no}/feedback` `{action:"resolved"}`,不弹问卷
- 用户点 👎 → 先调 `POST /api/tickets/{no}/feedback` `{action:"unresolved"}`,成功后弹追询问卷(1-5 星 + 文字框)
- 问卷提交 → 调 `POST /api/csat/survey`,成功后显示「感谢反馈」
- 问卷可关闭(右上角 ×),关闭不落库,工单保持 `csat_pending` 不阻塞对话

## 7. 验收标准

| # | 验收 | 验证方式 |
|---|------|---------|
| 1 | 用户点 👍 → 工单直接 `resolved`,无问卷 | 集成测试 + 前端人工 |
| 2 | 用户点 👎 → 工单 `csat_pending` + 问卷弹出 | 集成测试 + 前端人工 |
| 3 | 提交 3 星 + 文字 → `csat_surveys` 新增一行,工单状态回退 | 集成测试(查表断言) |
| 4 | score=6 → 400 拒绝 | 单测(参数校验) |
| 5 | 问卷关闭不落库、不阻塞后续对话 | 集成测试 |
| 6 | 全量回归无波及 | `pytest` 全绿 |

## 8. 实现裁定

- **评分校验在 API 层做**,pydantic `Field(ge=1, le=5)`——模型层不加约束(方便脏数据排查)
- **追询问卷是模态浮层**,复用 Ch07 订单卡片/退款表单的浮层模式(已有 `#side-mask` 遮罩体系)
- **`csat_pending` 不参与既有工单列表过滤**——后台管理页看不到这个状态的工单,避免审核员误处理
- **问卷浮层与聊天输入互不阻塞**——用户可以边填问卷边继续打字,问卷浮层只在右侧
- **`conversation_id` 必填**(从当前会话取),`ticket_id` 可空——无工单的闲聊会话也能反馈
- **不引入新依赖**,纯 FastAPI + SQLAlchemy + 原生前端
