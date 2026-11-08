# Ch10 · 微调多标签主题分类器 规格

> 状态:brainstorm 定稿,已获用户批准 (2026-11-08)。流程:Superpowers(brainstorm → plan → 标注样例验证代替 TDD → code review → finish);前端 Vibe 豁免。

## 1. 意图与动机

飞轮低置信度问题池攒下的真实问题,目前只有"待审队列"这一个出口,没有主题维度的聚合视图——不知道哪类问题堆得多,就没法决定知识库先补哪块。本章微调一个 **17 类多标签主题分类器**,旁路批量归类问题池数据,结果落 `topic_classifications` 表,后台主题分布页一眼看出各主题堆积量。

**为什么是微调而不是 Prompt**:这是求职项目的"训练自己的模型"章节——展示全参微调、评测、服务化全链路能力,而非追求最优分类效果。

## 2. 目标 / 非目标 / 反目标

**目标**
1. 数据四步管线:清洗 → 术语表归并 → 分层抽样 → 增强(只扩训练集)
2. 多标签标注:大模型照术语表预标 + 人工抽审;铁律"一句话字面提到几个诉求打几个标签,一个不多一个不少"
3. RoBERTa-wwm-ext 全参微调,验证集盯分 + 早停防过拟合
4. 测试集按类目 P/R/F1 + 混淆矩阵;自动指标之外人工抽判错样本复核
5. 推理旁路服务:低置信度问题攒批归类,写 `topic_classifications`;实时对话主链路零改动
6. 飞轮后台主题分布页(前端 Vibe 豁免)

**非目标**
- LoRA / QLoRA(大模型手段,本章明确不做)
- embedding 微调、意图识别微调
- `/admin`、`/acceptance` 系列管理后台页面(验证过程愿景列表里的,不在本章六条需求内)
- ONNX 导出(transformers 直接推理足够演示级;留作后续优化口)

**反目标(做了就算失败)**
- 实时对话主链路调用分类器(必须纯旁路)
- 标签"宁多勿漏"——多一个不该有的标签与漏标签同罪
- 近邻类目混淆无边界依据(17 类里修归保修维修、退归退换货;运费管钱、物流管货;价保补差价、优惠管券)

## 3. 约束

| 约束 | 内容 |
|---|---|
| 模型 | 哈工大讯飞 `hfl/chinese-roberta-wwm-ext`,全参微调 |
| 算力 | 本机 CPU only(torch 2.9.1+cpu)→ 数据规模演示级:每类约 40 条,总 ~680 条,CPU 训练 1-2 小时 |
| 数据来源 | 飞轮问题池真实问题(当前仅 4 条)为主,不足由大模型照术语表造模拟问题补足 |
| 表 | `topic_classifications` DDL 用户已定稿(见 §7),`SET NAMES utf8mb4` 保留 |
| 流程 | 产非可单测代码的任务(纯 Prompt/数据/训练)以标注样例/评估集验证代替 TDD |
| 库 API | 涉及 transformers/FastAPI/SQLAlchemy 用法先查 Context7 官方文档 |

## 4. 方案取舍(已定)

| 决策点 | 选定 | 被否的 | 理由 |
|---|---|---|---|
| 训练框架 | HuggingFace `Trainer` | 手写循环 | 早停/评估/日志现成,手写返工温床 |
| 推理形态 | transformers 直接推理(FastAPI 旁路端点) | ONNX 导出 | 演示级批跑一批秒级,ONNX 纯增项 |
| 造数据 | 复用 `get_llm()` 照术语表批量生成 | 收集更多真实问题 | 池里只有 4 条,演示级规模靠造 |
| 数据落盘 | `data/ch10/` CSV(带 split 列) | 数据库 | 可重跑、可 diff、可复核 |
| 标签阈值 | sigmoid 逐类阈值化(默认 0.5,可配) | softmax 单标签 | 多标签语义 |

## 5. 17 类权威类目(术语表)

退换货、物流、尺码、发票、质量问题、运费、优惠活动、价保、支付、订单修改、库存补货、商品信息、保修维修、账号、会员积分、评价、其他。

每类一句边界说明(造数据 Prompt 与预标 Prompt 共用同一份类目表,保证口径一致);近邻边界:修归保修维修、退归退换货;运费管钱、物流管货;价保是补差价、优惠活动是券和满减。

## 6. 数据四步与标注

1. **清洗**:脱敏(手机号/订单号打码)、修错别字与格式
2. **归并术语表**:全系统统一 17 类,近邻靠边界说明划开
3. **分层抽样**:80/10/10 切训练/验证/测试,各类别按比例进三份
4. **数据增强**:同义词替换、句式微调,**只扩训练集**

标注:多标签,LLM 照术语表预标 + 人工抽审折中。预标 Prompt 与造数据 Prompt 均以术语表为唯一口径。

## 7. 表结构(用户定稿,勿改)

```sql
SET NAMES utf8mb4;
CREATE TABLE topic_classifications (
  id            BIGINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT '主键',
  question_id   BIGINT UNSIGNED NOT NULL                COMMENT '归类的问题,指向 low_confidence_questions.id',
  labels        JSON            NOT NULL                COMMENT '多标签,17 类权威类目里命中的若干个',
  classified_at DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '归类时间',
  PRIMARY KEY (id),
  UNIQUE KEY uk_question_id (question_id),
  CONSTRAINT fk_topic_question FOREIGN KEY (question_id) REFERENCES low_confidence_questions (id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='主题分类结果';
```

## 8. 服务与页面

- `POST /api/topics/classify-batch`:问题池未归类(`topic_classifications` 无记录)的攒批 → 分类器推理 → 写表;手动触发,不挂定时
- `/topics`:主题分布页,17 类问题量图表(Vibe 豁免)
- `/topics/questions?label=`:类目问题列表
- 训练产物:`data/ch10/` 下数据集 CSV、`model/`(权重+tokenizer+标签映射)、评测报告(按类 F1 表 + 混淆矩阵)

## 9. 验收标准

1. 测试集各类目 F1 和混淆矩阵报告能跑出来
2. 拿一批攒下的真实问题跑归类,后台主题分布页能看到各类目统计
3. 「买大了想退」这类多诉求句子,能同时命中多个类目(该用例进测试集)

## 10. 留给实现者的

- 目录结构、脚本拆分粒度、增强的具体同义词表
- 早停 patience / 阈值等超参的具体值(合理默认,训练时验证集说了算)
- 模拟问题造数据 Prompt 的具体措辞(以 §5 术语表为口径,标注样例验证通过即可)

## 11. Builder check 结论 (2026-11-08)

已答/自行定(builder 拍板,不改构建物):
- 幂等:端点先查已归类 question_id 排除,唯一键兜底;sqlite 测试同样生效
- 模型与页面:照 ch09 模式——`app/db/models.py` 加 TopicClassification(JSON 列,`_BIGINT` 兼容 sqlite)+ `migrations/ch10_topics.sql` 存用户 DDL;`app/api/topics_api.py` 挂 main.py,页面 FileResponse 进 static/
- 多标签分层:样本级迭代分层(逐类贪心按比例,多标签样本以任一类计),不追求每类严格 32/4/4
- 训练:`TrainingArguments(eval_strategy="epoch", load_best_model_at_end=True, metric_for_best_model="f1")` + `EarlyStoppingCallback(patience=2)`;seq_len 压 64、batch 8、`dataloader_num_workers=0`(Windows);先 100 条冒烟估时
- 混淆矩阵口径:多标签无严格混淆矩阵,按类阈值化出 17×17 逐类误判矩阵,报告注明口径
- 依赖:torch/transformers/sklearn 落 `requirements-ch10.txt` 不进主 requirements;`model/` 加 .gitignore

必须问作者的 1 条(造数据烧真实 API 额度 + 训练时长硬上限)已在对话中确认:演示级规模维持,训练离线跑。
