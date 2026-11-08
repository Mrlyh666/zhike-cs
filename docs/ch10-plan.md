# Ch10 主题分类器 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 微调 17 类多标签主题分类器,旁路批量归类飞轮低置信度问题,落 `topic_classifications` 喂主题分布页。

**Architecture:** `app/topics/` 六件套(类目表/造数据/预标/训练/评测/推理服务),运行时经 `app/api/topics_api.py` 暴露批归类与统计端点;训练与评测为离线 CLI,产物落 `data/ch10/`。实时对话主链路零改动。

**Tech Stack:** hfl/chinese-roberta-wwm-ext + HuggingFace Trainer(CPU 全参)、复用 `get_llm()` 造数据/预标、FastAPI + SQLAlchemy、pytest(全桩)。

**Spec:** `docs/ch10-spec.md`(含 builder check §11——实现细节冲突时以 spec §11 为准)

## Global Constraints

- 17 类固定:退换货、物流、尺码、发票、质量问题、运费、优惠活动、价保、支付、订单修改、库存补货、商品信息、保修维修、账号、会员积分、评价、其他;边界:修归保修维修、退归退换货;运费管钱、物流管货;价保补差价、优惠管券
- 多标签铁律:字面提到几个诉求打几个标签,一个不多一个不少
- LoRA/QLoRA/embedding 微调/意图微调 不做;实时对话链路不调分类器(纯旁路)
- 数据规模:每类 ~40 条、总 ~680 条,80/10/10 分层,增强只扩训练集
- `topic_classifications` DDL 用户定稿(spec §7)逐字落 `migrations/ch10_topics.sql`,含 `SET NAMES utf8mb4`,勿改
- 测试走 conftest sqlite 全桩,不触真实外部服务;造数据/预标属离线脚本不受此限(真实 API)
- 训练依赖落 `requirements-ch10.txt` 不进主 requirements;`data/ch10/model/` 进 .gitignore
- dev-notes/ch10.md 每阶段追记(用户原话/产出/纠偏/翻车)

## Review Focus

1. LLM 返回越界标签(不在 17 类内)→ 过滤丢弃,不进表不崩 → T2 用例
2. 单条问题 0 命中(连"其他"都不像)→ 兜底归"其他" → T2 用例
3. classify-batch 空批次/全已归类 → 返回 `{"classified": 0}` 不报错 → T5 用例
4. classify-batch 并发/重复触发 → 预查询排除 + 唯一键兜底,不 500 不重复写 → T5 用例
5. model 目录缺失/未训练 → 服务加载 fail-open 返回 None,页面显示"未训练",端点返回 503 → T5 用例

---

### Task 1: 类目表 + 造数据管线(T1)

**Files:**
- Create: `app/topics/__init__.py`, `app/topics/taxonomy.py`, `app/topics/data_gen.py`
- Create: `data/ch10/.gitkeep`, `requirements-ch10.txt`(torch/transformers/scikit-learn,版本按本机现装)
- Test: `tests/test_ch10_taxonomy.py`

**Interfaces:**
- Produces: `taxonomy.LABELS: list[str]`(17 类,顺序固定即标签映射顺序)、`taxonomy.TAXONOMY: list[dict]`(label/boundary/description)、`taxonomy.BOUNDARY_RULES: str`(近邻边界说明串,供 Prompt 复用);`data_gen.generate_questions(per_class: int = 40) -> list[dict]`(字段:question/source/true_labels)、`data_gen.clean(text: str) -> str`、`data_gen.stratified_split(rows: list[dict]) -> dict[str, list[dict]]`(键 train/val/test,多标签样本按任一类计的样本级迭代分层)、`data_gen.augment(train_rows: list[dict]) -> list[dict]`

- [ ] **Step 1: 写 taxonomy 测试**——断言 `LABELS` 恰 17 个且含四大领头类、`TAXONOMY` 每项 boundary 非空、"修/退/运费/价保"四条边界规则出现在 `BOUNDARY_RULES`
- [ ] **Step 2: 跑测试确认失败** `pytest tests/test_ch10_taxonomy.py -v`(ModuleNotFoundError)
- [ ] **Step 3: 实现 taxonomy.py**——类目表按 spec §5 逐字落,纯常量模块
- [ ] **Step 4: 跑测试通过**;实现 data_gen.py(清洗:手机号/订单号正则打码+去重;造数据 Prompt 用 `get_llm()` 每批 5 条带 few-shot,越界标签过滤;分层贪心;增强=同义词表替换+句式模板微调,仅对 train)
- [ ] **Step 5: 冒烟验证(标注样例代替 TDD)**——`python -m app.topics.data_gen --per-class 5 --out data/ch10/smoke.csv` 真跑 3 类×5 条,人工抽 10 条核口径;dev-notes 记抽样结论
- [ ] **Step 6: Commit** `feat(ch10): taxonomy + data pipeline`

### Task 2: 预标 + 三份 split(T2)

**Files:**
- Create: `app/topics/labeling.py`, `data/ch10/taxonomy_pinned/` 无——产出三份 CSV
- Create: `evals/ch10_label_samples.json`(20 条人工定标样例,含"买大了想退"→[尺码,退换货] 双标签、"发票丢了能补开吗"→[发票]、纯物流句、修机句等边界用例)
- Test: `tests/test_ch10_labeling.py`(全桩,不触真实 LLM)

**Interfaces:**
- Consumes: Task 1 的 `LABELS`/`BOUNDARY_RULES`/`generate_questions`
- Produces: `labeling.prelabel(texts: list[str]) -> list[list[str]]`(越界过滤、空结果兜底["其他"]);`data/ch10/{train,val,test}.csv`(列:question,labels 空格分隔多标签,split 已定)

- [ ] **Step 1: 写测试**——桩 LLM 返回越界标签→过滤;返回空→兜底["其他"];合法多标签原样保留
- [ ] **Step 2: 跑失败→实现 labeling.py→跑通过**(Prompt:术语表+边界规则+铁律"一个不多一个不少",JSON 输出)
- [ ] **Step 3: 标注样例验证(代替 TDD 的评估步)**——脚本跑 20 条样例,预标与人工定标逐条对比,**准确率 ≥ 0.8 才过**;不过则改 Prompt 重跑
- [ ] **Step 4: 全量造+预标**——`python -m app.topics.data_gen --per-class 40` → 预标 → `stratified_split` → 三份 CSV 落盘;打印每类条数分布留档
- [ ] **Step 5: Commit** `feat(ch10): labeling + splits`

### Task 3: 训练(T3)

**Files:**
- Create: `app/topics/train.py`(CLI:`python -m app.topics.train --data data/ch10 --out data/ch10/model`)

**Interfaces:**
- Consumes: Task 2 三份 CSV、`taxonomy.LABELS`(标签顺序=id 映射)
- Produces: `data/ch10/model/`(config/tokenizer/权重/label_map.json)

- [ ] **Step 1: 实现训练脚本**——`BertForSequenceClassification(problem_type="multi_label_classification", num_labels=17)`,seq_len 64、batch 8、lr 2e-5、`eval_strategy="epoch"`、`load_best_model_at_end`、`metric_for_best_model="f1"`、`EarlyStoppingCallback(patience=2)`、`dataloader_num_workers=0`
- [ ] **Step 2: 冒烟**——100 条 × 1 epoch 可跑通、产出可加载模型、打印单 epoch 耗时估算全量时长(超 3 小时则减 epoch,记录)
- [ ] **Step 3: 全量训练**——产出 model/ + 训练日志落 `data/ch10/train_log.txt`;dev-notes 记最终验证集 F1 与早停轮次
- [ ] **Step 4: Commit** `feat(ch10): training`(model/ 不入库)

### Task 4: 评测报告(T4)

**Files:**
- Create: `app/topics/evaluate.py`(CLI:`python -m app.topics.evaluate --model data/ch10/model --test data/ch10/test.csv`)

**Interfaces:**
- Consumes: Task 3 model/、Task 2 test.csv
- Produces: `data/ch10/eval_report.json`——按类 P/R/F1、micro/macro F1、17×17 逐类误判矩阵(阈值化口径,报告内注明)

- [ ] **Step 1: 实现评测脚本**——sigmoid 0.5 阈值化,sklearn classification_report + 手写误判矩阵
- [ ] **Step 2: 真跑落报告**;人工抽 5 条判错样本复核,结论记 dev-notes(错在哪、术语表边界是否要补)
- [ ] **Step 3: Commit** `feat(ch10): evaluation report`

### Task 5: 部署——模型/端点/落表(T5)

**Files:**
- Create: `migrations/ch10_topics.sql`(spec §7 DDL 逐字)、`app/topics/service.py`, `app/api/topics_api.py`
- Modify: `app/db/models.py`(加 `TopicClassification`:labels JSON 列、sqlite 兼容)、`app/main.py`(挂 router + `/topics`、`/topics/questions` FileResponse 路由)、`.gitignore`
- Test: `tests/test_ch10_api.py`

**Interfaces:**
- Produces: `service.load_classifier() -> Classifier | None`(fail-open,None=未训练)、`Classifier.predict(texts: list[str]) -> list[list[tuple[str, float]]]`(标签,置信度);端点 `POST /api/topics/classify-batch`→`{"classified": int}`、`GET /api/topics/stats`→`[{"label", "count"}]`(17 类全量,0 计数保留)、`GET /api/topics/questions?label=`

- [ ] **Step 1: 写失败测试**——表建得出来;classify-batch 对桩分类器写表+幂等(重复触发 classified=0);空批/全已归类不报错;model 缺失 fail-open 503;越界标签过滤(桩返回"其他"外乱串)
- [ ] **Step 2: 跑失败 → 实现三件 → 跑通过**;`CREATE TABLE` 对生产库执行(带 `SET NAMES utf8mb4`)
- [ ] **Step 3: 真实批跑**——`curl POST /api/topics/classify-batch`,真实问题池 4 条 + 样例注入的低置信问题归类落表,SQL 核对 labels
- [ ] **Step 4: Commit** `feat(ch10): topics api`

### Task 6: 前端主题分布页(Vibe 豁免)

**Files:**
- Create: `static/topics.html`(分布图表:17 类条形,零计数也显示;点击类目跳 `/topics/questions?label=`)、`static/topics_questions.html`(类目问题列表)

- [ ] **Step 1: 直接实现**,用户描述效果迭代,不套评审
- [ ] **Step 2: 浏览器自验截图描述给用户;Commit** `feat(ch10): topics pages`

### Task 7: 验收 + review + finish

- [ ] **Step 1: 验收三条逐条跑**——①eval_report.json 含各类 F1+矩阵;②/topic 分布页出统计;③"买大了想退"在 test.csv 且预测双标签
- [ ] **Step 2: 全量 pytest 回归** `pytest -q`(现有 388+ 不破)
- [ ] **Step 3: code_review(单文件深度),按结论修复**
- [ ] **Step 4: README/AGENTS.md 同步 Ch10 段;dev-notes 收尾;finish 流程建 `feat/ch10-topic-classifier` 分支交付**
