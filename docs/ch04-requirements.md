# Ch04 需求存档 · RAG 进阶(混合检索 + 重排 + 评估体系)

> 用户原始需求(2026-10-29),本文为权威存档;实现以 Superpowers 流程推进。

## 前置:建表 DDL(用户提供,权威)

```sql
-- ch04 · RAG 进阶 · 建表 DDL
-- 本章新建:low_confidence_questions(低置信度问题池)、faith_cases(编造个案台账)
-- 本章只靠 useful 自评判入池(useful=false 才入,不单独存该字段);ch09 会给这张表 ALTER 加归并字段
SET NAMES utf8mb4;

CREATE TABLE low_confidence_questions (
  id              BIGINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT '主键',
  conversation_id BIGINT UNSIGNED NULL                    COMMENT '来源会话',
  raw_question    TEXT            NOT NULL                COMMENT '用户原话,带情绪口语',
  source          ENUM('retrieval_low_conf','self_check','user_feedback') NOT NULL COMMENT '入池入口:检索证据低 / 生成自评不足 / 用户反馈未解决',
  reason          TEXT            NULL                    COMMENT '判不能的原因,留作复盘',
  created_at      DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '入池时间',
  PRIMARY KEY (id),
  KEY idx_source (source),
  KEY idx_created_at (created_at),
  CONSTRAINT fk_lcq_conversation FOREIGN KEY (conversation_id) REFERENCES conversations (id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='低置信度问题池';

CREATE TABLE faith_cases (
  id            BIGINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT '主键',
  eval_id       VARCHAR(16)     NOT NULL                COMMENT '评估集题号,如 A43;一题一行',
  bucket        VARCHAR(24)     NOT NULL                COMMENT '题目所属桶:A_policy / B_model / C_colloquial / E_multi',
  query         VARCHAR(512)    NOT NULL                COMMENT '用户问题原文',
  strategy      VARCHAR(24)     NOT NULL DEFAULT 'hybrid_rerank' COMMENT '产出这条答案的检索策略',
  answer        TEXT            NOT NULL                COMMENT '被判编造的那版生成答案原文',
  reason        TEXT            NOT NULL                COMMENT '裁判给的理由:编在哪一句',
  citations     JSON            NULL                    COMMENT '这一轮喂给模型的 Top-K 证据全集快照:[{n,chunk_id,section_path,question,answer}];答案里的角标 [n] 就是这份列表的序号,答案通常只引用其中两三条;老数据没记为 NULL',
  judge_model   VARCHAR(64)     NULL                    COMMENT '判这条的裁判模型',
  status        ENUM('未解决','已解决','无需解决') NOT NULL DEFAULT '未解决' COMMENT '处置状态,人工点按钮改',
  seen_count    INT UNSIGNED    NOT NULL DEFAULT 1      COMMENT '被判编造的累计次数(跨轮)',
  first_seen_at DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '第一次被判编造的时间',
  last_seen_at  DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '最近一次被判编造的时间',
  resolution    VARCHAR(300)    NULL                    COMMENT '处置说明:标已解决要写清怎么解决的,标无需解决要写清为什么不用改;退回未解决时清空。空着的处置在台账上等于没有交代',
  resolved_at   DATETIME        NULL                    COMMENT '最近一次被标为已解决/无需解决的时间;复发后仍保留,用来标「复发」',
  PRIMARY KEY (id),
  UNIQUE KEY uk_eval_id (eval_id),
  KEY idx_status (status),
  KEY idx_last_seen_at (last_seen_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='ch04 忠实度编造个案台账';
```

- 关键语义:① 低置信池本章只靠 useful 自评判入池(useful=false 才入,不单独存该字段),ch09 会 ALTER 加归并字段;② faith_cases 一题一行(uk_eval_id),重复判编造更新快照 + seen_count,「已解决」复发自动退回「未解决」,citations 存当轮 Top-K 证据全集快照。
- **执行偏离注记(用户拍板 2026-10-29,A)**:`low_confidence_questions.conversation_id` 由 `BIGINT UNSIGNED` 改为 `int`——现有 `conversations.id` 为 `int`,MySQL FK 要求同类型同符号(ERROR 3780);其余 DDL 逐字执行。

## 功能需求

1. **混合检索**:关键词召回落 Milvus 原生 BM25 全文检索(2.5 版起),text 字段挂 BM25 函数,中文分词用内置 chinese analyzer;dense 向量与 BM25 各召回 Top-50,`hybrid_search` 配 RRF 融合。
2. **重排**:bge-reranker-v2-m3 精排出 Top-10;组装 prompt 时最相关的放首尾,不按分数顺序堆中间。
3. **元数据过滤**:支持按品类等字段先过滤再检索。
4. **Query 理解**:口语模糊问法改写归一成标准问法;同义词扩展只在检索侧做,不在入库侧拆存多份。
5. **生成质量控制**:
   - 回答带引用编号,编号能映射回来源 chunk 的章节路径、跳回原文;
   - 检索不到或证据置信度低 → 显式拒答,不硬编答案;
   - 生成阶段模型自评召回知识够不够答,不够则拒答并把问题落进 `low_confidence_questions`(原话、来源会话、入池入口、判不能原因、时间);
   - System Prompt 列明禁止承诺的负面知识(如不承诺到账时间)。
6. **评估体系**:带难度梯度、标注 ground-truth 的评估集;检索段评 Recall@K、MRR,生成段评 Faithfulness;**纯向量 / 纯 BM25 / 混合 / 混合+Rerank 四策略对比**,按 query 类型分桶出报告。
7. **前端配套**:聊天页引用编号可点,点开看来源 chunk 原文与章节路径;每段回答左下角满意度反馈(/),点击点亮 + 显示「已反馈」+ 一次性锁定;**纯前端采集**,为数据飞轮留入口。

## 技术栈(定死)

- Milvus 原生 BM25 + hybrid_search RRF 融合
- 重排模型 bge-reranker-v2-m3

## 本章不做

- 指代消解、多轮改写

## 验收标准

1. 四策略对比报告能跑出数字
2. 问带具体型号的问题,BM25 那路能命中
3. 答案引用编号能定位回原文,聊天页上点引用能看到来源原文
4. 问知识库没有的内容,得到明确拒答,且问题进了低置信度池

## 工作要求

1. 全程 Superpowers 流程,技能自动触发;非可单测产出(纯 Prompt、数据类)用标注样例/评估集跑一遍替代 TDD 验证;前端例外,Vibe Coding 直接做(描述效果我改),不套 brainstorm/TDD/code review。
2. 过程留痕 `dev-notes/ch04.md`,滚动追记四样(用户关键原话/关键产出/拒绝纠偏/翻车返工),不收尾补记。
3. 具体库/框架 API 一律先 Context7 查最新文档再动手。
4. 点名的技术选型定死;发现矛盾或走不通,停下来问,不自行换方案。
5. 完结交付:功能演示命令、测试结果、dev-notes 路径。
