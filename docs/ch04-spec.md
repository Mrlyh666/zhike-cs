# Ch04 设计规格 · RAG 进阶(混合检索 + 重排 + 评估体系)

> 2026-10-29 brainstorm 定稿。需求权威见 `docs/ch04-requirements.md`(含用户建表 DDL);
> 本 spec 只记拍板结论与关键设计,不重复需求原文。

## 拍板 1–10

1. **Milvus 2.5.12**(arm64,DaoCloud 源)——已升级完成,2026-10-29;原生 BM25 能力就绪。
2. **collection 重建为单 collection 双字段**:现有 `knowledge` collection 为 Ch03 dense-only schema,直接 drop 重建(dense 1024 COSINE HNSW 不变 + 新增 BM25 text 字段与 sparse 输出字段);builder 本为全量重建式,kb-build 重灌。不采用双 collection——`hybrid_search`+RRF 是单 collection API,需求点名。
3. **重排接入 = SiliconFlow rerank API**(`POST /v1/rerank`,model `BAAI/bge-reranker-v2-m3`);与 embedding 同 key 同供应商,已实测 200 + 排序正确。
4. **Query 改写 = 每次检索前 LLM 归一改写 + 同义词扩展**(主模型);改写只在检索侧,入库不拆存多份;改写结果与原话一并留痕(评估报告可对照)。
5. **评估集 ~48 题**:四桶 `A_policy` / `B_model` / `C_colloquial` / `E_multi` 各 ~12,桶内嵌难度梯度(易:近义改写;中:口语化/换说法;难:多约束/跨块);B_model 桶需要新增带具体型号的知识文档(现有知识库无型号,一并造);Ch03 的 14 例样本保留不删。
6. **Faithfulness 裁判 = 主模型自判**(逐句引用核对式 prompt,缓解自偏);`faith_cases.judge_model` 记实际裁判模型。
7. **低置信入池口径(DDL 权威)**:本章只 `self_check` 入口入池(生成自评 useful=false);检索不到/证据置信度低 → 只显式拒答**不入池**;`user_feedback` 入口本章不实现(满意度反馈纯前端采集,ch09 数据飞轮再接)。
8. **引用编号机制**:组装 prompt 时证据块带 `[1]..[n]` 序号,System Prompt 要求回答在关键句尾标注 `[n]`;`/chat` SSE 增加引用元数据帧(`citations`),前端凭 `n → {section_path, chunk_id}` 映射展示来源原文(字段以用户 DDL 的 citations 注释为权威:无 source_id);`faith_cases.citations` 快照同构。
9. **首尾组装**:rerank Top-10 按相关性重排为"1,3,5,…,6,4,2"交错进 prompt(最优在首尾,缓解 lost-in-the-middle)。
10. **query_faq 契约不变**(Ch02 评估集 + 其余 4 工具不动),内部从 dense 单路升级为 hybrid 管线;四策略对比只在 eval 脚本参数化跑,不改线上路径。

## 模块结构

```
app/knowledge/
  builder.py     改:schema 加 text/sparse 字段 + BM25 function;insert 带原文 text
  retriever.py   改:semantic_search 保留(评估对照);新增 hybrid_search(dense+BM25 → RRF)
                 新增 RetrievalUnavailable 语义不变
  reranker.py    新:SiliconFlow /v1/rerank 客户端(bge-reranker-v2-m3,复用 embedding 的重试/错误约定)
  query_rewrite.py 新:LLM 口语改写归一 + 同义词扩展(检索侧)
  embedding.py   不动
app/api/chat.py  改:检索走 hybrid+rerank;证据组装带 [n];自评 useful=false → 拒答帧 + 落池;
                 SSE 新帧:{type:"citations", items:[{n,chunk_id,section_path,source_id,question,answer}]}
app/prompts/system.py 改:负面知识清单(不承诺到账时间等)+ 引用编号规则 + 自评指令
app/db/models.py 新:LowConfidenceQuestion、FaithCase(用户 DDL 权威,create_all 生成;MySQL)
evals/
  ch04_evalset.json 新:48 题 4 桶 + ground-truth(chunk 级)+ 难度标注
  run_eval.py   改:四策略对比(pure_dense/pure_bm25/hybrid/hybrid_rerank)× Recall@K/MRR 分桶报告;
                生成段 Faithfulness(裁判落 faith_cases 台账,含 citations 快照)
static/index.html 改:引用编号可点(弹层看原文+章节路径);满意度反馈(纯前端,锁定)
```

## 关键设计

### 混合检索(检索管线)
```
query → query_rewrite(LLM 归一+同义词) → hybrid_search:
    dense(embed 改写后 query, top 50) + sparse(BM25, top 50, chinese analyzer)
    → Milvus hybrid_search + RRFRanker(k=60) → 融合 Top-N
    → rerank(bge-reranker-v2-m3, 精排 Top-10)
    → 首尾交错组装进 prompt
```
- 元数据过滤:`category`/`content_type` 等作为 Milvus filter 表达式,**dense/sparse 两路同 filter** 先过滤再检索。
- 阈值沿用 `kb_min_score=0.55` 语义(现作用于 rerank 后的相关分);检索段打分口径在 eval 报告中分策略呈现。
- BM25 字段内容:复用 Ch03 双写时的 `_vector_text`(category/questions/answer 三格拼接),不新增入库侧拆存。

### 生成质量控制
- 证据块格式:`[n] (section_path)\n<answer 原文>`;System Prompt 要求:① 仅依据证据回答;② 关键句尾标 `[n]`;③ 证据不足或问题超出负面知识边界 → 输出拒答话术并置 `useful=false` 自评(结构化尾帧);④ 负面知识清单:不承诺具体到账时间/退款金额/维修结果,以页面与人工客服为准。
- `useful=false` → SSE 推拒答帧 + 落 `low_confidence_questions`(source='self_check', raw_question=用户原话, reason=自评理由);检索证据空/全低于阈值 → 拒答帧不入池(拍板 7)。
- `/chat` 契约保持 SSE 兼容:新增帧类型,旧前端不识别也能正常显示文本帧。

### builder check 处置(controller 裁定,2026-10-29)
- **citations 快照口径**:K = rerank 后喂给模型的证据全集(Top-10);字段 `{n, chunk_id, section_path, question, answer}`(以用户 DDL citations 注释为权威,无 source_id),`chunk_id` = MySQL knowledge_chunks 主键。
- **collection 重建后的重灌路径**:走现成 `kb-reset`(清 MySQL chunks+staging)→ `kb-build`(重建新 schema 并向量化),零新代码。
- **四策略阈值口径**:检索段只评召回指标(Recall@K/MRR),不做拒答判定;生成段四策略全量生成(不拒答)以评 Faithfulness;拒答阈值 0.55 只作用于线上 hybrid_rerank 路径(rerank 后相关分)。

## 拍板 11–13(2026-10-29 builder check 后用户拍板,全选推荐)

11. **B_model 型号文档由实现方造**:虚构贴合现有品类的演示型号 FAQ(如保温杯 ST-500/ST-800),型号覆盖与评估集 B_model 题目一一对应;内容为演示用假数据。
12. **检索挂接 = 只升级 query_faq 工具链路**:引用编号/自评/落池/改写仅在 query_faq 工具路径生效,闲聊不付检索+改写成本;Ch02 工具编排架构不动。
13. **useful 自评 = 生成后二次结构化调用**(with_structured_output,同 /extract 套路);稳定可靠,代价为每轮 query_faq 问答 +1 次 LLM 调用。

### 评估体系
- 检索段:每题给 ground-truth(chunk 级,含 B_model 型号文档块);指标 Recall@5/Recall@10、MRR;按桶×策略出表。
- 生成段:四策略各生成答案(评估链路与线上同 prompt 组装),主模型自判 Faithfulness(逐句核对引用),被判编造 → 落 `faith_cases`(uk_eval_id 幂等更新:seen_count+1、快照刷新、已解决复发退回未解决,citations 存当轮 Top-K 全集)。
- 报告:`evals/reports/ch04_<date>.md` 数字化落盘。

### DDL 执行
- 用户 DDL 原文执行(MySQL 权威源,`SET NAMES utf8mb4` 在内);SQLAlchemy 模型与 DDL 对齐;测试仍走 conftest sqlite 覆盖(JSON 列 sqlite 兼容)。

## 本章不做(重申)
指代消解、多轮改写;user_feedback 落库;faith_cases 的人工处置界面(表建好,处置按钮留后续)。

## 验收对照(需求 4 项)
1. 四策略对比报告出数字 → evals/reports/
2. 带型号问题 BM25 路命中 → B_model 桶 × pure_bm25 策略证据
3. 引用编号定位回原文 + 聊天页点引用看原文 → SSE citations 帧 + 前端弹层
4. 库外问题明确拒答 + 问题进低置信度池 → 库外样例 × self_check 落池 SQL 证据
