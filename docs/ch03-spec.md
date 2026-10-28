# Ch03 · 建知识库(query_faq 升级向量语义检索) — 设计规格

- 状态:草案,待用户评审
- 日期:2026-10-27
- 上游需求:`docs/ch03-requirements.md`(含用户附带 DDL,字段以 DDL 原文为准)
- 前置:Ch02 Function Calling 已合入 main(query_faq 当前是 LIKE 关键词查表)
- 流程:Superpowers(brainstorm 定稿 → writing-plans → 逐任务实现)

## 1. 意图与为什么

给客服系统建知识库:离线把 Markdown 文档和历史客服对话变成结构化知识块,双写 MySQL(权威源)+Milvus(向量);在线把 `query_faq` 的内部实现从 LIKE 关键词换成 dense 向量语义检索,**入参出参契约不变**(keyword 入、JSON 出)。直击 Ch02 验收 3 的遗留:「邮费是多少」换说法召回不到。验证整套 RAG 基建(BGE-M3 + Milvus + 双写幂等)。

## 2. 目标 / 非目标 / 反目标

**目标**
- G1 文档切分:Markdown 按标题层级结构感知切分;超长递归切;块间重叠且裁到最近句号;大表格按行切、每块复制表头
- G2 对话挖知识:定时(可重跑 CLI)从历史对话分批喂 LLM 抽问答对 → `qa_extraction_staging` 暂存 → 整体去重 → 入 `knowledge_chunks`
- G3 落库:category/questions/answer 三格拼文本向量化;四类元数据(章节路径/内容类型/是否关键条款/前后块指针)只存不进向量;问题问法进 questions,政策类填章节标题+上级路径
- G4 双写幂等:MySQL 记 pending → Milvus 写入拿 vector_id 回填转 done;按主键幂等,中断重跑补齐漏块
- G5 在线检索:query_faq 改走「问题向量化 → Milvus Top-K」,契约不变

**非目标(本章不做)**
- 关键词召回、混合检索、重排(只跑 dense 单路)
- 知识后台管理界面;增量文档监听(watch);Langfuse 观测
- 挖掘任务的调度器常驻(见拍板 4)

**反目标**
- 不改 query_faq 的入参出参契约(Ch02 工具签名/评估集不动)
- 不引入本章名单外的向量库/嵌入模型

## 3. 约束

- 技术栈定死:BGE-M3 + Milvus + MySQL 权威源;矛盾即停问用户
- 表结构以用户 DDL 原文为准(`knowledge_chunks` / `qa_extraction_staging`),建表走远程 MySQL 192.168.1.101(Ch02 拍板沿用)
- 涉及 Milvus/pymilvus、SiliconFlow、SQLAlchemy 写法先 Context7 查文档
- 纯 Prompt/数据类任务(切分规则验证、挖掘抽取、检索召回)用评估集替代 TDD,其余照走
- 过程留痕 `dev-notes/ch03.md` 随阶段追记,不收尾补

## 4. 拍板与取舍

**拍板 1 · Milvus 部署 = 192.168.1.101 Docker standalone**(用户已选)
- 与 MySQL 同机;docker compose 起 milvus-standalone(含 etcd/minio),pymilvus 远连 `MILVUS_URI`。
- 放弃 Milvus Lite 本机:Windows 支持未官方认证(pymilvus extra 在 win32 直接排除该依赖),踩坑风险高。
- 放弃 Zilliz Cloud:引入外部账号依赖,演示不需要。

**拍板 2 · BGE-M3 接入 = SiliconFlow API**(用户已选)
- `https://api.siliconflow.cn/v1/embeddings`,model=`BAAI/bge-m3`,OpenAI 兼容,1024 维;与项目「.env 换后端」模式一致。
- **API key 由用户提供**(builder check 拍板):用户注册 siliconflow.cn 后给 key,写本地 `.env`(SILICONFLOW_API_KEY,不入库)。
- key 未配置的降级(builder check 产,我的 call):切分/双写 MySQL/挖知识暂存照常跑(不依赖嵌入),Milvus 写入与在线检索走错误路径返回"嵌入服务未配置"——基建先行,评测/验收等 key。
- 放弃本地 sentence-transformers:~2GB 模型 + torch,Windows CPU 慢,演示不值。
- 注意:BGE-M3 无 query/document 前缀要求,SiliconFlow 接口不带 text_type 参数——统一按 document 编码两侧。

**拍板 3 · 挖掘数据源 = messages 表 + 样例对话文件**(用户已选)
- 真实源:`messages` 表里 Ch02 落痕的客服对话(按会话聚);补充量:造 2~3 个演示对话 Markdown 放 `data/conversations/`。
- 放弃纯文件/纯 DB 两极:真实感与可控量都要。

**拍板 4 · 挖掘任务形态 = 可中断重跑 CLI**(用户已选)
- `python -m app.knowledge.dig` 分批跑(每批 N 个会话),进度落 `qa_extraction_staging.batch_no`;中断后重跑:已 extracted 的批次跳过,未完成批次续跑——正好钉验收 2。不做 APScheduler 常驻。

**拍板 5 · 去重规则**(我的 call,评审可复核)
- 暂存表整体去重:新 QA 对 vs 库内已有知识 + 批内互比,用 BGE-M3 向量余弦相似度 ≥ 0.92 视为重复,重复项 status=discarded,其余 kept 后写入 `knowledge_chunks`。阈值进 `.env` 可调。
- 放弃 LLM 判重:多一跳模型调用且不可复现;向量阈值确定性够演示。

**拍板 6 · Milvus 集合 schema**(我的 call)
- 集合名 `knowledge`;主键 `id` INT64 **显式用 MySQL 自增 id**(对齐 DDL 注释,幂等 upsert 靠主键);vector 字段 FLOAT_VECTOR(1024),HNSW/COSINE;标量字段存 vectorization 文本与四类元数据(content_type/is_key_clause/section_path),`vectorize` 文本不入 Milvus 标量(以 Milvus 侧最简为准,溯源以 MySQL 为准)。
- 检索后拿命中 id 回 MySQL 取原文 answer——**MySQL 是权威源,Milvus 只当索引**。

**拍板 7 · 关键条款判定**(我的 call)
- 确定性规则:块内含「必须/禁止/不得/视为/不可」等强义务词即 `is_key_clause=1`;不引入 LLM 标注,规则可测。

**拍板 8 · 挖掘续跑语义**(builder check 产,我的 call)
- DDL 无批次台账且不新增表(以 DDL 原文为准):续跑妥协方案为 **(a) 可接受部分重抽**——某批中断时按来源重试,重抽产生的重复暂存行由下游去重阶段吸收(discarded),零正确性风险;代价:零产出批次重跑会重复花 LLM tokens,演示规模可忽略。`batch_no` 仍按批写入供追溯,不做"已完成批跳过"的强语义。

**拍板 9 · 抽取用模型**(builder check 产,我的 call)
- 挖知识抽取**沿用现有 chat 模型**(`get_llm()`,qwen3.8-max):不引入第二个模型配置;Prompt 输出严格 JSON 数组(见 §6.3),会话超长按末尾截断(保最近对话);解析失败的会话跳过并记日志,不中断整批。

**拍板 10 · 去重比较范围**(builder check 产,我的 call)
- 挖出的 QA 对只与 `content_type IN ('faq','qa')` 的库内知识互比;**policy/manual 类文档块永不作为去重靶子**(被比对可以,被丢弃不行——文档是权威源,挖出的改写问法撞上政策标题不该被吞)。文档重建(builder 重跑)按 id upsert,**豁免去重**。

**拍板 11 · registry 超时按工具可覆盖**(builder check 产,我的 call)
- 嵌入 API + Milvus 检索的 p95 可能超过 Ch02 的 5s 全局超时:registry 允许**按工具覆盖 timeout**(`query_faq` 15s),其余工具维持 5s;只读重试语义不变。这是对 Ch02 registry 的最小增量改动。

**拍板 12 · 旧 faq 表处置 = 迁移 + 保留(builder check 产,用户拍板)**
- `migrate_faq()` 把旧 `faq` 表全部行导入 `knowledge_chunks`(content_type='faq',source_id='legacy_faq:<id>',chunk=问答原文,questions=[question]);**旧 Faq 模型/seed/测试全部保留不删**——Ch02 产物不动,测试不回归。
- 迁移脚本幂等:按 `source_id='legacy_faq:<id>'` 已存在则跳过。

## 5. 架构 / 模块结构

```
app/knowledge/            # 新增:全部离线+在线知识能力
├─ models.py              # KnowledgeChunk / QaExtractionStaging(DDL 原文对齐)
├─ config.py              # MILVUS_URI/SILICONFLOW_KEY/EMBED_DIM/TOP_K/去重阈值 等 Settings 增量
├─ embedding.py           # SiliconFlow BGE-M3 客户端(批量,重试)
├─ chunking.py            # Markdown 结构感知切分(标题树/递归/句号重叠/表格表头复制)
├─ builder.py             # 文档→chunk→双写(MySQL pending→Milvus→回填 done);重跑补漏
├─ dig.py                 # 对话挖知识 CLI:分批拉会话→LLM抽QA→暂存→去重→入库→双写
└─ retriever.py           # 在线:问题→向量→Milvus Top-K→回 MySQL 取原文
app/tools/faq.py          # 改造:LIKE 实现 → retriever.semantic_search;签名/返回契约不变
docker/milvus/            # docker-compose.yml(milvus+etcd+minio)
data/knowledge/           # 知识文档(退货政策/商品FAQ/售后手册 md)
data/conversations/       # 演示对话样例 md
docs/kb/                  # 挖掘 Prompt 规格(抽QA指令、输出 JSON schema)
evals/retrieval_samples.json  # 检索评估集(含「邮费是多少」)
```

- `.env` 增量:`MILVUS_URI` / `SILICONFLOW_API_KEY` / `EMBED_MODEL=BAAI/bge-m3` / `EMBED_DIM=1024` / `KB_TOP_K=3` / `KB_DEDUPE_THRESHOLD=0.92`;不入库。

## 6. 关键设计

### 6.1 切分算法(chunking.py)
1. 按标题层级(`#`~`######`)切节,记 section_path(上级标题路径)与 content_type(faq/policy/manual 按文档名前缀约定)
2. 节内超长(> `KB_CHUNK_MAX_CHARS`,默认 500)→ 按段落递归二分;仍超长按句切
3. 相邻块重叠:取上一块尾部 ≤`KB_OVERLAP_CHARS`(默认 80)裁到**最近句号**(找不到句号则整句边界退化为段落边界)
4. 表格识别:Markdown 表格按行切,每块首行复制表头行+分隔行
5. 产出 chunk 三元组 + 元数据;prev/next 指针在入库时回填

### 6.2 双写幂等(builder.py)
```
for chunk in chunks:                      # 幂等:按 id upsert
    mysql: INSERT IGNORE / upsert, vectorize_status=pending
    milvus: upsert(id=mysql_id, vector=embed(三格拼文本), 标量...)
    mysql: UPDATE vector_id=milvus主键, vectorize_status=done
重跑 = 只捞 vectorize_status=pending 的行补 Milvus,done 的跳过
中断任意一步 → 重跑自动补齐(验收 2)
```

### 6.3 挖知识(dig.py)
```
分批:未处理会话(来自 messages 按 session 聚 + data/conversations 样例)每批 N=10
LLM 抽取:沿用 get_llm()(拍板 9),固定指令 Prompt + 严格 JSON 数组输出
  (question/answer 对);会话超长按末尾截断;单会话解析失败跳过记日志,不中断整批
→ 写 staging(extracted,batch_no 标注)
去重:全量 extracted 的 QA 对 embed → 按 §拍板 10 范围比相似度 → kept/discarded
kept → 组装 category(来源会话/文档标识)/questions(真实问法)/answer → 双写(同 6.2)
```

### 6.4 在线检索(retriever.py + tools/faq.py)
```
query_faq(keyword):                        # 签名不变
    vec = embed(keyword)
    hits = milvus.search(top_k=KB_TOP_K)   # COSINE
    rows  = mysql 按 id 取原文             # 权威源
    过滤相似度低于 KB_MIN_SCORE(默认 0.55) → 无命中返回 {"found": false} JSON(契约同 Ch02)
```
- ToolMessage 错误路径、超时/不重试策略沿用 Ch02 registry,不动。

## 7. 验证策略

- **pytest 可单测**:chunking(标题树/递归/句号重叠/表格表头,全部纯函数用样例 md)、双写幂等(SQLite + Milvus 桩,中断模拟:写 pending 后断言重跑只补 pending)、retriever(Milvus 桩)、faq 契约不变(入参出参与 Ch02 一致)
- **评估集替代 TDD**:检索评估 `evals/retrieval_samples.json`(换说法问句→期望命中;含「邮费是多少」→运费说明),跑真实链路统计命中率;挖掘抽取抽查人工复核
- **验收**:①「邮费是多少」召回运费说明并答对 ②中断建库任务重跑,pending 块补齐(演示时 kill 后重跑验证)

## 8. 交付

演示:`docker compose -f docker/milvus/... up -d` → 建表 DDL → `python -m app.knowledge.builder`(建库)→ `python -m app.knowledge.dig`(挖知识)→ `uvicorn` 问「邮费是多少」;测试结果与 dev-notes/ch03.md 路径。

## 9. 留给实现者的裁量(我的 call,评审可复核)

- 样例知识文档与演示对话的具体内容(需覆盖:运费说法、退货流程、关键条款句)
- chunk 参数微调(500/80 默认值可按效果调)
- Milvus index 参数(HNSW M/ef 具体值)
- dig 批大小与会话聚合 SQL 写法

## 10. 已知留白(记录不阻塞)

- dense 单路召回无兜底:阈值过滤后空结果的"抱歉"路径沿用 Ch02 兜底,混合检索留下一章
- messages 表挖出的对话含工具调用轨迹,挖掘 Prompt 只取问答语义,忽略 tool 帧
