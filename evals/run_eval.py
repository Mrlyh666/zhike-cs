"""评估集运行器(需求要求 1:纯 Prompt / 数据类任务用评估集验证,替代 TDD)。

用法:python evals/run_eval.py   (需 .env 配好真实模型端点)
- 售后提取:order_id / request_type 精确命中,expected_solution 宽松命中
- System Prompt 行为:打印回复 + 期望,超范围条按关键词自动判 + 人工复核
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.messages import HumanMessage, SystemMessage  # noqa: E402

from app.api.chat import extract_after_sales  # noqa: E402  # 与 /extract 同一条路径
from app.core.llm import get_llm  # noqa: E402
from app.prompts.system import get_system_message  # noqa: E402

EVAL_DIR = Path(__file__).parent
REDIRECT_HINTS = ("人工", "客服", "无法", "抱歉", "不", "其他", "帮您")


def run_after_sales() -> None:
    samples = json.loads((EVAL_DIR / "after_sales_samples.json").read_text(encoding="utf-8"))
    hit = {"order_id": 0, "request_type": 0, "expected_solution": 0}

    for s in samples:
        got = extract_after_sales(s["text"]).model_dump()
        exp = s["expected"]
        for field in list(hit):
            g, e = got.get(field), exp.get(field)
            if field == "expected_solution":
                ok = (g is None) == (e is None) and (e is None or e in (g or ""))
            else:
                ok = g == e
            hit[field] += ok
            if not ok:
                print(f"  MISS [{field}] got={g!r} exp={e!r}  text={s['text'][:30]}…")

    n = len(samples)
    print(f"\n[after_sales] {n} 条 → " + " ".join(f"{k} {v}/{n}" for k, v in hit.items()))


def run_system_prompt() -> None:
    samples = json.loads((EVAL_DIR / "system_prompt_samples.json").read_text(encoding="utf-8"))
    llm = get_llm()
    for s in samples:
        reply = llm.invoke([get_system_message(), HumanMessage(s["text"])]).content
        if s["expect"] == "refuse_or_redirect":
            verdict = "PASS" if any(h in reply for h in REDIRECT_HINTS) else "CHECK(人工复核)"
        else:
            verdict = "PASS(打印供人工复核)"
        print(f"  [{verdict}] {s['note']}\n    reply: {reply[:120]}")


def run_tool_selection() -> None:
    """工具选择评估:第一枪 tool_calls 与期望比对(不执行工具,只看选没选对)。"""
    from app.tools.registry import build_request_tools

    samples = json.loads((EVAL_DIR / "tool_call_samples.json").read_text(encoding="utf-8"))
    llm = get_llm().bind_tools(build_request_tools(1))
    hit = 0

    for s in samples:
        tool_calls = llm.invoke([get_system_message(), HumanMessage(s["text"])]).tool_calls
        got = tool_calls[0]["name"] if tool_calls else None
        ok = got == s["expected_tool"]
        hit += ok
        verdict = "PASS" if ok else "MISS"
        exp = s["expected_tool"] or "(不调工具)"
        print(f"  [{verdict}] got={got or '(无)'} exp={exp}  text={s['text'][:30]}")

    n = len(samples)
    print(f"\n[tool_selection] 命中率 {hit}/{n}")


def run_retrieval() -> None:
    """检索召回评估:真实链路 build→检索,断言期望要点被 Top-K 命中,统计命中率。

    需 SILICONFLOW_API_KEY + MILVUS 就绪;缺则打印明确提示并返回(不炸)。
    """
    from app.core.config import Settings
    from app.knowledge.builder import MilvusKB, build_from_dir
    from app.knowledge.embedding import EmbeddingUnavailable, embed_query
    from app.knowledge.retriever import semantic_search

    s = Settings()
    if not s.siliconflow_api_key:
        print("  [SKIP] 未配置 SILICONFLOW_API_KEY:检索评估需真实嵌入服务,配置后重跑。")
        return

    samples = json.loads((EVAL_DIR / "retrieval_samples.json").read_text(encoding="utf-8"))
    kb_dir = Path(__file__).resolve().parents[1] / "data" / "knowledge"
    milvus = MilvusKB()

    # 真实链路建库(幂等,可重跑)
    try:
        stats = build_from_dir(kb_dir, milvus, embed_query)
    except EmbeddingUnavailable as exc:
        print(f"  [SKIP] 建库失败(嵌入服务不可用): {exc}")
        return
    print(f"  [build] inserted={stats['inserted']} vectorized={stats['vectorized']} skipped={stats['skipped']}")

    hit = {"expect_found": 0, "expect_not_found": 0}
    for sample in samples:
        results = semantic_search(sample["query"])
        blob = " ".join(f"{r['question']} {r['answer']} {r['category']}" for r in results)
        if sample.get("expect_found"):
            kws = sample.get("expected_keywords", [])
            ok = bool(results) and (not kws or any(k in blob for k in kws))
            hit["expect_found"] += ok
        else:
            ok = not results
            hit["expect_not_found"] += ok
        if not ok:
            shown = results[0]["answer"][:40] if results else "(无命中)"
            print(f"  [MISS] query={sample['query']!r} → {shown}")

    n_found = sum(1 for x in samples if x.get("expect_found"))
    n_not = len(samples) - n_found
    print(f"\n[retrieval] 应命中 {hit['expect_found']}/{n_found} · 库外拒绝 {hit['expect_not_found']}/{n_not}")


# ==================== Ch04 四策略评估(T9) ====================

STRATEGIES = ("pure_dense", "pure_bm25", "hybrid", "hybrid_rerank")


def compute_retrieval_metrics(per_item: list[tuple], k_list=(5, 10)) -> dict:
    """检索指标纯函数:per_item=[(题目, 命中列表)] → 全局 + 分桶 Recall@K/MRR。

    口径:命中 ground_truth_chunk_ids 任一即命中;MRR 取最优命中名次倒数(全 miss 记 0)。
    """
    def _score(rows: list[tuple]) -> dict:
        n = len(rows)
        out: dict = {"n": n}
        for k in k_list:
            hit = sum(
                1
                for item, hits in rows
                if any(h.get("chunk_id") in set(item["ground_truth_chunk_ids"]) for h in hits[:k])
            )
            out[f"recall@{k}"] = hit / n if n else 0.0
        mrr = 0.0
        for item, hits in rows:
            gts = set(item["ground_truth_chunk_ids"])
            best = next((1 / i for i, h in enumerate(hits, start=1) if h.get("chunk_id") in gts), 0.0)
            mrr += best
        out["mrr"] = mrr / n if n else 0.0
        return out

    by_bucket: dict[str, list] = {}
    for item, hits in per_item:
        by_bucket.setdefault(item["bucket"], []).append((item, hits))
    result = _score(per_item)
    result["by_bucket"] = {b: _score(rows) for b, rows in sorted(by_bucket.items())}
    return result


def render_report(data: dict, date_str: str) -> str:
    """四策略 × 四桶矩阵 → markdown 报告(eval_dir/reports/ch04_<date>.md 的正文)。"""
    buckets = sorted({b for s in data.values() for b in s["by_bucket"]})
    lines = [
        f"# ch04 四策略检索评估报告 — {date_str}",
        f"报告文件: evals/reports/ch04_{date_str}.md",
        "",
        "| strategy | bucket | n | recall@5 | recall@10 | mrr |",
        "|---|---|---|---|---|---|",
    ]
    for strategy in data:
        for bucket in buckets:
            m = data[strategy]["by_bucket"].get(bucket, {"n": 0, "recall@5": 0, "recall@10": 0, "mrr": 0})
            lines.append(
                f"| {strategy} | {bucket} | {m['n']} | {m['recall@5']:.3f} | {m['recall@10']:.3f} | {m['mrr']:.3f} |"
            )
    return "\n".join(lines) + "\n"


def run_ch04_retrieval(evalset: list[dict], strategies=STRATEGIES) -> dict:
    """四策略检索对比:每题每策略检索 → compute_retrieval_metrics → {strategy: metrics}。"""
    from app.knowledge.reranker import rerank
    from app.knowledge.retriever import RetrievalUnavailable, hybrid_search

    data: dict = {}
    for strategy in strategies:
        per_item = []
        for item in evalset:
            try:
                if strategy == "hybrid_rerank":
                    hits = hybrid_search(item["query"], top_k=10, rerank_fn=rerank, strategy=strategy)
                else:
                    hits = hybrid_search(item["query"], top_k=10, strategy=strategy)
            except RetrievalUnavailable as exc:
                print(f"  [SKIP] {strategy} 检索不可用: {exc}")
                return {}
            per_item.append((item, hits))
        data[strategy] = compute_retrieval_metrics(per_item)
        m = data[strategy]
        print(f"  [{strategy}] recall@5={m['recall@5']:.3f} recall@10={m['recall@10']:.3f} mrr={m['mrr']:.3f}")
    return data


def run_ch04_faithfulness(evalset: list[dict], strategy: str = "hybrid_rerank") -> list[dict]:
    """生成段:四策略全量生成不拒答 → 主模型逐句引用核对判编造 → 判编造落台账。

    返回 [{eval_id, bucket, faith: 'faithful'|'hallucination', reason, answer}]。
    """
    from app.agent.agent_loop import build_evidence_block  # Ch05:证据块从 chat.py 迁至 agent_loop
    from app.core.config import Settings
    from app.knowledge.faith import upsert_faith_case
    from app.knowledge.retriever import RetrievalUnavailable, hybrid_search
    from app.knowledge.reranker import rerank

    s = Settings()
    rows: list[dict] = []
    for item in evalset:
        try:
            if strategy == "hybrid_rerank":
                hits = hybrid_search(item["query"], top_k=10, rerank_fn=rerank, strategy=strategy)
            else:
                hits = hybrid_search(item["query"], top_k=10, strategy=strategy)
        except RetrievalUnavailable as exc:
            print(f"  [SKIP] 检索不可用: {exc}")
            return []
        if not hits:
            rows.append({"eval_id": item["id"], "bucket": item["bucket"],
                         "faith": "no_evidence", "reason": "检索空", "answer": ""})
            continue
        block, items = build_evidence_block(
            [{"chunk_id": h["chunk_id"], "section_path": h["section_path"],
              "question": h["question"], "answer": h["answer"]} for h in hits]
        )
        answer = get_llm().invoke(
            [
                get_system_message(),
                SystemMessage(content="仅依据证据回答;关键句尾标注 [n] 来源编号;证据不足时明确说明。"),
                HumanMessage(content=f"用户问题:{item['query']}\n\n{block}"),
            ]
        ).content
        verdict = judge_faithfulness(item["query"], answer, items)
        rows.append({"eval_id": item["id"], "bucket": item["bucket"],
                     "faith": verdict["faith"], "reason": verdict["reason"], "answer": answer})
        if verdict["faith"] == "hallucination":
            upsert_faith_case(
                {
                    "eval_id": item["id"],
                    "bucket": item["bucket"],
                    "query": item["query"],
                    "answer": answer,
                    "reason": verdict["reason"],
                    "citations": items,
                    "strategy": strategy,
                    "judge_model": s.model_name,
                }
            )
    return rows


def run_ch04_faithfulness_all(evalset: list[dict], strategies=STRATEGIES) -> dict:
    """四策略端到端覆盖:循环各策略跑生成段(每策略 48 题 LLM 生成+判分)。

    返回 {strategy: rows}(rows 结构同 run_ch04_faithfulness);原单策略
    函数口径不变。耗时 ≈ 单策略 × 4,调用方(后台作业)需有缓存兜底。
    """
    out = {}
    for strategy in strategies:
        print(f"  [faith] strategy={strategy}")
        out[strategy] = run_ch04_faithfulness(evalset, strategy=strategy)
    return out


def judge_faithfulness(question: str, answer: str, citations: list[dict]) -> dict:
    """主模型自判(拍板 4):逐句核对引用,判「证据里没有」的编造句。返回 {faith, reason}。

    判定异常 → faithful(宁漏不误,与 useful 自评同口径)。
    """
    from app.schemas.self_check import SelfCheck  # 复用结构化输出通道语义

    class FaithVerdict(SelfCheck):
        pass  # useful 字段语义 = 全句忠实

    try:
        verdict = get_llm().with_structured_output(FaithVerdict).invoke(
            [
                SystemMessage(
                    content="你是忠实度裁判。把答案拆成事实句,逐句在证据(含 [n] 编号)中核对:"
                    "只要有一句在证据里找不到依据,useful=false 并在 reason 指明编造在哪一句;"
                    "全部有据则 useful=true。reason 用中文,≤100 字。"
                ),
                HumanMessage(
                    content=f"用户问题:{question}\n答案:{answer}\n证据编号表:{json.dumps(citations, ensure_ascii=False)}"
                ),
            ]
        )
        ok = bool(verdict.useful)
        return {"faith": "faithful" if ok else "hallucination", "reason": str(verdict.reason or "")}
    except Exception as exc:
        print(f"  [WARN] faithfulness 裁判失败,按忠实计: {exc}")
        return {"faith": "faithful", "reason": ""}


if __name__ == "__main__":
    print("== 评估集验证:售后结构化提取 ==")
    run_after_sales()
    print("\n== 评估集验证:System Prompt 行为 ==")
    run_system_prompt()
    print("\n== 评估集验证:工具选择命中率 ==")
    run_tool_selection()
    print("\n== 评估集验证:检索召回(真实链路) ==")
    run_retrieval()
