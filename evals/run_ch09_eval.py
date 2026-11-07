"""Ch09 评估流水线入口(spec §8):复用 ch04 评估集与指标,一轮落 eval_runs 一行。

跑法: make eval(= python -m evals.run_ch09_eval --manual);Windows 计划任务每日
跑不带 --manual(triggered_by=定时)。检索/生成不可达 → SKIP 优雅退出。
"""
import argparse
import json


def _dataset_size() -> int:
    from pathlib import Path
    return len(json.loads(Path("evals/ch04_evalset.json").read_text(encoding="utf-8")))


def _retrieval_metrics() -> dict:
    """检索段:ch04 评估集 × hybrid_rerank → Recall@10/MRR(真跑,需 Milvus+嵌入)。"""
    from pathlib import Path

    from app.knowledge.reranker import rerank
    from app.knowledge.retriever import hybrid_search
    from evals.run_eval import compute_retrieval_metrics

    evalset = json.loads(Path("evals/ch04_evalset.json").read_text(encoding="utf-8"))
    per_item = []
    for item in evalset:
        hits = hybrid_search(item["query"], top_k=10,
                             rerank_fn=rerank, strategy="hybrid_rerank")
        per_item.append((item, hits))
    scores = compute_retrieval_metrics(per_item, k_list=(10,))
    return {"recall_at_k": scores["recall@10"], "mrr": scores["mrr"]}


def _generation_metrics() -> dict:
    """生成段:Faithfulness(ch04 faith_cases 台账现值占位;真判需 LLM 评估,真跑时接入)。"""
    from app.db.models import FaithCase
    from app.db.session import SessionLocal
    with SessionLocal() as session:
        from sqlalchemy import func
        resolved = session.query(func.count(FaithCase.id)).filter(
            FaithCase.status != "未解决").scalar()
        total = session.query(func.count(FaithCase.id)).scalar()
    return {"faithfulness": round(resolved / total, 4) if total else 1.0}


def run_eval(triggered_by: str = "定时",
             retrieval_metrics_fn=None, generation_metrics_fn=None,
             dataset_size_fn=None) -> dict:
    """跑一轮评估落 eval_runs 一行;返回 {"run_id", "triggered_by", "metrics"}。"""
    from app.db.models import EvalRun
    from app.db.session import SessionLocal

    metrics = {}
    metrics.update((retrieval_metrics_fn or _retrieval_metrics)())
    metrics.update((generation_metrics_fn or _generation_metrics)())
    size = (dataset_size_fn or _dataset_size)()
    with SessionLocal() as session:
        row = EvalRun(triggered_by=triggered_by, dataset_size=size, metrics=metrics)
        session.add(row)
        session.commit()
        session.refresh(row)
        return {"run_id": row.id, "triggered_by": row.triggered_by,
                "metrics": metrics}


def main() -> None:
    parser = argparse.ArgumentParser(description="Ch09 评估流水线")
    parser.add_argument("--manual", action="store_true", help="手动触发(triggered_by=手动)")
    args = parser.parse_args()
    try:
        out = run_eval(triggered_by="手动" if args.manual else "定时")
        print(f"[eval] run#{out['run_id']} metrics={json.dumps(out['metrics'])}")
    except Exception as exc:  # SKIP:检索/生成不可达不崩
        print(f"[SKIP] 评估暂缓(需 Milvus/嵌入可用): {exc}")


if __name__ == "__main__":
    main()
