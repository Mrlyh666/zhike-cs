"""独立跑一次 RAG 评估(不经过服务进程,抗进程退出中断)。

直接调 _run_rag_eval: 四策略检索 + 四策略生成段判编造 → 落 JSON 产物。
输出进度行便于跟踪;跑完打印摘要。
"""
import json
import sys
from pathlib import Path

# 直接跑脚本时项目根不在 sys.path,补上以导入 app 包
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    from app.api.rag_eval_api import _run_rag_eval

    print("[start] 评估开始", flush=True)
    try:
        data = _run_rag_eval()
    except Exception as exc:  # noqa: BLE001
        print(f"[fail] 评估异常: {exc}", flush=True)
        sys.exit(1)
    fbs = data.get("faith_by_strategy") or {}
    print("[done] 评估完成,产物已落盘", flush=True)
    for s in ("pure_dense", "pure_bm25", "hybrid", "hybrid_rerank"):
        m = fbs.get(s)
        if m:
            print(f"[summary] {s}: faithful {m['faithful']}/{m['total']} "
                  f"hallucination {m['hallucination']} no_evidence {m['no_evidence']}", flush=True)
    print(f"[summary] retrieval strategies: {len(data.get('retrieval') or {})}", flush=True)
    print("[path]", Path("evals/reports") / "ch04_<latest>.json", flush=True)


if __name__ == "__main__":
    main()
