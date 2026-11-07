"""Ch09 T2: evidence_confidence 阈值校准脚本(spec §6;禁止拍脑袋)。

对 ch04 评估集每条跑 hybrid_rerank 检索 → 算 evidence_confidence →
按 ground_truth 命中/未命中分两组看分布 → 给出建议阈值与误杀率。
结论由本脚本打印,人工誊进 dev-notes 与 config(过程留痕)。

跑法: python -m evals.calibrate_gate
依赖: Milvus + 嵌入可用(.env);不可达则优雅退出提示。
"""
import json
import statistics
from pathlib import Path

EVALSET = Path("evals/ch04_evalset.json")


def main() -> None:
    from app.agent.nodes import compute_evidence_confidence
    from app.core.config import settings
    from app.knowledge.reranker import rerank
    from app.knowledge.retriever import RetrievalUnavailable, hybrid_search

    evalset = json.loads(EVALSET.read_text(encoding="utf-8"))
    hit_confs: list[float] = []
    miss_confs: list[float] = []

    try:
        for item in evalset:
            hits = hybrid_search(item["query"], top_k=10,
                                 rerank_fn=rerank, strategy="hybrid_rerank")
            conf = compute_evidence_confidence(hits)
            gt = set(item.get("ground_truth_chunk_ids") or [])
            hit_ids = {h.get("chunk_id") for h in hits}
            (hit_confs if gt & hit_ids else miss_confs).append(conf)
    except RetrievalUnavailable as exc:
        print(f"[SKIP] 检索不可用,校准暂缓(需 Milvus+嵌入可用): {exc}")
        return

    def _dist(name: str, vals: list[float]) -> None:
        if not vals:
            print(f"  [{name}] 无样本")
            return
        vals = sorted(vals)
        p95 = vals[max(0, int(len(vals) * 0.95) - 1)]
        print(f"  [{name}] n={len(vals)} min={vals[0]:.3f} "
              f"median={statistics.median(vals):.3f} max={vals[-1]:.3f} p95={p95:.3f}")

    print(f"kb_min_score={settings.kb_min_score};权重占位 0.5/0.3/0.2(见 nodes.compute_evidence_confidence)")
    _dist("命中组(应放行)", hit_confs)
    _dist("未命中组(应拦截)", miss_confs)

    if miss_confs:
        suggest = sorted(miss_confs)[max(0, int(len(miss_confs) * 0.95) - 1)]
        kill = sum(1 for c in hit_confs if c < suggest)
        kill_rate = kill / len(hit_confs) if hit_confs else 0.0
        print(f"\n建议阈值 = 未命中组 p95 = {suggest:.3f}(拦截 95% 未命中)")
        print(f"对应命中组误杀率 = {kill_rate:.3f}({kill}/{len(hit_confs)})")
        print("→ 誊进 dev-notes 后写入 config.evidence_confidence_threshold")


if __name__ == "__main__":
    main()
