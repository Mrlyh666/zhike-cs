"""四策略检索评估纯函数测试:Recall@K/MRR 计分与报告矩阵渲染(sqlite/桩,不出网)。"""
from evals.run_eval import compute_retrieval_metrics, render_report  # noqa: E402


def _mk(eval_id, bucket, gt):
    return {"id": eval_id, "bucket": bucket, "query": f"q-{eval_id}",
            "ground_truth_chunk_ids": gt, "difficulty": "易"}


def test_compute_retrieval_metrics_recall_and_mrr():
    # A01: 第2名命中;A02: 第6名命中(Recall@5 不中 @10 中);A03: 全 miss
    hits_a01 = [{"chunk_id": 11}, {"chunk_id": 12}]          # gt={12} → rank2
    hits_a02 = [{"chunk_id": 1}, {"chunk_id": 2}, {"chunk_id": 3},
                {"chunk_id": 4}, {"chunk_id": 5}, {"chunk_id": 22}]  # gt={22} → rank6
    hits_a03 = [{"chunk_id": 99}]
    per_item = [
        (_mk("A01", "A_policy", [12]), hits_a01),
        (_mk("A02", "A_policy", [22]), hits_a02),
        (_mk("A03", "A_policy", [33]), hits_a03),
    ]
    m = compute_retrieval_metrics(per_item)
    assert m["n"] == 3
    assert abs(m["recall@5"] - 1 / 3) < 1e-9   # A01 中,A02 前5不中,A03 miss
    assert abs(m["recall@10"] - 2 / 3) < 1e-9  # A01+A02
    assert abs(m["mrr"] - (1 / 2 + 1 / 6) / 3) < 1e-9


def test_compute_retrieval_metrics_grouped_by_bucket():
    per_item = [
        (_mk("A01", "A_policy", [12]), [{"chunk_id": 12}]),
        (_mk("B01", "B_model", [1]), []),
    ]
    m = compute_retrieval_metrics(per_item)
    assert m["by_bucket"]["A_policy"]["n"] == 1
    assert m["by_bucket"]["A_policy"]["recall@5"] == 1.0
    assert m["by_bucket"]["B_model"]["recall@5"] == 0.0


def test_report_renders_strategy_bucket_matrix():
    data = {
        "pure_dense": {
            "by_bucket": {
                "A_policy": {"n": 12, "recall@5": 0.5, "recall@10": 0.75, "mrr": 0.4},
                "B_model": {"n": 12, "recall@5": 0.2, "recall@10": 0.3, "mrr": 0.1},
            }
        },
        "hybrid_rerank": {
            "by_bucket": {
                "A_policy": {"n": 12, "recall@5": 0.9, "recall@10": 1.0, "mrr": 0.8},
                "B_model": {"n": 12, "recall@5": 0.8, "recall@10": 0.9, "mrr": 0.7},
            }
        },
    }
    text = render_report(data, date_str="20260101")
    assert "ch04_20260101" in text
    for strategy in ("pure_dense", "hybrid_rerank"):
        assert strategy in text
    for bucket in ("A_policy", "B_model"):
        assert bucket in text
    assert "| strategy | bucket | n | recall@5 | recall@10 | mrr |" in text  # 矩阵表头
    assert text.index("pure_dense") < text.index("hybrid_rerank")  # 策略序稳定
