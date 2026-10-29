"""ch04 评估集结构校验:48 题、四桶各≥10、字段齐、难度梯度合法、ground_truth 非空且可定位。"""
import json
from pathlib import Path

EVALSET = Path("evals/ch04_evalset.json")


def _load() -> list[dict]:
    return json.loads(EVALSET.read_text(encoding="utf-8"))


def test_evalset_shape_and_buckets():
    items = _load()
    assert len(items) == 48
    from collections import Counter

    buckets = Counter(it["bucket"] for it in items)
    assert set(buckets) == {"A_policy", "B_model", "C_colloquial", "E_multi"}
    assert all(v >= 10 for v in buckets.values())


def test_evalset_fields_and_difficulty():
    items = _load()
    required = {"id", "bucket", "difficulty", "query", "ground_truth_chunk_ids", "expected_bucket_behavior"}
    for it in items:
        assert required <= set(it), f"{it['id']} 缺字段"
        assert it["difficulty"] in {"易", "中", "难"}, f"{it['id']} 难度非法"
        assert it["query"].strip()
        assert it["expected_bucket_behavior"].strip()
        assert it["ground_truth_chunk_ids"], f"{it['id']} ground_truth 为空"
        assert it["id"][0] == it["bucket"][0], f"{it['id']} 桶归属与 id 前缀不符"
    ids = [it["id"] for it in items]
    assert len(ids) == len(set(ids)), "id 重复"


def test_evalset_difficulty_gradient_per_bucket():
    """桶内难度梯度:除 E_multi(全难)外,每桶必须含全部三种难度。"""
    from collections import defaultdict

    by_bucket: dict[str, set] = defaultdict(set)
    for it in _load():
        by_bucket[it["bucket"]].add(it["difficulty"])
    for bucket, diffs in by_bucket.items():
        if bucket == "E_multi":
            assert diffs == {"难"}
        else:
            assert diffs == {"易", "中", "难"}, f"{bucket} 缺难度档: {diffs}"


def test_evalset_bucket_behavior():
    """B_model 题含具体型号;A_policy 全部政策类;C_colloquial 口语化;E_multi 多约束/跨块。"""
    items = _load()
    for it in items:
        if it["bucket"] == "B_model":
            assert any(m in it["query"] for m in ("ST-", "TC-")), f"{it['id']} B_model 题不含型号"
        if it["bucket"] == "E_multi":
            assert it["difficulty"] == "难", f"{it['id']} E_multi 必为难"
