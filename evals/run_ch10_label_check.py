"""Ch10 预标样例验证(spec §6:标注样例验证代替 TDD 的评估步)。

跑法: python -m evals.run_ch10_label_check (真跑 LLM,烧 API 额度)
读 evals/ch10_label_samples.json 的 20 条人工定标样例,逐条调 prelabel,
输出逐条对比与总准确率(预测集与定标集完全一致才算对)。
准确率 ≥ 0.8 才过:exit 0 当且仅当 acc >= 0.8,否则 1(不过则改 Prompt 重跑)。
"""
import json
import sys
from pathlib import Path

SAMPLES_PATH = Path(__file__).parent / "ch10_label_samples.json"
MIN_ACCURACY = 0.8


def main() -> int:
    from app.topics.labeling import prelabel

    samples = json.loads(SAMPLES_PATH.read_text(encoding="utf-8"))
    print(f"预标样例验证: 共 {len(samples)} 条 (阈值 {MIN_ACCURACY})\n")

    preds = prelabel([s["text"] for s in samples])  # 真跑

    correct = 0
    for sample, pred in zip(samples, preds):
        gold = set(sample["labels"])
        hit = set(pred) == gold
        correct += int(hit)
        print(f"{'OK ' if hit else 'XX '} gold={sample['labels']}  pred={pred}")
        print(f"    {sample['text']}")

    acc = correct / len(samples)
    verdict = "通过" if acc >= MIN_ACCURACY else "不通过(改 Prompt 重跑)"
    print(f"\n准确率: {correct}/{len(samples)} = {acc:.2f}  → {verdict}")
    return 0 if acc >= MIN_ACCURACY else 1


if __name__ == "__main__":
    sys.exit(main())
