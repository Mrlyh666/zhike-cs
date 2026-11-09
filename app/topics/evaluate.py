"""Ch10 多标签主题分类器评测(T4):加载 T3 产出的模型,test 集推理,产出 eval_report.json(不重训)。

CLI: python -m app.topics.evaluate --model data/ch10/model --test data/ch10/test.csv [--threshold 0.5]
  --model     模型目录(tokenizer + 权重 + label_map.json,T3 train.py 产出)
  --test      测试集 CSV(utf-8-sig,列 question/labels/split,labels 为 JSON 数组字符串)
  --threshold sigmoid 逐类二值化阈值(默认 0.5,与 train.py THRESHOLD 同口径)

产出:与 --model 同级的 eval_report.json(data/ch10/model → data/ch10/eval_report.json):
17 类逐类 P/R/F1、micro/macro、17×17 逐类误判矩阵(多标签阈值化口径,note 注明)。
对应验收标准 1(spec §9):测试集各类目 F1 和混淆矩阵报告能跑出来。
"""
import argparse
import json
import os
import time
from datetime import datetime

import numpy as np
import torch
from sklearn.metrics import (
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app.topics.taxonomy import LABELS
from app.topics.train import SEQ_LEN, THRESHOLD, load_split

BATCH_SIZE = 16  # CPU 推理批(test 集几十条量级)

CONFUSION_NOTE = (
    "多标签分类无严格混淆矩阵(单样本可命中多个标签)。"
    "口径:对每个真实标签 l,按“真实标签含 l 的样本”以样本×标签粒度聚合,"
    "统计这些样本预测标签集合中各标签出现的次数;"
    "matrix[i][j] = 真实标签含 labels[i] 且预测标签含 labels[j] 的样本数。"
    "多标签样本同时计入对应多格,故非对角元素为逐类共现/误判次数,"
    "不是“判错样本数”(同一样本可同时贡献多行多列)。"
)


# ── 推理 ──────────────────────────────────────────────────────────────────────

def run_inference(model_dir: str, questions: list[str]) -> np.ndarray:
    """加载模型(不重训),分批推理输出 sigmoid 概率矩阵 (N, 17)。

    阈值化在 main 完成;保留概率矩阵便于后续调阈值。
    """
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval()
    parts: list[np.ndarray] = []
    for start in range(0, len(questions), BATCH_SIZE):
        batch = questions[start : start + BATCH_SIZE]
        enc = tokenizer(
            batch, max_length=SEQ_LEN, truncation=True, padding="max_length", return_tensors="pt"
        )
        with torch.no_grad():
            logits = model(**enc).logits
        parts.append(1.0 / (1.0 + np.exp(-logits.cpu().numpy())))
    return np.concatenate(parts, axis=0)


# ── 指标 ──────────────────────────────────────────────────────────────────────

def build_report(y_true: np.ndarray, y_pred: np.ndarray, threshold: float) -> dict:
    """已二值化预测 → 逐类 P/R/F1 + micro/macro + 17×17 逐类误判矩阵。"""
    label_ids = list(range(len(LABELS)))
    p_arr, r_arr, f_arr, s_arr = precision_recall_fscore_support(
        y_true, y_pred, labels=label_ids, zero_division=0
    )
    per_label = [
        {
            "label": LABELS[i],
            "precision": round(float(p_arr[i]), 4),
            "recall": round(float(r_arr[i]), 4),
            "f1": round(float(f_arr[i]), 4),
            "support": int(s_arr[i]),
        }
        for i in label_ids
    ]
    micro = {
        "precision": round(float(precision_score(y_true, y_pred, average="micro", zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, average="micro", zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, average="micro", zero_division=0)), 4),
    }
    macro = {
        "precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
    }
    # 逐类误判矩阵(样本×标签聚合):行=真实标签,列=预测标签
    confusion = (y_true.T @ y_pred).tolist()
    return {
        "threshold": threshold,
        "num_samples": int(y_true.shape[0]),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "labels": LABELS,
        "per_label": per_label,
        "micro": micro,
        "macro": macro,
        "confusion_17x17": {"note": CONFUSION_NOTE, "matrix": confusion},
    }


# ── 输出 ──────────────────────────────────────────────────────────────────────

def _pad_cjk(text: str, width: int) -> str:
    """左对齐填充:CJK 全角按 2 列宽,保证中文标签表对齐。"""
    disp = sum(2 if ord(ch) > 0x2E7F else 1 for ch in text)
    return text + " " * max(width - disp, 0)


def print_summary(report: dict) -> None:
    """控制台打印按类 P/R/F1 摘要表(含 micro/macro 汇总行)。"""
    print(_pad_cjk("label", 12) + f"{'precision':>10}  {'recall':>8}  {'f1':>8}  {'support':>8}")
    for item in report["per_label"]:
        print(
            _pad_cjk(item["label"], 12)
            + f"{item['precision']:>10.4f}  {item['recall']:>8.4f}  "
            + f"{item['f1']:>8.4f}  {item['support']:>8d}"
        )
    for name in ("micro", "macro"):
        m = report[name]
        print(_pad_cjk(name, 12) + f"{m['precision']:>10.4f}  {m['recall']:>8.4f}  {m['f1']:>8.4f}")


# ── CLI 入口 ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Ch10 多标签主题分类器评测(test 集逐类 P/R/F1 + 17×17 逐类误判矩阵,产出 eval_report.json)"
    )
    parser.add_argument("--model", type=str, default="data/ch10/model", help="模型目录(默认 data/ch10/model)")
    parser.add_argument("--test", type=str, default="data/ch10/test.csv", help="测试集 CSV(默认 data/ch10/test.csv)")
    parser.add_argument("--threshold", type=float, default=THRESHOLD, help="sigmoid 逐类二值化阈值(默认 0.5)")
    args = parser.parse_args()

    model_dir = args.model
    if not os.path.isdir(model_dir):
        raise SystemExit(
            f"模型目录不存在:{model_dir}(先跑 python -m app.topics.train --out {model_dir} 产出模型)"
        )

    # 标签映射核验:训练时落的 label_map.json 应与当前 LABELS 顺序一致(下标=标签)
    label_map_path = os.path.join(model_dir, "label_map.json")
    if os.path.isfile(label_map_path):
        with open(label_map_path, "r", encoding="utf-8") as f:
            saved_labels = json.load(f).get("labels", [])
        if saved_labels != LABELS:
            raise SystemExit("模型目录 label_map.json 与 taxonomy.LABELS 不一致,请重训或先核对类目表。")

    questions, multi_hot = load_split(args.test)
    if not questions:
        raise SystemExit(f"测试集无有效样本:{args.test}")
    y_true = np.asarray(multi_hot, dtype=int)
    print(f"[load] test={len(questions)} 条 model={model_dir} threshold={args.threshold}")

    t0 = time.time()
    probs = run_inference(model_dir, questions)
    if probs.shape[1] != len(LABELS):
        raise SystemExit(
            f"模型输出维度 {probs.shape[1]} != {len(LABELS)} 类,请重训(num_labels 与类目表不一致)"
        )
    y_pred = (probs >= args.threshold).astype(int)
    print(f"[infer] {len(questions)} 条 × {len(LABELS)} 类,耗时 {time.time() - t0:.1f}s")

    report = build_report(y_true, y_pred, args.threshold)

    # 报告落 --model 同级(data/ch10/model → data/ch10/eval_report.json,与 train_log.txt 同口径)
    report_path = os.path.join(os.path.dirname(os.path.abspath(model_dir)), "eval_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"[report] {report_path}")
    print_summary(report)


if __name__ == "__main__":
    main()
