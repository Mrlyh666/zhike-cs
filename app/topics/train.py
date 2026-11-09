"""Ch10 多标签主题分类器训练:RoBERTa-wwm-ext CPU 全参微调(离线,不进运行时)。

CLI: python -m app.topics.train --data data/ch10 --out data/ch10/model [--smoke]
  --data   split CSV 所在目录(train.csv/val.csv/test.csv,utf-8-sig,
           列:question,labels(JSON 数组字符串,如 '["尺码", "退换货"]'),split)
  --out    模型输出目录(tokenizer + 权重 + label_map.json)
  --smoke  冒烟:每 split 只取前 100 条、num_train_epochs=1(估时用)

训练产物 model/ 不入库(.gitignore 已含)。
"""
import argparse
import csv
import json
import os
import time
from datetime import datetime

import numpy as np
import torch
from sklearn.metrics import f1_score, precision_score, recall_score
from transformers import (
    AutoTokenizer,
    BertForSequenceClassification,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

from app.topics.taxonomy import LABELS

# 基础模型:本地目录优先(演示环境 huggingface.co 直连不通,模型用 curl 从镜像下到本地),
# 本地缺权重则回退 hub id(正常联网环境)。
_LOCAL_MODEL = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "ch10", "roberta-base")
)
MODEL_NAME = (
    _LOCAL_MODEL
    if os.path.isfile(os.path.join(_LOCAL_MODEL, "pytorch_model.bin"))
    else "hfl/chinese-roberta-wwm-ext"
)
SEQ_LEN = 64
# 多标签不平衡:正类先验仅 ~10%,sigmoid 输出校准到低概率区,0.5 阈值恒 0(F1 恒 0);
# 0.2 是多标签低阈值合理起点,训练后用 T4 在测试集校准。
THRESHOLD = 0.2


# ── 数据 ──────────────────────────────────────────────────────────────────────

def load_split(path: str) -> tuple[list[str], list[list[int]]]:
    """读 split CSV(utf-8-sig,列 question/labels/split)→ (question 列表, multi-hot 矩阵)。

    multi-hot 按 LABELS 顺序对齐(下标=标签映射);越界标签(不在 LABELS 内)过滤丢弃。
    """
    label_index = {label: i for i, label in enumerate(LABELS)}
    questions: list[str] = []
    multi_hot: list[list[int]] = []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            question = (row.get("question") or "").strip()
            if not question:
                continue
            raw_labels = (row.get("labels") or "[]").strip()
            try:
                labels = json.loads(raw_labels)
            except json.JSONDecodeError:
                labels = []
            if not isinstance(labels, list):
                labels = [labels]
            vec = [0] * len(LABELS)
            for label in labels:
                idx = label_index.get(label)
                if idx is not None:
                    vec[idx] = 1
            questions.append(question)
            multi_hot.append(vec)
    return questions, multi_hot


class TopicDataset(torch.utils.data.Dataset):
    """预编码的 torch Dataset:input_ids/attention_mask(long)+ labels(multi-hot float)。"""

    def __init__(self, encodings: dict[str, list[int]], labels: list[list[int]]):
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        item = {
            key: torch.tensor(self.encodings[key][idx], dtype=torch.long)
            for key in ("input_ids", "attention_mask")
        }
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.float)
        return item


# ── 指标 ──────────────────────────────────────────────────────────────────────

def compute_metrics(eval_pred) -> dict:
    """sigmoid 阈值 0.5 二值化 → micro/macro precision/recall/f1。

    "f1" 键为 micro-F1,供 metric_for_best_model 选用。
    """
    logits, labels = eval_pred
    probs = 1.0 / (1.0 + np.exp(-logits))
    preds = (probs >= THRESHOLD).astype(int)
    labels = np.asarray(labels, dtype=int)
    return {
        "precision": precision_score(labels, preds, average="micro", zero_division=0),
        "recall": recall_score(labels, preds, average="micro", zero_division=0),
        "f1": f1_score(labels, preds, average="micro", zero_division=0),
        "macro_precision": precision_score(labels, preds, average="macro", zero_division=0),
        "macro_recall": recall_score(labels, preds, average="macro", zero_division=0),
        "macro_f1": f1_score(labels, preds, average="macro", zero_division=0),
    }


# ── CLI 入口 ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Ch10 多标签主题分类器训练(RoBERTa-wwm-ext CPU 全参)")
    parser.add_argument("--data", type=str, default="data/ch10", help="split CSV 目录(默认 data/ch10)")
    parser.add_argument("--out", type=str, default="data/ch10/model", help="模型输出目录(默认 data/ch10/model)")
    parser.add_argument("--smoke", action="store_true", help="冒烟:每 split 前 100 条 + 1 epoch(估时用)")
    args = parser.parse_args()

    epochs = 1 if args.smoke else 5

    # 1. 读三份 split(test 集规模仅核对,正式评测见 T4 evaluate.py)
    train_qs, train_labs = load_split(os.path.join(args.data, "train.csv"))
    full_train_n = len(train_qs)
    val_qs, val_labs = load_split(os.path.join(args.data, "val.csv"))
    test_qs, test_labs = load_split(os.path.join(args.data, "test.csv"))
    smoke_train_n = len(train_qs)
    if args.smoke:
        train_qs, train_labs = train_qs[:100], train_labs[:100]
        val_qs, val_labs = val_qs[:100], val_labs[:100]
        test_qs, test_labs = test_qs[:100], test_labs[:100]
    print(
        f"[load] train={len(train_qs)}(全量 {full_train_n}) "
        f"val={len(val_qs)} test={len(test_qs)} smoke={args.smoke}"
    )

    # 2. tokenizer + 模型
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = BertForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=17,
        problem_type="multi_label_classification",
    )

    def encode(questions: list[str]) -> dict[str, list[int]]:
        return tokenizer(questions, max_length=SEQ_LEN, truncation=True, padding="max_length")

    train_ds = TopicDataset(encode(train_qs), train_labs)
    val_ds = TopicDataset(encode(val_qs), val_labs)

    # 3. 训练
    training_args = TrainingArguments(
        output_dir=args.out,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=epochs,
        dataloader_num_workers=0,
        logging_steps=10,
        save_total_limit=2,
        seed=42,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",  # 多标签不平衡下阈值化 F1 恒 0,eval_loss 降到最低即最优
        greater_is_better=False,  # loss 越小越好
        report_to="none",  # 本地 CPU 训练,不启用外部 tracker
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    t0 = time.time()
    trainer.train()
    elapsed = time.time() - t0
    print(f"[train] 完成,总耗时 {elapsed:.1f}s")

    if args.smoke and smoke_train_n > 0:
        per_epoch = elapsed / max(epochs, 1)
        est_seconds = per_epoch * (full_train_n / smoke_train_n) * 5
        print(
            f"[smoke] 单 epoch 耗时 {per_epoch:.1f}s;"
            f"全量 {full_train_n} 条 × 5 epoch 估算 {est_seconds / 3600:.2f} h(超 3 h 则减 epoch)"
        )

    # 4. 落盘:模型(最优权重)+ tokenizer + label_map.json
    os.makedirs(args.out, exist_ok=True)
    trainer.save_model(args.out)
    tokenizer.save_pretrained(args.out)
    with open(os.path.join(args.out, "label_map.json"), "w", encoding="utf-8") as f:
        json.dump({"labels": LABELS}, f, ensure_ascii=False, indent=2)
    print(f"[save] 模型落盘 {args.out}(label_map.json: {len(LABELS)} 类)")

    # 5. 训练日志:--out 同级 train_log.txt(epoch 指标 + 总耗时)
    log_path = os.path.join(os.path.dirname(os.path.abspath(args.out)), "train_log.txt")
    lines = [
        f"# Ch10 训练日志 {datetime.now().isoformat(timespec='seconds')}",
        f"smoke={args.smoke}",
        f"total_time_seconds={elapsed:.1f}",
        f"best_metric={trainer.state.best_metric}",
        f"best_model_checkpoint={trainer.state.best_model_checkpoint}",
    ]
    for entry in trainer.state.log_history:
        if "epoch" not in entry:
            continue
        keep = {
            k: (round(v, 4) if isinstance(v, float) else v)
            for k, v in entry.items()
            if k in ("loss", "learning_rate") or k.startswith("eval_")
        }
        keep["epoch"] = entry["epoch"]
        lines.append(str(keep))
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[log] 训练日志 {log_path}")
    for line in lines:
        print(line)


if __name__ == "__main__":
    main()
