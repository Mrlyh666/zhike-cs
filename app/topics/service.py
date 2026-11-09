"""Ch10 推理服务:加载 T3 产出的模型,旁路批量归类(fail-open)。

实时对话主链路不调本模块(纯旁路,spec §8);仅 /api/topics/classify-batch 触发。
模型目录缺失 / 加载异常 → None,调用方按"未训练"降级,对话与后台不受影响。
torch/transformers 在加载时延迟导入:未安装时 import 本模块不崩(测试环境可不装重依赖),
真正 get_classifier() 才按需加载并 fail-open。
"""
import json
import os

from app.topics.taxonomy import LABELS, SEQ_LEN, THRESHOLD

DEFAULT_MODEL_DIR = "data/ch10/model"


class Classifier:
    """多标签主题分类器:tokenizer + 权重 + label_map,seq_len 64 / 阈值 0.2(taxonomy.THRESHOLD)。"""

    def __init__(self, model_dir: str):
        import torch  # noqa: F841  (no_grad 在 predict 用)
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.model_dir = model_dir
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.eval()
        # 标签映射核验:训练时落的 label_map.json 应与 taxonomy.LABELS 顺序一致(下标=标签)
        with open(os.path.join(model_dir, "label_map.json"), "r", encoding="utf-8") as f:
            saved = json.load(f).get("labels", [])
        if saved != LABELS:
            raise ValueError(f"model {model_dir} label_map 与 taxonomy.LABELS 不一致,请重训")
        self.labels = LABELS
        self._torch = torch

    def predict(self, texts: list[str]) -> list[list[str]]:
        """批量推理 → 每句命中的标签列表;空预测兜底 ["其他"]。"""
        if not texts:
            return []
        torch = self._torch
        out: list[list[str]] = []
        for start in range(0, len(texts), 16):
            batch = texts[start : start + 16]
            enc = self.tokenizer(
                batch, max_length=SEQ_LEN, truncation=True, padding="max_length", return_tensors="pt"
            )
            with torch.no_grad():
                logits = self.model(**enc).logits
            probs = torch.sigmoid(logits).cpu().numpy()
            for row in probs:
                hit = [self.labels[i] for i, p in enumerate(row) if p >= THRESHOLD]
                out.append(hit or ["其他"])
        return out


_classifier: Classifier | None = None
_loaded: bool = False


def load_classifier(model_dir: str = DEFAULT_MODEL_DIR) -> Classifier | None:
    """加载分类器;目录缺失 / 加载异常 → None(fail-open)。"""
    if not os.path.isdir(model_dir):
        return None
    try:
        return Classifier(model_dir)
    except Exception:  # noqa: BLE001 —— 加载失败不崩,旁路降级
        return None


def get_classifier(model_dir: str = DEFAULT_MODEL_DIR) -> Classifier | None:
    """进程内单例:仅成功加载才缓存;失败(未训练/目录缺失)不缓存,下次请求重试。

    失败不缓存的原因:模型训练完成/目录还原后,下一个请求应自动恢复,
    不能因早期一次失败把 None 永久钉死在单例里(503 残留)。
    """
    global _classifier, _loaded
    if _loaded:
        return _classifier
    clf = load_classifier(model_dir)
    if clf is not None:
        _classifier = clf
        _loaded = True
    return clf


def reset_classifier() -> None:
    """测试辅助:清掉单例缓存(下次 get_classifier 重新加载)。"""
    global _classifier, _loaded
    _classifier = None
    _loaded = False
