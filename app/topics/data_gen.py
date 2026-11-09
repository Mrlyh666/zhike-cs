"""Ch10 数据管线:清洗 → 造数据 → 分层拆分 → 增强。

CLI: python -m app.topics.data_gen --per-class N --out PATH [--classes 退换货,物流,运费]
"""
import argparse
import asyncio
import csv
import json
import os
import random
import re

from app.core.llm import get_llm
from app.topics.taxonomy import BOUNDARY_RULES, LABELS, TAXONOMY

# ── 清洗 ──────────────────────────────────────────────────────────────────────

_PHONE_RE = re.compile(r"1[3-9]\d{9}")
_ORDER_RE = re.compile(r"(?:订单号|单号|订单)[:：]?\s*[A-Za-z0-9]{8,}")


def clean(text: str) -> str:
    """脱敏:手机号 138****5678、订单号打码 ***;去首尾空白。"""
    text = _PHONE_RE.sub(lambda m: m.group()[:3] + "****" + m.group()[-4:], text)
    text = _ORDER_RE.sub("***", text)
    return text.strip()


# ── 造数据 Prompt ─────────────────────────────────────────────────────────────

def _build_prompt(label: str, n: int) -> str:
    entry = next(t for t in TAXONOMY if t["label"] == label)
    taxonomy_text = "\n".join(
        f"- {t['label']}: {t['boundary']}" for t in TAXONOMY
    )
    few_shot = (
        f'  {{"question": "我买的衣服太大了,能换小一号吗?", "true_labels": ["尺码", "退换货"]}},\n'
        f'  {{"question": "快递三天了还没到,帮我看看怎么回事", "true_labels": ["物流"]}},\n'
        f'  {{"question": "这件大衣怎么申请保修,买了一个月就开线了", "true_labels": ["质量问题", "保修维修"]}}'
    )
    return (
        f"你是电商客服问题模拟器。请为「{label}」类目一次性生成 {n} 条模拟用户问题(尽量不同)。\n\n"
        f"## 术语表(17 类,顺序即标签映射)\n{taxonomy_text}\n\n"
        f"## 近邻边界规则\n{BOUNDARY_RULES}\n\n"
        f"## 当前类目「{label}」\n{entry['description']}\n\n"
        f"## 要求\n"
        f"1. 主标签必须是「{label}」,但涉及多诉求时可加其他标签(如买大了想退 → 尺码+退换货);字面提到几个诉求打几个标签,一个不多一个不少,不要推测用户未表达的诉求\n"
        f"2. 口语化、自然,像真实用户;长度 10~40 字\n"
        f"3. 不要编造具体金额/订单号/手机号\n"
        f"4. 只输出 JSON 数组(不要 markdown 代码块,不要任何额外文字),共 {n} 个元素,每个元素:\n"
        f"   {{\"question\": \"...\", \"true_labels\": [\"{label}\", ...]}}\n\n"
        f"## 示例(结构参照,内容勿抄)\n[\n{few_shot}\n]"
    )


def _parse_llm_response(content: str, target_label: str) -> list[dict]:
    """解析 LLM 返回的 JSON 数组;过滤越界标签;失败返回空列表。"""
    content = content.strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*", "", content)
        content = re.sub(r"\s*```$", "", content)
    try:
        items = json.loads(content)
    except json.JSONDecodeError:
        return []

    valid = set(LABELS)
    results = []
    for item in items:
        if not isinstance(item, dict) or "question" not in item:
            continue
        q = str(item["question"]).strip()
        if not q:
            continue
        labels = item.get("true_labels", [target_label])
        if not isinstance(labels, list):
            labels = [labels]
        # 越界标签过滤
        labels = [l for l in labels if l in valid]
        if not labels:
            continue
        # 主标签必须在
        if target_label not in labels:
            labels.insert(0, target_label)
        results.append({"question": q, "source": "generated", "true_labels": labels})
    return results


def _gen_serial_one(llm, label: str, n: int) -> list[dict]:
    """串行单元:一次 prompt 出 n 条,同步 invoke + 失败重试一次。

    用同步 llm.invoke(非 ainvoke):走 requests 同步阻塞,无 asyncio.wait_for
    超时取消时底层 httpx 连接不响应 cancel 卡死整个 event loop 的问题(这是
    ainvoke 批量造数据反复挂起的根因)。requests 默认 60s 超时保护。
    """
    prompt = _build_prompt(label, n)
    for _ in range(2):
        try:
            resp = llm.invoke(prompt)
            content = resp.content if hasattr(resp, "content") else str(resp)
            parsed = _parse_llm_response(content, label)
            if parsed:
                return parsed[:n]
        except Exception:  # noqa: BLE001 —— 单批超时/失败跳过,不影响其他批
            continue
    return []


def generate_questions(per_class: int = 40, classes: list[str] | None = None) -> list[dict]:
    """照术语表批量造模拟问题,每类 per_class 条,分 10 条小批串行。classes=None 全 17 类。

    串行(非并发):端点只支持低并发且 asyncio.gather 超时会卡死,小批串行最稳。
    单条实测 2.5s,小批 prompt 约 5-8s,340 条约 5 分钟。
    """
    llm = get_llm()
    target_classes = classes if classes is not None else LABELS
    all_rows: list[dict] = []
    batch_size = 5  # 5 条实测 31s,留足 60s 请求超时余量(10 条批会撞超时)
    for label in target_classes:
        for start in range(0, per_class, batch_size):
            n = min(batch_size, per_class - start)
            all_rows.extend(_gen_serial_one(llm, label, n))
    return all_rows


# ── 分层拆分 ──────────────────────────────────────────────────────────────────

def stratified_split(rows: list[dict]) -> dict[str, list[dict]]:
    """样本级迭代分层:80/10/10,多标签样本按任一类计(逐类贪心按比例)。"""
    rng = random.Random(42)
    shuffled = list(rows)
    rng.shuffle(shuffled)

    result: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    ratios = {"train": 0.8, "val": 0.1, "test": 0.1}

    # 统计每类总样本数
    label_totals: dict[str, int] = {l: 0 for l in LABELS}
    for row in shuffled:
        for lbl in row["true_labels"]:
            if lbl in label_totals:
                label_totals[lbl] += 1

    # 贪心分配
    label_split_counts: dict[str, dict[str, int]] = {
        l: {"train": 0, "val": 0, "test": 0} for l in LABELS
    }
    for row in shuffled:
        best_split = "train"
        best_deficit = float("-inf")
        for split_name in ("train", "val", "test"):
            deficit = 0.0
            for lbl in row["true_labels"]:
                if lbl in label_totals and label_totals[lbl] > 0:
                    target = ratios[split_name] * label_totals[lbl]
                    deficit += target - label_split_counts[lbl][split_name]
            if deficit > best_deficit:
                best_deficit = deficit
                best_split = split_name
        result[best_split].append(row)
        for lbl in row["true_labels"]:
            if lbl in label_split_counts:
                label_split_counts[lbl][best_split] += 1

    return result


# ── 数据增强 ──────────────────────────────────────────────────────────────────

_SYNONYMS: dict[str, list[str]] = {
    "退货": ["退换", "退掉", "退回"],
    "退款": ["退钱", "把钱退了"],
    "物流": ["快递", "配送", "邮递"],
    "运费": ["邮费", "快递费", "运费钱"],
    "质量": ["品质", "做工"],
    "尺码": ["尺寸", "大小", "码数"],
    "支付": ["付款", "付钱", "结账"],
    "库存": ["现货", "有没有货"],
    "保修": ["质保"],
    "优惠": ["打折", "促销"],
    "价保": ["保价", "价格保护"],
    "订单": ["单子", "这一单"],
    "会员": ["等级"],
}

_TEMPLATES: list[str] = [
    "请问{q}?",
    "我想问一下,{q}怎么办?",
    "{q},麻烦帮忙看看。",
    "你好,{q}?",
]


def augment(train_rows: list[dict]) -> list[dict]:
    """同义词替换 + 句式模板微调,只扩训练集。"""
    rng = random.Random(42)
    augmented = list(train_rows)
    for row in train_rows:
        q = row["question"]
        new_q = q

        # 同义词替换(至多替换一处)
        for orig, syns in _SYNONYMS.items():
            if orig in new_q:
                if rng.random() < 0.5:
                    new_q = new_q.replace(orig, rng.choice(syns), 1)
                break

        # 句式模板微调
        if rng.random() < 0.4:
            stripped = new_q.rstrip("？?。!！")
            new_q = rng.choice(_TEMPLATES).format(q=stripped)

        if new_q != q:
            augmented.append({
                "question": new_q,
                "source": "augmented",
                "true_labels": list(row["true_labels"]),
            })
    return augmented


# ── CLI 入口 ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Ch10 数据管线:造数据→清洗→分层→增强→落 CSV")
    parser.add_argument("--per-class", type=int, default=40, help="每类生成条数(默认 40)")
    parser.add_argument("--out", type=str, required=True, help="输出 CSV 路径")
    parser.add_argument(
        "--classes", type=str, default="",
        help="逗号分隔的类目子集(冒烟用,如 '退换货,物流,运费');空=全 17 类",
    )
    args = parser.parse_args()

    classes = [c.strip() for c in args.classes.split(",") if c.strip()] or None

    # 1. 造数据
    print(f"造数据: per_class={args.per_class}, classes={classes or '全部 17 类'}")
    rows = generate_questions(per_class=args.per_class, classes=classes)
    print(f"  生成 {len(rows)} 条")

    # 2. 清洗 + 去重
    cleaned: list[dict] = []
    seen: set[str] = set()
    for r in rows:
        q = clean(r["question"])
        if not q or q in seen:
            continue
        seen.add(q)
        cleaned.append({"question": q, "source": r["source"], "true_labels": r["true_labels"]})
    print(f"  清洗+去重后 {len(cleaned)} 条")

    # 3. 分层拆分
    splits = stratified_split(cleaned)
    print(f"  分层: train={len(splits['train'])} val={len(splits['val'])} test={len(splits['test'])}")

    # 4. 增强(只扩 train)
    splits["train"] = augment(splits["train"])
    print(f"  增强后 train={len(splits['train'])}")

    # 5. 落盘
    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["question", "source", "true_labels", "split"])
        writer.writeheader()
        for split_name in ("train", "val", "test"):
            for row in splits[split_name]:
                writer.writerow({
                    "question": row["question"],
                    "source": row["source"],
                    "true_labels": json.dumps(row["true_labels"], ensure_ascii=False),
                    "split": split_name,
                })
    total = sum(len(v) for v in splits.values())
    print(f"写入 {args.out}: 共 {total} 条")


if __name__ == "__main__":
    main()
