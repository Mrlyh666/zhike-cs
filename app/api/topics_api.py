"""Ch10 主题分类旁路 API(spec §8):批量归类 + 主题分布 + 类目问题列表。

实时对话主链路不触本模块(纯旁路);classify-batch 手动触发,把问题池未归类
行攒批过分类器,结果落 topic_classifications 喂主题分布页。
分类器未训练/不可用 → 503(fail-open,不裸栈);无待归类 → {"classified": 0}。
"""
import ast
import csv
import json
import os

from fastapi import APIRouter, HTTPException, Query
from sqlalchemy.exc import IntegrityError

from app.db.models import LowConfidenceQuestion, TopicClassification
from app.db.session import SessionLocal
from app.topics.service import get_classifier
from app.topics.taxonomy import LABELS

router = APIRouter(prefix="/api/topics", tags=["topics"])

_VALID_LABELS = set(LABELS)


@router.post("/classify-batch")
def classify_batch(limit: int = Query(500, ge=1, le=2000)) -> dict:
    """问题池未归类行(id 升序,limit)→ 分类 → 写表;幂等,重复触发 classified=0。"""
    clf = get_classifier()
    if clf is None:
        raise HTTPException(status_code=503, detail="分类器未训练或不可用(先跑 ch10 训练)")
    try:
        with SessionLocal() as session:
            done = {r[0] for r in session.query(TopicClassification.question_id).all()}
            rows = (
                session.query(LowConfidenceQuestion)
                .order_by(LowConfidenceQuestion.id)
                .all()
            )
            pending = [r for r in rows if r.id not in done][:limit]
            if not pending:
                return {"classified": 0}
            predicted = clf.predict([r.raw_question for r in pending])
            for r, labs in zip(pending, predicted):
                labs = [l for l in labs if l in _VALID_LABELS] or ["其他"]
                session.add(TopicClassification(question_id=r.id, labels=labs))
            try:
                session.commit()
            except IntegrityError:
                # 并发/重复触发撞 question_id 唯一键 → 回滚视为已归类(兜底,不 503)
                session.rollback()
            return {"classified": len(pending)}
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001 —— DB/推理异常不裸栈
        raise HTTPException(status_code=503, detail=f"归类失败: {exc}") from exc


@router.get("/stats")
def topics_stats() -> list[dict]:
    """17 类问题量分布(零计数类也返回),按 LABELS 顺序。"""
    try:
        with SessionLocal() as session:
            rows = session.query(TopicClassification.labels).all()
        counts = {label: 0 for label in LABELS}
        for (labs,) in rows:
            for l in labs or []:
                if l in counts:
                    counts[l] += 1
        return [{"label": label, "count": counts[label]} for label in LABELS]
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=f"统计失败: {exc}") from exc


@router.get("/questions")
def topics_questions(label: str = Query(..., min_length=1)) -> list[dict]:
    """某类目下的问题列表(join 问题池原文)。"""
    if label not in _VALID_LABELS:
        raise HTTPException(status_code=422, detail=f"label 必须是 17 类之一: {label}")
    try:
        with SessionLocal() as session:
            pairs = (
                session.query(TopicClassification, LowConfidenceQuestion)
                .join(
                    LowConfidenceQuestion,
                    TopicClassification.question_id == LowConfidenceQuestion.id,
                )
                .all()
            )
            out = []
            for tc, lcq in pairs:
                if label in (tc.labels or []):
                    out.append({
                        "id": tc.id,
                        "question": lcq.raw_question,
                        "labels": tc.labels,
                        "classified_at": tc.classified_at.isoformat()
                        if tc.classified_at
                        else None,
                    })
            return out
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=f"查询失败: {exc}") from exc


# ── 分类器验收三端点(评测详情/数据产物/错例复核) ─────────────────

_EVAL_DIR = "data/ch10"


def _read_split(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


@router.get("/eval")
def topics_eval() -> dict:
    """评测详情:eval_report.json + train_log.txt epoch 曲线。

    产物缺失 → available:false(验收页友好提示,不裸栈)。
    """
    report_path = os.path.join(_EVAL_DIR, "eval_report.json")
    if not os.path.isfile(report_path):
        return {"available": False, "hint": "暂无评测产物,先跑 python -m app.topics.evaluate"}
    with open(report_path, "r", encoding="utf-8") as f:
        report = json.load(f)
    epochs = []
    log_path = os.path.join(_EVAL_DIR, "train_log.txt")
    if os.path.isfile(log_path):
        with open(log_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line.startswith("{'eval_loss'"):
                    continue
                try:
                    e = ast.literal_eval(line)
                    epochs.append({"epoch": e.get("epoch"), "eval_loss": e.get("eval_loss"),
                                   "eval_f1": e.get("eval_f1")})
                except (ValueError, SyntaxError):  # 畸形日志行跳过
                    pass
    return {"available": True, "report": report, "epochs": epochs}


@router.get("/data")
def topics_data() -> dict:
    """数据产物:三份 split 概览(条数/各类计数/前 5 条样例)。

    文件缺失 → available:false(先跑 seed_demo_data)。
    """
    splits = {}
    for split in ("train", "val", "test"):
        path = os.path.join(_EVAL_DIR, f"{split}.csv")
        if not os.path.isfile(path):
            return {"available": False, "hint": f"缺少 {split}.csv,先跑 python -m app.topics.seed_demo_data"}
        rows = _read_split(path)
        counts = {label: 0 for label in LABELS}
        for r in rows:
            for lab in json.loads(r.get("labels") or "[]"):
                if lab in counts:
                    counts[lab] += 1
        splits[split] = {
            "count": len(rows),
            "label_counts": counts,
            "samples": [
                {"question": r.get("question") or "", "labels": json.loads(r.get("labels") or "[]")}
                for r in rows[:5]
            ],
        }
    return {"available": True, "splits": splits}


@router.get("/errors")
def topics_errors() -> list[dict]:
    """错例复核:test 集逐样本 预测vs真实(错例排前)。

    分类器未训练 / test.csv 缺失 → 503(与 classify-batch 同契约)。
    """
    path = os.path.join(_EVAL_DIR, "test.csv")
    if not os.path.isfile(path):
        raise HTTPException(status_code=503, detail="缺少 test.csv(先跑 seed_demo_data)")
    clf = get_classifier()
    if clf is None:
        raise HTTPException(status_code=503, detail="分类器未训练或不可用(先跑 ch10 训练)")
    try:
        rows = _read_split(path)
        preds = clf.predict([r.get("question") or "" for r in rows])
    except Exception as exc:  # noqa: BLE001 —— 推理/读文件异常不裸栈
        raise HTTPException(status_code=503, detail=f"错例复核失败: {exc}") from exc
    out = []
    for r, pred in zip(rows, preds):
        true = json.loads(r.get("labels") or "[]")
        pred = [p for p in pred if p in _VALID_LABELS] or ["其他"]
        t_set, p_set = set(true), set(pred)
        if t_set == p_set:
            status = "ok"          # 完全一致(多一个少一个都算不完美)
        elif t_set & p_set:
            status = "part"        # 有交集但不一致(漏报/误报)
        else:
            status = "miss"        # 完全无交集
        out.append({"question": r.get("question") or "", "true": true, "pred": pred, "status": status})
    out.sort(key=lambda x: 0 if x["status"] == "miss" else (1 if x["status"] == "part" else 2))
    return out
