"""RAG 评估后台 API:/rag-eval 页三端点(Ch04 评估链路的页面化)。

- report:读最新一次评估 JSON 产物(glob 日期最新),无产物 fail-open
- run:jobs 后台作业重跑(48 题 × 四策略检索 + 生成段判编造,分钟级)→ 落 JSON
- job/{id}:轮询作业状态

JSON 产物 = markdown 报告的机器可读版,字段与 run_ch04_retrieval/run_ch04_faithfulness
返回结构对齐;不改评估口径。
"""
from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, HTTPException

from app.core import jobs

logger = logging.getLogger(__name__)
router = APIRouter()

REPORT_DIR = Path(__file__).resolve().parents[2] / "evals" / "reports"


def _latest_report_path() -> Path | None:
    """最新一次评估 JSON 产物(ch04_<date>.json 按文件名日期取最新)。"""
    paths = sorted(REPORT_DIR.glob("ch04_*.json"))
    return paths[-1] if paths else None


@router.get("/api/rag-eval/report")
def rag_eval_report() -> dict:
    """最新评估报告;从未跑过 → available:false(页面显示引导,不报错)。"""
    path = _latest_report_path()
    if path is None:
        return {"available": False, "detail": "尚无评估产物,点右上角「重跑评估」生成"}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 —— 畸形产物不阻塞页面
        logger.warning("评估产物解析失败 %s: %s", path.name, exc)
        return {"available": False, "detail": f"最新产物解析失败({path.name})"}
    data["available"] = True
    data["report_file"] = path.name
    return data


def _run_rag_eval() -> dict:
    """重跑评估(worker 线程内执行):加载评估集 → 四策略检索 → 生成段判编造 → 落 JSON。"""
    from evals.run_eval import EVAL_DIR, run_ch04_faithfulness, run_ch04_retrieval

    evalset = json.loads((EVAL_DIR / "ch04_evalset.json").read_text(encoding="utf-8"))
    retrieval = run_ch04_retrieval(evalset)
    faith_rows = run_ch04_faithfulness(evalset)
    faithful = sum(1 for r in faith_rows if r.get("faith") == "faithful")
    date_str = datetime.now().strftime("%Y%m%d")
    data = {
        "dataset_size": len(evalset),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "retrieval": retrieval,  # {strategy: {n, recall@5, recall@10, mrr, by_bucket}}
        "faith_total": len(faith_rows),
        "faithful": faithful,
        "hallucination": len(faith_rows) - faithful,
        "faith_rows": [
            {"eval_id": r.get("eval_id"), "bucket": r.get("bucket"),
             "faith": r.get("faith"), "reason": r.get("reason")}
            for r in faith_rows if r.get("faith") == "hallucination"
        ],  # 只存判编造条目(摘要),完整答案落 faith_cases 台账
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / f"ch04_{date_str}.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return data


@router.post("/api/rag-eval/run")
def rag_eval_run() -> dict:
    """重跑评估(后台作业);已有同作业在跑 → 409 防双击。"""
    try:
        job_id = jobs.submit("rag-eval", _run_rag_eval)
    except jobs.JobAlreadyRunning:
        raise HTTPException(status_code=409, detail="已有评估作业在跑,等它完成后再试")
    return {"job_id": job_id}


@router.get("/api/rag-eval/job/{job_id}")
def rag_eval_job(job_id: str) -> dict:
    """轮询作业状态;未知 id → 404。"""
    st = jobs.get(job_id)
    if st is None:
        raise HTTPException(status_code=404, detail="作业不存在或已淘汰(保留最近 50 条)")
    return {"job_id": st.job_id, "status": st.status, "error": st.error,
            "result": st.result if st.status == "done" else None}
