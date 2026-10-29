"""进程内作业器:/kb 运维台的慢作业(kb-build/kb-mine/kb-vectorize)在 worker 线程执行。

- 内存注册表 {job_id: JobState} + Lock;服务重启丢状态(作业幂等可重跑,spec §2 非目标)
- 同 op 并发拒绝(JobAlreadyRunning → API 层 409,防双击/重复触发)
- 进度展示不靠作业器:页面轮询 /inventory,库存数实时增长即进度(spec §6.2)
- 已完成作业保留最近 50 条,FIFO 淘汰(running 的不淘汰)
"""
from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal

MAX_FINISHED = 50


class JobAlreadyRunning(Exception):
    """同名作业正在运行(双击/重复触发)。"""


@dataclass
class JobState:
    job_id: str
    op: str
    status: Literal["running", "done", "failed"]
    result: Any = None
    error: str | None = None
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None


_registry: dict[str, JobState] = {}
_lock = threading.Lock()


def submit(op: str, fn, *args, **kwargs) -> str:
    """提交作业:daemon 线程跑 fn(*args, **kwargs);同 op 正在运行 → 抛 JobAlreadyRunning。返回 job_id。"""
    with _lock:
        if _is_running_locked(op):
            raise JobAlreadyRunning(op)
        job_id = uuid.uuid4().hex
        _registry[job_id] = JobState(job_id=job_id, op=op, status="running")
    threading.Thread(target=_run, args=(job_id, fn, args, kwargs), daemon=True).start()
    return job_id


def get(job_id: str) -> JobState | None:
    """取作业状态(返回副本,调用方不会看到半更新);未知 job_id → None。"""
    with _lock:
        st = _registry.get(job_id)
        return JobState(**st.__dict__) if st is not None else None


def is_running(op: str) -> bool:
    with _lock:
        return _is_running_locked(op)


def count() -> int:
    """注册表当前条目数(页面/测试用)。"""
    with _lock:
        return len(_registry)


def _is_running_locked(op: str) -> bool:
    return any(st.op == op and st.status == "running" for st in _registry.values())


def _run(job_id: str, fn, args, kwargs) -> None:
    try:
        result = fn(*args, **kwargs)
        status, error = "done", None
    except Exception as exc:  # noqa: BLE001 - 作业边界:任何异常都转 failed 状态,不炸 worker 线程
        result, status, error = None, "failed", str(exc)
    with _lock:
        st = _registry.get(job_id)
        if st is None:
            return  # running 不会被淘汰,理论上到不了这里
        st.status = status
        st.result = result
        st.error = error
        st.finished_at = time.time()
        _evict_locked()


def _evict_locked() -> None:
    """保留最近 MAX_FINISHED 条完成态,FIFO 淘汰(持锁调用)。"""
    finished = [st for st in _registry.values() if st.status != "running"]
    if len(finished) <= MAX_FINISHED:
        return
    finished.sort(key=lambda st: st.finished_at or 0.0)
    for st in finished[: len(finished) - MAX_FINISHED]:
        _registry.pop(st.job_id, None)
