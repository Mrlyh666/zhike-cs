"""作业器测试:submit/get/状态迁移/并发拒绝/FIFO 淘汰(纯内存,零外部依赖)。"""
import threading
import time

import pytest

from app.core.jobs import (  # noqa: E402
    JobAlreadyRunning,
    JobState,
    count,
    get,
    is_running,
    submit,
)


def wait_done(job_id: str, timeout: float = 5.0) -> JobState:
    deadline = time.time() + timeout
    while time.time() < deadline:
        st = get(job_id)
        if st is not None and st.status != "running":
            return st
        time.sleep(0.05)
    pytest.fail(f"job {job_id} 未在 {timeout}s 内结束")


def test_submit_done():
    jid = submit("t1", lambda: {"ok": 1})
    st = wait_done(jid)
    assert st.status == "done" and st.result == {"ok": 1} and st.error is None


def test_submit_failed_records_error():
    def boom():
        raise RuntimeError("boom")

    st = wait_done(submit("t2", boom))
    assert st.status == "failed" and "boom" in st.error and st.result is None


def test_same_op_concurrent_rejected():
    release = threading.Event()
    jid = submit("t3", lambda: release.wait(5))
    try:
        with pytest.raises(JobAlreadyRunning):
            submit("t3", lambda: None)
    finally:
        release.set()
    wait_done(jid)
    assert is_running("t3") is False


def test_fifo_eviction_keeps_recent_50():
    # 不用 wait_done 逐个轮询:55 个快作业可能在轮询前就跑完并被淘汰出注册表
    # (get 返回 None ≠ 还在跑),改用 worker 侧完成计数器等待。
    done: list[int] = []
    done_lock = threading.Lock()

    def worker(i: int) -> int:
        with done_lock:
            done.append(i)
        return i

    for i in range(55):
        submit(f"e{i}", worker, i)
    deadline = time.time() + 5.0
    while time.time() < deadline and len(done) < 55:
        time.sleep(0.05)
    assert len(done) == 55  # 55 个 worker 全部执行完
    # fn 返回 ≠ 注册表回写完成(µs 级窗口):等 count 稳定;提交结束后 count 单调不增,保证终止
    while time.time() < deadline and count() > 50:
        time.sleep(0.05)
    assert count() <= 50  # 淘汰已生效:注册表不超 50
