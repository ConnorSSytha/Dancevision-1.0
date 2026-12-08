"""Job runner: completion, failure messages/hints, cancellation, dependencies, restart recovery."""

from __future__ import annotations

import threading
import time

import pytest

from app.core.errors import AppError
from app.database import models as m
from app.services.jobs import JobManager


def _wait(manager: JobManager, job_id: str, timeout: float = 10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = manager.get(job_id)
        if job.status in {"completed", "failed", "cancelled", "interrupted"}:
            return job
        time.sleep(0.02)
    raise TimeoutError(job_id)


@pytest.fixture
def manager(db):
    mgr = JobManager()
    yield mgr
    mgr.stop()


def test_job_completes_with_progress_and_result(manager: JobManager) -> None:
    seen: list[float] = []

    def handler(ctx, payload):
        for i in range(5):
            ctx.progress(i / 5, stage="working")
            seen.append(i / 5)
        ctx.warn("something mildly odd")
        return {"echo": payload["x"]}

    manager.register("comparison", handler, lane="light")
    manager.start()
    job = manager.submit("comparison", {"x": 42}, project_id="p1", target_id="t1")
    done = _wait(manager, job.id)
    assert done.status == "completed"
    assert done.result["echo"] == 42
    assert done.progress == 1.0
    assert done.warnings == ["something mildly odd"]
    assert done.project_id == "p1" and done.target_id == "t1"


def test_app_error_sets_message_and_hint(manager: JobManager) -> None:
    finished = []

    def handler(ctx, payload):
        raise AppError("Model weights missing", hint="Download them in Settings")

    manager.register("pose_analysis", handler, on_finish=finished.append)
    manager.start()
    job = manager.submit("pose_analysis", {})
    done = _wait(manager, job.id)
    assert done.status == "failed"
    assert done.error == "Model weights missing"
    assert done.error_hint == "Download them in Settings"
    assert finished and finished[0].id == job.id


def test_unexpected_exception_is_reported_not_swallowed(manager: JobManager) -> None:
    def handler(ctx, payload):
        raise ValueError("boom")

    manager.register("pose_analysis", handler)
    manager.start()
    done = _wait(manager, manager.submit("pose_analysis", {}).id)
    assert done.status == "failed"
    assert "ValueError: boom" in done.error


def test_cancel_running_job(manager: JobManager) -> None:
    started = threading.Event()

    def handler(ctx, payload):
        started.set()
        for _ in range(500):
            ctx.check_cancelled()
            time.sleep(0.01)
        return {}

    manager.register("segmentation", handler)
    manager.start()
    job = manager.submit("segmentation", {})
    assert started.wait(5)
    manager.cancel(job.id)
    assert _wait(manager, job.id).status == "cancelled"


def test_cancel_queued_job_never_runs(manager: JobManager) -> None:
    ran = []
    gate = threading.Event()

    def blocker(ctx, payload):
        gate.wait(5)
        return {}

    def handler(ctx, payload):
        ran.append(1)
        return {}

    manager.register("validate_models", blocker)
    manager.register("pose_analysis", handler)
    manager.start()
    first = manager.submit("validate_models", {})
    second = manager.submit("pose_analysis", {})  # same (compute) lane -> waits behind first
    manager.cancel(second.id)
    gate.set()
    _wait(manager, first.id)
    assert manager.get(second.id).status == "cancelled"
    time.sleep(0.2)
    assert ran == []


def test_dependency_success_and_failure(manager: JobManager) -> None:
    def ok(ctx, payload):
        time.sleep(0.1)
        return {"ok": True}

    def bad(ctx, payload):
        raise AppError("analysis exploded")

    def after(ctx, payload):
        return {"ran_after": True}

    manager.register("pose_analysis", ok)
    manager.register("segmentation", bad)
    manager.register("comparison", after, lane="light")
    manager.start()

    a = manager.submit("pose_analysis", {})
    c1 = manager.submit("comparison", {}, depends_on=[a.id])
    assert _wait(manager, c1.id).status == "completed"
    assert manager.get(a.id).status == "completed"

    b = manager.submit("segmentation", {})
    c2 = manager.submit("comparison", {}, depends_on=[b.id])
    done = _wait(manager, c2.id)
    assert done.status == "failed"
    assert "analysis exploded" in done.error


def test_retry_failed_job(manager: JobManager) -> None:
    attempts = []

    def flaky(ctx, payload):
        attempts.append(1)
        if len(attempts) == 1:
            raise AppError("transient")
        return {"attempt": len(attempts)}

    manager.register("download_model", flaky, lane="light")
    manager.start()
    job = manager.submit("download_model", {})
    assert _wait(manager, job.id).status == "failed"
    manager.retry(job.id)
    done = _wait(manager, job.id)
    assert done.status == "completed" and done.result["attempt"] == 2


def test_restart_recovery_marks_running_interrupted_and_requeues_queued(db) -> None:
    with db() as s:
        s.add(m.Job(id="r" * 32, type="pose_analysis", status="running", payload={}))
        s.add(m.Job(id="q" * 32, type="pose_analysis", status="queued", payload={}))
    finished = []
    mgr = JobManager()
    mgr.register("pose_analysis", lambda ctx, p: {"ok": 1}, on_finish=finished.append)
    mgr.start()
    try:
        interrupted = mgr.get("r" * 32)
        assert interrupted.status == "interrupted"
        assert interrupted.error_hint
        assert [j.id for j in finished] == ["r" * 32]
        assert _wait(mgr, "q" * 32).status == "completed"
    finally:
        mgr.stop()


def test_unknown_job_type_rejected(manager: JobManager) -> None:
    manager.start()
    with pytest.raises(AppError):
        manager.submit("beat_analysis", {})


def test_error_while_stopping_is_interrupted_not_failed(db) -> None:
    """A subprocess killed by the shutdown makes the handler fail; that must read as 'interrupted'
    (retryable), never as a broken file."""
    mgr = JobManager()
    started = threading.Event()
    release = threading.Event()

    def handler(ctx, payload):
        started.set()
        release.wait(5)
        raise AppError("Converting the video failed.", hint="The file may be damaged")

    mgr.register("ingest_video", handler, lane="light")
    mgr.start()
    job = mgr.submit("ingest_video", {})
    assert started.wait(5)
    stopper = threading.Thread(target=mgr.stop)
    stopper.start()
    deadline = time.monotonic() + 5
    while not mgr._stop.is_set() and time.monotonic() < deadline:  # noqa: SLF001
        time.sleep(0.01)
    release.set()
    stopper.join(10)
    done = mgr.get(job.id)
    assert done.status == "interrupted"
    assert "shut down" in (done.error or "") and done.error_hint


def test_short_frame_read_never_completes_an_analysis() -> None:
    from types import SimpleNamespace

    from app.core.errors import JobCancelledError, MediaError
    from app.vision.pipeline import _require_complete_read

    warnings: list[str] = []
    ctx = SimpleNamespace(check_cancelled=lambda: None, warn=warnings.append)
    reader = SimpleNamespace(short_read=(161, 312, "error while decoding"))
    with pytest.raises(MediaError) as e:
        _require_complete_read(ctx, reader, 161, 312, at_video_end=True)
    assert "stopped early" in e.value.message and e.value.hint
    _require_complete_read(ctx, reader, 310, 312, at_video_end=True)  # last 2 frames of the video: tolerated
    assert warnings and "could not be decoded" in warnings[0]
    with pytest.raises(MediaError):
        _require_complete_read(ctx, reader, 310, 312, at_video_end=False)

    def stopped() -> None:
        raise JobCancelledError()

    with pytest.raises(JobCancelledError):
        _require_complete_read(SimpleNamespace(check_cancelled=stopped, warn=print), reader, 10, 312, at_video_end=True)
