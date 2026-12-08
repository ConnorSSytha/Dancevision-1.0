"""Persistent background job runner with progress events.

Design
------
* Jobs are rows in the ``jobs`` table (survive restarts). On startup, jobs left ``running`` by a
  previous process are marked ``interrupted`` (with a recovery hint); ``queued`` jobs are
  re-enqueued.
* Two lanes, each with its own worker threads:
    - ``compute`` (1 worker): ML inference (segmentation, pose analysis, model validation). One
      at a time to bound GPU/unified-memory use.
    - ``light`` (2 workers): ffmpeg ingest, comparisons, downloads, beat analysis.
* ``depends_on``: a job waits until all dependencies complete; if any dependency fails / is
  cancelled / interrupted, the job fails with an explanatory error (never silently skipped).
* Cooperative cancellation: handlers call ``ctx.check_cancelled()`` regularly.
* Handlers report progress via ``ctx.progress(fraction, stage, message)`` and non-fatal problems
  via ``ctx.warn(...)``. Raising ``AppError`` fails the job with message + recovery hint.
* Every state change is published on the ``EventBus`` consumed by the ``/api/ws`` WebSocket.

Handler signature: ``fn(ctx: JobContext, payload: dict) -> dict | None`` (return value is
stored as ``job.result``). ``on_finish(job: schemas.Job)`` is called after the job reaches a
terminal state other than ``completed`` (failed / cancelled / interrupted) so the owning module can
mark its entity (analysis, segmentation, ...) accordingly.
"""

from __future__ import annotations

import asyncio
import logging
import queue
import threading
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

from sqlalchemy import select

from app.core.errors import AppError, JobCancelledError, NotFoundError, ValidationError
from app.database import models as m
from app.database.models import utcnow
from app.database.session import session_scope
from app.schemas.jobs import Job, JobEvent

log = logging.getLogger("dancevision.jobs")

TERMINAL = {"completed", "failed", "cancelled", "interrupted"}
ACTIVE = {"queued", "running"}

HandlerFn = Callable[["JobContext", dict[str, Any]], dict[str, Any] | None]
FinishFn = Callable[[Job], None]


# ============================================================================== event bus
class EventBus:
    """Thread-safe fan-out of JobEvents to asyncio subscribers (WebSocket connections)."""

    def __init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self._subscribers: set[asyncio.Queue[JobEvent]] = set()
        self._lock = threading.Lock()

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def subscribe(self) -> asyncio.Queue[JobEvent]:
        q: asyncio.Queue[JobEvent] = asyncio.Queue(maxsize=2000)
        with self._lock:
            self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[JobEvent]) -> None:
        with self._lock:
            self._subscribers.discard(q)

    def publish(self, event: JobEvent) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        try:
            loop.call_soon_threadsafe(self._fanout, event)
        except RuntimeError:  # loop shutting down
            pass

    def _fanout(self, event: JobEvent) -> None:
        with self._lock:
            subs = list(self._subscribers)
        for q in subs:
            if q.full():
                try:
                    q.get_nowait()  # drop the oldest; clients re-sync from snapshots/REST
                except asyncio.QueueEmpty:
                    pass
            q.put_nowait(event)


# ============================================================================== context
class JobContext:
    """Handle passed to job handlers."""

    _MIN_INTERVAL_S = 0.2

    def __init__(self, manager: JobManager, job: Job) -> None:
        self._manager = manager
        self.job_id = job.id
        self.job_type = job.type
        self.project_id = job.project_id
        self.target_id = job.target_id
        self.payload = dict(job.payload)
        self._last_emit = 0.0
        self._last_stage: str | None = None
        self.result: dict[str, Any] = {}

    @property
    def cancelled(self) -> bool:
        return self._manager.is_cancel_requested(self.job_id)

    def check_cancelled(self) -> None:
        if self.cancelled:
            raise JobCancelledError()

    def progress(
        self, fraction: float, stage: str | None = None, message: str | None = None
    ) -> None:
        fraction = float(min(max(fraction, 0.0), 1.0))
        now = time.monotonic()
        stage_changed = stage is not None and stage != self._last_stage
        if not stage_changed and now - self._last_emit < self._MIN_INTERVAL_S:
            return
        self._last_emit = now
        if stage is not None:
            self._last_stage = stage
        self._manager._update(
            self.job_id, progress=fraction, stage=stage, message=message, publish=True
        )

    def warn(self, message: str) -> None:
        log.warning("job %s: %s", self.job_id, message)
        self._manager._append_warning(self.job_id, message)

    def set_result(self, **values: Any) -> None:
        self.result.update(values)


# ============================================================================== manager
@dataclass
class _HandlerSpec:
    fn: HandlerFn
    lane: str
    on_finish: FinishFn | None
    on_retry: FinishFn | None = None


def _to_schema(row: m.Job) -> Job:
    return Job.model_validate(row)


class JobManager:
    LANE_WORKERS = {"compute": 1, "light": 2}

    def __init__(self) -> None:
        self.bus = EventBus()
        self._handlers: dict[str, _HandlerSpec] = {}
        self._queues: dict[str, queue.Queue[str | None]] = {
            lane: queue.Queue() for lane in self.LANE_WORKERS
        }
        self._threads: list[threading.Thread] = []
        self._cancel_flags: set[str] = set()
        self._waiting: set[str] = set()
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._started = False
        self.after_job_hooks: list[Callable[[Job], None]] = []

    # ---------------------------------------------------------------- registration
    def register(
        self,
        job_type: str,
        fn: HandlerFn,
        *,
        lane: str = "compute",
        on_finish: FinishFn | None = None,
        on_retry: FinishFn | None = None,
    ) -> None:
        """``on_retry(job)`` runs right after a failed/cancelled/interrupted job is re-queued so the
        owning module can reset its entity (e.g. mark a video as processing again)."""
        if lane not in self._queues:
            raise ValueError(f"unknown lane {lane}")
        self._handlers[job_type] = _HandlerSpec(fn=fn, lane=lane, on_finish=on_finish, on_retry=on_retry)

    def has_handler(self, job_type: str) -> bool:
        return job_type in self._handlers

    # ---------------------------------------------------------------- lifecycle
    def start(self) -> None:
        if self._started:
            return
        self._stop.clear()
        self._recover()
        for lane, n in self.LANE_WORKERS.items():
            for i in range(n):
                t = threading.Thread(
                    target=self._worker, args=(lane,), name=f"job-{lane}-{i}", daemon=True
                )
                t.start()
                self._threads.append(t)
        self._started = True

    def stop(self, timeout: float = 5.0) -> None:
        if not self._started:
            return
        # Running handlers observe _stop via check_cancelled() and end as 'interrupted'.
        self._stop.set()
        for lane, q in self._queues.items():
            for _ in range(self.LANE_WORKERS[lane]):
                q.put(None)
        for t in self._threads:
            t.join(timeout=timeout)
        self._threads.clear()
        self._started = False

    def _recover(self) -> None:
        to_enqueue: list[tuple[str, str]] = []
        interrupted: list[Job] = []
        with session_scope() as s:
            for row in s.scalars(select(m.Job).where(m.Job.status == "running")):
                row.status = "interrupted"
                row.error = "DanceVision was closed or restarted while this job was running."
                row.error_hint = "Retry the job to run it again."
                row.finished_at = utcnow()
                interrupted.append(_to_schema(row))
            for row in s.scalars(
                select(m.Job).where(m.Job.status == "queued").order_by(m.Job.created_at)
            ):
                spec = self._handlers.get(row.type)
                if spec is None:
                    row.status = "failed"
                    row.error = f"No handler registered for job type '{row.type}'."
                    row.finished_at = utcnow()
                    continue
                to_enqueue.append((row.id, spec.lane))
        for job in interrupted:
            self._call_on_finish(job)
        for job_id, lane in to_enqueue:
            self._queues[lane].put(job_id)

    # ---------------------------------------------------------------- public API
    def submit(
        self,
        job_type: str,
        payload: dict[str, Any] | None = None,
        *,
        project_id: str | None = None,
        target_id: str | None = None,
        depends_on: list[str] | None = None,
        message: str | None = None,
    ) -> Job:
        spec = self._handlers.get(job_type)
        if spec is None:
            raise AppError(
                f"Job type '{job_type}' is not available.",
                hint="This feature's backend module failed to load; check the backend log.",
                status_code=503,
            )
        with session_scope() as s:
            row = m.Job(
                type=job_type,
                lane=spec.lane,
                status="queued",
                payload=payload or {},
                project_id=project_id,
                target_id=target_id,
                depends_on=list(depends_on or []),
                message=message or "Queued",
                warnings=[],
            )
            s.add(row)
            s.flush()
            job = _to_schema(row)
        self._publish(job)
        self._queues[spec.lane].put(job.id)
        return job

    def get(self, job_id: str) -> Job:
        with session_scope() as s:
            row = s.get(m.Job, job_id)
            if row is None:
                raise NotFoundError(f"Job {job_id} not found")
            return _to_schema(row)

    def list(
        self,
        *,
        active_only: bool = False,
        project_id: str | None = None,
        target_id: str | None = None,
        limit: int = 100,
        recent_seconds: float | None = None,
    ) -> list[Job]:
        with session_scope() as s:
            q = select(m.Job).order_by(m.Job.created_at.desc()).limit(limit)
            if active_only:
                q = q.where(m.Job.status.in_(ACTIVE))
            if project_id:
                q = q.where(m.Job.project_id == project_id)
            if target_id:
                q = q.where(m.Job.target_id == target_id)
            if recent_seconds is not None:
                cutoff = utcnow() - timedelta(seconds=recent_seconds)
                q = q.where((m.Job.status.in_(ACTIVE)) | (m.Job.finished_at >= cutoff))
            return [_to_schema(r) for r in s.scalars(q)]

    def cancel(self, job_id: str) -> Job:
        with self._lock, session_scope() as s:
            row = s.get(m.Job, job_id)
            if row is None:
                raise NotFoundError(f"Job {job_id} not found")
            if row.status in TERMINAL:
                return _to_schema(row)
            row.cancel_requested = True
            if row.status == "queued":
                row.status = "cancelled"
                row.message = "Cancelled before it started"
                row.finished_at = utcnow()
                job = _to_schema(row)
                self._waiting.discard(job_id)
            else:
                self._cancel_flags.add(job_id)
                row.message = "Cancelling…"
                job = _to_schema(row)
        self._publish(job)
        if job.status == "cancelled":
            self._call_on_finish(job)
            self._release_waiting()
        return job

    def retry(self, job_id: str) -> Job:
        with self._lock:
            with session_scope() as s:
                row = s.get(m.Job, job_id)
                if row is None:
                    raise NotFoundError(f"Job {job_id} not found")
                if row.status not in {"failed", "cancelled", "interrupted"}:
                    raise ValidationError(
                        f"Only failed, cancelled or interrupted jobs can be retried (job is {row.status})."
                    )
                spec = self._handlers.get(row.type)
                if spec is None:
                    raise AppError(f"Job type '{row.type}' is not available.", status_code=503)
                row.status = "queued"
                row.progress = 0.0
                row.stage = None
                row.message = "Queued (retry)"
                row.error = None
                row.error_hint = None
                row.warnings = []
                row.result = None
                row.cancel_requested = False
                row.started_at = None
                row.finished_at = None
                job = _to_schema(row)
            self._cancel_flags.discard(job_id)
        if spec.on_retry is not None:
            try:
                spec.on_retry(job)
            except Exception:  # pragma: no cover - defensive
                log.exception("on_retry hook failed for job %s", job_id)
        self._publish(job)
        self._queues[spec.lane].put(job_id)
        return job

    def is_cancel_requested(self, job_id: str) -> bool:
        return job_id in self._cancel_flags or self._stop.is_set()

    # ---------------------------------------------------------------- internals
    def _publish(self, job: Job) -> None:
        self.bus.publish(JobEvent(kind="job", jobs=[job]))

    def _update(self, job_id: str, *, publish: bool = True, **fields: Any) -> Job | None:
        with session_scope() as s:
            row = s.get(m.Job, job_id)
            if row is None:
                return None
            for k, v in fields.items():
                if v is None and k in {"stage", "message"}:
                    continue
                setattr(row, k, v)
            job = _to_schema(row)
        if publish:
            self._publish(job)
        return job

    def _append_warning(self, job_id: str, message: str) -> None:
        with session_scope() as s:
            row = s.get(m.Job, job_id)
            if row is None:
                return
            row.warnings = [*(row.warnings or []), message]
            job = _to_schema(row)
        self._publish(job)

    def _deps_state(self, job: Job) -> tuple[str, str | None]:
        """Return ('ready'|'wait'|'failed', reason)."""
        if not job.depends_on:
            return "ready", None
        with session_scope() as s:
            rows = {r.id: r for r in s.scalars(select(m.Job).where(m.Job.id.in_(job.depends_on)))}
        for dep_id in job.depends_on:
            dep = rows.get(dep_id)
            if dep is None:
                return "failed", f"Required job {dep_id} no longer exists."
            if dep.status in {"failed", "cancelled", "interrupted"}:
                what = dep.type.replace("_", " ")
                detail = f": {dep.error}" if dep.error else ""
                return "failed", f"Required {what} job {dep.status}{detail}"
        if all(rows[d].status == "completed" for d in job.depends_on):
            return "ready", None
        return "wait", None

    def _release_waiting(self) -> None:
        with self._lock:
            waiting = list(self._waiting)
        for job_id in waiting:
            try:
                job = self.get(job_id)
            except NotFoundError:
                with self._lock:
                    self._waiting.discard(job_id)
                continue
            if job.status != "queued":
                with self._lock:
                    self._waiting.discard(job_id)
                continue
            state, _ = self._deps_state(job)
            if state != "wait":
                with self._lock:
                    self._waiting.discard(job_id)
                self._queues[self._handlers[job.type].lane].put(job_id)

    def _call_on_finish(self, job: Job) -> None:
        spec = self._handlers.get(job.type)
        if spec is not None and spec.on_finish is not None:
            try:
                spec.on_finish(job)
            except Exception:  # pragma: no cover - defensive
                log.exception("on_finish hook failed for job %s", job.id)

    def _worker(self, lane: str) -> None:
        q = self._queues[lane]
        while not self._stop.is_set():
            try:
                job_id = q.get(timeout=0.5)
            except queue.Empty:
                continue
            if job_id is None:
                break
            try:
                self._run_one(job_id)
            except Exception:  # pragma: no cover - defensive: never kill the worker
                log.exception("job worker crashed while handling %s", job_id)

    def _run_one(self, job_id: str) -> None:
        try:
            job = self.get(job_id)
        except NotFoundError:
            return
        if job.status != "queued":
            return
        spec = self._handlers.get(job.type)
        if spec is None:
            self._update(job_id, status="failed", error=f"No handler for '{job.type}'", finished_at=utcnow())
            return
        state, reason = self._deps_state(job)
        if state == "wait":
            with self._lock:
                self._waiting.add(job_id)
            self._update(job_id, message="Waiting for prerequisite jobs…")
            # A dependency may have finished between the check and registering as waiting.
            self._release_waiting()
            return
        if state == "failed":
            failed = self._update(
                job_id,
                status="failed",
                error=reason,
                error_hint="Fix or retry the prerequisite job, then retry this one.",
                finished_at=utcnow(),
            )
            if failed:
                self._call_on_finish(failed)
            self._release_waiting()
            return

        started = self._update(
            job_id, status="running", started_at=utcnow(), message="Starting…", progress=0.0
        )
        assert started is not None
        ctx = JobContext(self, started)
        t0 = time.monotonic()
        final: Job | None
        try:
            result = spec.fn(ctx, dict(started.payload)) or {}
            result = {**ctx.result, **result}
            result.setdefault("duration_s", round(time.monotonic() - t0, 3))
            final = self._update(
                job_id,
                status="completed",
                progress=1.0,
                result=result,
                message="Done",
                finished_at=utcnow(),
            )
        except JobCancelledError:
            if job_id not in self._cancel_flags:  # aborted by shutdown, not by the user
                final = self._update(
                    job_id,
                    status="interrupted",
                    message="Interrupted by shutdown",
                    error="DanceVision was shut down while this job was running.",
                    error_hint="Retry the job to run it again.",
                    finished_at=utcnow(),
                )
            else:
                final = self._update(
                    job_id, status="cancelled", message="Cancelled", finished_at=utcnow()
                )
        except Exception as e:  # noqa: BLE001
            if self._stop.is_set():
                # An error while DanceVision is stopping is most likely caused by the stop itself (e.g. a
                # subprocess ending early) — never report it as a broken file or a finished result.
                log.warning("job %s (%s) ended during shutdown: %s", job_id, job.type, e)
                final = self._update(
                    job_id,
                    status="interrupted",
                    message="Interrupted by shutdown",
                    error="DanceVision was shut down while this job was running.",
                    error_hint="Retry the job to run it again.",
                    finished_at=utcnow(),
                )
            elif isinstance(e, AppError):
                log.warning("job %s (%s) failed: %s", job_id, job.type, e.message)
                final = self._update(
                    job_id,
                    status="failed",
                    error=e.message,
                    error_hint=e.hint,
                    message="Failed",
                    finished_at=utcnow(),
                )
            else:
                log.error("job %s (%s) crashed:\n%s", job_id, job.type, traceback.format_exc())
                final = self._update(
                    job_id,
                    status="failed",
                    error=f"{type(e).__name__}: {e}",
                    error_hint="Unexpected error. Details are in the backend log; retrying may help.",
                    message="Failed",
                    finished_at=utcnow(),
                )
        finally:
            with self._lock:
                self._cancel_flags.discard(job_id)
        if final is not None:
            if final.status != "completed":
                self._call_on_finish(final)
            for hook in self.after_job_hooks:
                try:
                    hook(final)
                except Exception:  # pragma: no cover
                    log.exception("after_job hook failed")
        self._release_waiting()


_manager: JobManager | None = None


def get_job_manager() -> JobManager:
    global _manager
    if _manager is None:
        _manager = JobManager()
    return _manager


def reset_job_manager() -> None:
    """Tests: drop the singleton (call stop() first)."""
    global _manager
    _manager = None
