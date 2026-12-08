"""Video ingest: probe the untouched original, produce the working copy + thumbnail.

State consistency rules
* The original upload is never modified, so ingest can always be retried.
* The working file is written to ``working.part.mp4`` and atomically renamed; a failed, cancelled
  or interrupted run never leaves a partial ``working.mp4`` behind.
* Video.status: ``processing`` while queued/running (also set again when a retry is queued),
  ``ready`` only after the working file passed verification, ``failed`` with error + hint
  otherwise.
* If the video is deleted while its ingest runs, the handler notices and cleans up.
"""

from __future__ import annotations

import logging
import time

from app.core.config import get_settings
from app.core.errors import AppError, MediaError
from app.database import models as m
from app.database.session import session_scope
from app.schemas.jobs import Job
from app.services import media
from app.services.jobs import JobContext, JobManager, get_job_manager

log = logging.getLogger("dancevision.ingest")

JOB_TYPE = "ingest_video"
RETRY_HINT = "Retry processing, or delete the video and upload it again."


def register(manager: JobManager) -> None:
    manager.register(JOB_TYPE, run_ingest, lane="light", on_finish=_on_finish, on_retry=_on_retry)


def submit_ingest(video_id: str, project_id: str) -> Job:
    return get_job_manager().submit(
        JOB_TYPE,
        {"video_id": video_id},
        project_id=project_id,
        target_id=video_id,
        message="Waiting to process video",
    )


def _paths(row: m.Video):
    s = get_settings()
    d = s.video_dir(row.project_id, row.id)
    return d, d / "working.mp4", d / "thumbnail.jpg"


def _cleanup_partial(row: m.Video) -> None:
    d, working, _thumb = _paths(row)
    (d / "working.part.mp4").unlink(missing_ok=True)


def run_ingest(ctx: JobContext, payload: dict) -> dict:
    video_id = payload["video_id"]
    with session_scope() as s:
        row = s.get(m.Video, video_id)
        if row is None:
            raise AppError("The video was deleted before it could be processed.")
        row.status = "processing"
        row.error = None
        row.error_hint = None
        settings = get_settings()
        original = settings.to_absolute(row.original_path)
        vdir, working, thumb = _paths(row)
        project_id = row.project_id
    if original is None or not original.is_file():
        raise MediaError(
            "The uploaded file is missing from the data folder.",
            hint="Delete this video and upload it again.",
        )
    t0 = time.monotonic()
    ctx.progress(0.02, "Inspecting video")
    probe = media.probe(original)
    if probe.duration_s <= 0:
        raise MediaError("The video has no duration.", hint=media.UNREADABLE_HINT)
    fps = media.choose_working_fps(probe)
    ctx.check_cancelled()

    # Rebuild outputs from scratch (idempotent for retries).
    working.unlink(missing_ok=True)
    thumb.unlink(missing_ok=True)
    vdir.mkdir(parents=True, exist_ok=True)
    ctx.progress(0.05, "Converting to a seekable MP4", f"{probe.width}x{probe.height} → H.264 @ {float(fps):.3f} fps")
    media.transcode_to_working(
        original,
        working,
        probe,
        fps,
        progress=lambda f, msg: ctx.progress(0.05 + 0.85 * f, "Converting to a seekable MP4", f"{f * 100:.0f}%"),
        check_cancelled=ctx.check_cancelled,
    )
    ctx.check_cancelled()
    ctx.progress(0.92, "Verifying converted video")
    info = media.verify_working(working, fps)
    ctx.progress(0.96, "Creating thumbnail")
    media.make_thumbnail(working, thumb, min(1.0, info["duration_s"] * 0.1))

    with session_scope() as s:
        row = s.get(m.Video, video_id)
        if row is None:  # deleted meanwhile: do not leave orphaned files
            from app.services.storage import remove_path

            remove_path(get_settings().video_dir(project_id, video_id))
            raise AppError("The video was deleted while it was being processed.")
        row.status = "ready"
        row.working_path = settings.to_relative(working)
        row.thumbnail_path = settings.to_relative(thumb)
        row.fps = info["fps"]
        row.frame_count = info["frame_count"]
        row.duration_s = info["duration_s"]
        row.width = info["width"]
        row.height = info["height"]
        row.has_audio = info["has_audio"]
        row.codec = info["codec"]
        row.rotation = probe.rotation
        row.media_info = {"original": probe.summary(), "working": info}
        row.error = None
        row.error_hint = None
        # Trims/selections saved before a re-ingest stay valid only if inside the new duration.
        if row.trim_end_s is not None and row.trim_end_s > info["duration_s"] + 1e-3:
            row.trim_start_s = row.trim_end_s = None
    return {"video_id": video_id, "duration_s": info["duration_s"], "fps": info["fps"],
            "frame_count": info["frame_count"], "seconds": round(time.monotonic() - t0, 2)}  # fmt: skip


def _on_finish(job: Job) -> None:
    """Failed / cancelled / interrupted ingest -> video 'failed' with an actionable message."""
    video_id = job.payload.get("video_id") or job.target_id
    with session_scope() as s:
        row = s.get(m.Video, video_id)
        if row is None:
            # Deleted while processing: remove anything the job may have re-created.
            from app.services.storage import remove_path

            settings = get_settings()
            if job.project_id:
                remove_path(settings.video_dir(job.project_id, video_id))
                if s.get(m.Project, job.project_id) is None:
                    remove_path(settings.project_dir(job.project_id))
            return
        _cleanup_partial(row)
        if row.status == "ready":
            return
        row.status = "failed"
        if job.status == "cancelled":
            row.error = "Processing was cancelled."
            row.error_hint = RETRY_HINT
        elif job.status == "interrupted":
            row.error = "Processing was interrupted because DanceVision stopped."
            row.error_hint = RETRY_HINT
        else:
            row.error = job.error or "Processing failed."
            row.error_hint = job.error_hint or RETRY_HINT


def _on_retry(job: Job) -> None:
    video_id = job.payload.get("video_id") or job.target_id
    with session_scope() as s:
        row = s.get(m.Video, video_id)
        if row is not None and row.status != "ready":
            row.status = "processing"
            row.error = None
            row.error_hint = None


def reconcile_on_startup() -> int:
    """Videos left 'processing' without a live ingest job (e.g. the app crashed between upload and
    job submission) are marked failed so the user can retry. Returns how many were fixed."""
    from sqlalchemy import select

    fixed = 0
    with session_scope() as s:
        rows = list(s.scalars(select(m.Video).where(m.Video.status == "processing")))
        for row in rows:
            live = s.scalars(
                select(m.Job).where(
                    m.Job.target_id == row.id,
                    m.Job.type == JOB_TYPE,
                    m.Job.status.in_(("queued", "running")),
                )
            ).first()
            if live is None:
                row.status = "failed"
                row.error = "Processing did not finish (DanceVision was stopped)."
                row.error_hint = RETRY_HINT
                fixed += 1
    if fixed:
        log.warning("marked %d stalled video(s) as failed", fixed)
    return fixed
