"""Video endpoints.

* ``POST /api/projects/{id}/videos`` (multipart): streams the upload to
  ``videos/<video_id>/original.<ext>`` (1 MB chunks, sha256 on the fly, size cap), creates the Video
  (status 'processing') and submits an ``ingest_video`` job. If anything fails before the job is
  queued, the row and the partial file are removed again.
* ``GET /api/videos/{id}/media``: the working MP4 with HTTP Range support (seekable playback).
* ``GET /api/videos/{id}/frame?time_s=``: JPEG of the frame displayed at time_s (frame-accurate).
* ``PATCH``: trim (0 <= start < end <= duration, >= 0.5 s), dancer selection, label, role, mirror.
* ``POST /api/videos/{id}/reprocess``: retry a failed/cancelled/interrupted ingest.
* ``DELETE``: cancels dependent jobs, deletes rows (cascade) and all files of the video.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, Query, Request, Response, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import db_session, get_project_or_404, get_video_or_404
from app.api.projects import cancel_jobs_for, latest_ingest_jobs
from app.core.config import get_settings
from app.core.errors import AppError, ConflictError, NotFoundError, ValidationError
from app.database import models as m
from app.schemas.common import VideoRole, VideoSource
from app.schemas.videos import Video, VideoUpdate
from app.services import media, storage
from app.services.ingest import submit_ingest
from app.services.jobs import get_job_manager
from app.services.serializers import video_to_schema

log = logging.getLogger("dancevision.videos")

router = APIRouter(prefix="/api", tags=["videos"])

CHUNK = 1 << 20
MIN_TRIM_S = 0.5
EPS = 1e-3


def _schema(db: Session, row: m.Video) -> Video:
    return video_to_schema(row, latest_ingest_jobs(db, [row.id]).get(row.id))


@router.post(
    "/projects/{project_id}/videos", response_model=Video, status_code=status.HTTP_201_CREATED
)
def upload_video(
    project_id: str,
    file: UploadFile = File(...),
    role: VideoRole = Form(...),
    source: VideoSource = Form("upload"),
    label: str = Form(""),
    reference_video_id: str | None = Form(None),
    practice_playback_rate: float | None = Form(None),
    practice_section_start_s: float | None = Form(None),
    practice_section_end_s: float | None = Form(None),
    recording_offset_s: float | None = Form(None),
    db: Session = Depends(db_session),
) -> Video:
    get_project_or_404(db, project_id)
    settings = get_settings()
    filename = Path(file.filename or "video").name
    ext = Path(filename).suffix.lower()
    if ext not in media.ALLOWED_EXTENSIONS:
        raise AppError(
            f"Unsupported file type '{ext or 'none'}'.",
            hint="Upload an MP4, MOV, M4V, WEBM, MKV or AVI video. Convert other formats to MP4 (H.264).",
            status_code=415,
            code="unsupported_media_type",
        )
    row = m.Video(
        project_id=project_id,
        role=role,
        source=source,
        label=(label.strip() or Path(filename).stem)[:200],
        status="processing",
        original_filename=filename,
        reference_video_id=reference_video_id,
        practice_playback_rate=practice_playback_rate,
        practice_section_start_s=practice_section_start_s,
        practice_section_end_s=practice_section_end_s,
        recording_offset_s=recording_offset_s,
    )
    db.add(row)
    db.flush()
    vdir = settings.video_dir(project_id, row.id)
    dest = vdir / f"original{ext}"
    limit = settings.max_upload_mb * 1024 * 1024
    try:
        vdir.mkdir(parents=True, exist_ok=True)
        sha = hashlib.sha256()
        size = 0
        with open(dest, "wb") as out:
            while chunk := file.file.read(CHUNK):
                size += len(chunk)
                if size > limit:
                    raise AppError(
                        f"The file is larger than the {settings.max_upload_mb} MB upload limit.",
                        hint="Trim or compress the video, or raise DANCEVISION_MAX_UPLOAD_MB.",
                        status_code=413,
                        code="too_large",
                    )
                sha.update(chunk)
                out.write(chunk)
        if size == 0:
            raise ValidationError("The uploaded file is empty.", hint="Choose a video file and try again.")
        row.original_path = settings.to_relative(dest)
        row.size_bytes = size
        row.sha256 = sha.hexdigest()
        db.commit()
    except Exception:
        db.rollback()
        storage.remove_path(vdir)
        raise
    try:
        job = submit_ingest(row.id, project_id)
    except Exception as e:  # keep the upload; let the user retry processing
        log.exception("could not queue ingest for %s", row.id)
        row.status = "failed"
        row.error = f"Could not start processing: {e}"
        row.error_hint = "Retry processing from the project page."
        db.commit()
        return _schema(db, row)
    storage.invalidate_usage_cache()
    db.refresh(row)
    return video_to_schema(row, job.id)


@router.get("/projects/{project_id}/videos", response_model=list[Video])
def list_videos(project_id: str, db: Session = Depends(db_session)) -> list[Video]:
    get_project_or_404(db, project_id)
    rows = list(
        db.scalars(select(m.Video).where(m.Video.project_id == project_id).order_by(m.Video.created_at.desc()))
    )
    jobs = latest_ingest_jobs(db, [r.id for r in rows])
    return [video_to_schema(r, jobs.get(r.id)) for r in rows]


@router.get("/videos/{video_id}", response_model=Video)
def get_video(video_id: str, db: Session = Depends(db_session)) -> Video:
    return _schema(db, get_video_or_404(db, video_id))


def _validate_trim(row: m.Video, start: float | None, end: float | None) -> tuple[float, float]:
    duration = row.duration_s or 0.0
    s = 0.0 if start is None else start
    e = duration if end is None else end
    if s < -EPS:
        raise ValidationError("Trim start must be 0 s or later.")
    if e > duration + EPS:
        raise ValidationError(
            f"Trim end ({e:.2f} s) is past the end of the video ({duration:.2f} s).",
            hint="Choose an end time within the video.",
        )
    if e - s < MIN_TRIM_S - EPS:
        raise ValidationError(
            f"The trimmed range must be at least {MIN_TRIM_S} s long.",
            hint="Move the end handle later or the start handle earlier.",
        )
    return max(0.0, s), min(duration, e)


@router.patch("/videos/{video_id}", response_model=Video)
def update_video(video_id: str, body: VideoUpdate, db: Session = Depends(db_session)) -> Video:
    row = get_video_or_404(db, video_id)
    fields = body.model_fields_set
    wants_media_edit = bool(
        body.clear_trim
        or body.clear_dancer_selection
        or {"trim_start_s", "trim_end_s", "dancer_selection"} & fields
    )
    if wants_media_edit and row.status != "ready":
        raise ConflictError(
            "The video is not ready yet.", hint="Wait until processing has finished, then try again."
        )
    if body.label is not None:
        row.label = body.label.strip()[:200] or row.label
    if body.role is not None:
        row.role = body.role
    if body.mirrored is not None:
        row.mirrored = body.mirrored
    if "reference_video_id" in fields:
        if body.reference_video_id is not None:
            ref = db.get(m.Video, body.reference_video_id)
            if ref is None or ref.project_id != row.project_id:
                raise ValidationError("The reference video must belong to the same project.")
        row.reference_video_id = body.reference_video_id
    if body.clear_trim:
        row.trim_start_s = row.trim_end_s = None
    elif {"trim_start_s", "trim_end_s"} & fields:
        start = body.trim_start_s if "trim_start_s" in fields else row.trim_start_s
        end = body.trim_end_s if "trim_end_s" in fields else row.trim_end_s
        s, e = _validate_trim(row, start, end)
        row.trim_start_s, row.trim_end_s = s, e
    if body.clear_dancer_selection:
        row.dancer_selection = None
    elif "dancer_selection" in fields and body.dancer_selection is not None:
        sel = body.dancer_selection
        duration = row.duration_s or 0.0
        if sel.time_s > duration + EPS:
            raise ValidationError("The dancer selection time is past the end of the video.")
        if sel.box is not None:
            x1, y1, x2, y2 = sel.box
            w, h = row.width or 0, row.height or 0
            tol = 2.0
            if not (-tol <= x1 < x2 <= w + tol and -tol <= y1 < y2 <= h + tol):
                raise ValidationError(
                    "The dancer box must lie inside the video frame.",
                    hint="Draw the box around the dancer within the video.",
                )
            if (x2 - x1) < 8 or (y2 - y1) < 8:
                raise ValidationError("The dancer box is too small.", hint="Draw a box around the whole dancer.")
            sel = sel.model_copy(
                update={"box": [max(0.0, x1), max(0.0, y1), min(float(w), x2), min(float(h), y2)]}
            )
        row.dancer_selection = sel.model_dump(mode="json")
    db.commit()
    db.refresh(row)
    return _schema(db, row)


@router.post("/videos/{video_id}/reprocess", response_model=Video)
def reprocess_video(video_id: str, db: Session = Depends(db_session)) -> Video:
    """Retry processing (ingest) of a video whose processing failed, was cancelled or interrupted."""
    row = get_video_or_404(db, video_id)
    if row.status == "ready":
        raise ConflictError("This video has already been processed.")
    manager = get_job_manager()
    job_id = latest_ingest_jobs(db, [row.id]).get(row.id)
    job = manager.get(job_id) if job_id else None
    if job is not None and job.status in ("queued", "running"):
        return _schema(db, row)
    if job is not None and job.status in ("failed", "cancelled", "interrupted"):
        manager.retry(job.id)  # on_retry marks the video as processing
    else:
        row.status = "processing"
        row.error = row.error_hint = None
        db.commit()
        submit_ingest(row.id, row.project_id)
    db.expire_all()
    return _schema(db, get_video_or_404(db, video_id))


@router.delete("/videos/{video_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_video(video_id: str, db: Session = Depends(db_session)) -> Response:
    row = get_video_or_404(db, video_id)
    cancel_jobs_for(target_ids=storage.dependent_target_ids(db, row))
    paths = storage.video_artifact_paths(db, row)
    db.delete(row)
    db.commit()
    storage.remove_paths(paths)
    storage.invalidate_usage_cache()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


def _working_path(row: m.Video) -> Path:
    path = get_settings().to_absolute(row.working_path)
    if row.status != "ready" or path is None or not path.is_file():
        raise NotFoundError(
            "This video is not ready for playback.",
            hint="Wait for processing to finish, or retry processing if it failed.",
        )
    return path


@router.get(
    "/videos/{video_id}/media",
    responses={200: {"content": {"video/mp4": {}}}, 206: {"content": {"video/mp4": {}}}},
    response_class=Response,
)
def stream_video(video_id: str, request: Request, db: Session = Depends(db_session)) -> Response:
    # Starlette's FileResponse implements Range/If-Range (206, 416, multipart ranges) + ETag.
    path = _working_path(get_video_or_404(db, video_id))
    return FileResponse(path, media_type="video/mp4", headers={"Cache-Control": "no-cache"})


@router.get("/videos/{video_id}/original", response_class=Response)
def download_original(video_id: str, db: Session = Depends(db_session)) -> Response:
    row = get_video_or_404(db, video_id)
    path = get_settings().to_absolute(row.original_path)
    if path is None or not path.is_file():
        raise NotFoundError("The original file is missing.")
    return FileResponse(path, filename=row.original_filename or path.name)


@router.get(
    "/videos/{video_id}/thumbnail",
    responses={200: {"content": {"image/jpeg": {}}}},
    response_class=Response,
)
def get_thumbnail(video_id: str, db: Session = Depends(db_session)) -> Response:
    row = get_video_or_404(db, video_id)
    path = get_settings().to_absolute(row.thumbnail_path)
    if path is None or not path.is_file():
        raise NotFoundError("No thumbnail yet.", hint="The thumbnail appears once processing finishes.")
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "no-cache"})


@router.get(
    "/videos/{video_id}/frame",
    responses={200: {"content": {"image/jpeg": {}}}},
    response_class=Response,
)
def get_frame(
    video_id: str,
    time_s: float = Query(..., ge=0),
    max_side: int = Query(1280, ge=64, le=3840),
    db: Session = Depends(db_session),
) -> Response:
    row = get_video_or_404(db, video_id)
    path = _working_path(row)
    t = min(time_s, max(0.0, (row.frame_count or 1) - 1) / (row.fps or 30.0))
    data = media.frame_jpeg(path, row.width or 0, row.height or 0, row.fps or 30.0, t, max_side)
    return Response(content=data, media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})
