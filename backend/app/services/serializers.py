"""ORM row -> API schema conversion shared by all routers (single source of truth)."""

from __future__ import annotations

from typing import Any

from sqlalchemy.orm import Session

from app.database import models as m
from app.schemas.analysis import AnalysisQuality, PoseAnalysis
from app.schemas.comparison import Comparison, ComparisonOptions, ComparisonSummary, PendingRealign
from app.schemas.projects import Project, ProjectStats
from app.schemas.segmentation import SegmentationPrompt, SegmentationQuality, SegmentationTrack
from app.schemas.videos import DancerSelection, Video


def _maybe(model: Any, data: Any) -> Any:
    """Validate optional JSON blobs; tolerate rows written by older versions."""
    if data is None:
        return None
    try:
        return model.model_validate(data)
    except Exception:  # noqa: BLE001
        return None


def video_to_schema(row: m.Video, ingest_job_id: str | None = None) -> Video:
    ready = row.status == "ready" and row.working_path is not None
    duration = row.duration_s
    return Video(
        id=row.id,
        project_id=row.project_id,
        role=row.role,  # type: ignore[arg-type]
        source=row.source,  # type: ignore[arg-type]
        label=row.label or row.original_filename,
        status=row.status,  # type: ignore[arg-type]
        error=row.error,
        error_hint=row.error_hint,
        original_filename=row.original_filename,
        size_bytes=row.size_bytes or 0,
        sha256=row.sha256,
        duration_s=duration,
        fps=row.fps,
        frame_count=row.frame_count,
        width=row.width,
        height=row.height,
        has_audio=bool(row.has_audio),
        codec=row.codec,
        rotation=row.rotation or 0,
        trim_start_s=row.trim_start_s,
        trim_end_s=row.trim_end_s,
        mirrored=bool(row.mirrored),
        dancer_selection=_maybe(DancerSelection, row.dancer_selection),
        reference_video_id=row.reference_video_id,
        practice_playback_rate=row.practice_playback_rate,
        practice_section_start_s=row.practice_section_start_s,
        practice_section_end_s=row.practice_section_end_s,
        recording_offset_s=row.recording_offset_s,
        created_at=row.created_at,
        updated_at=row.updated_at,
        media_url=f"/api/videos/{row.id}/media" if ready else None,
        thumbnail_url=f"/api/videos/{row.id}/thumbnail" if row.thumbnail_path else None,
        original_url=f"/api/videos/{row.id}/original" if row.original_path else None,
        ingest_job_id=ingest_job_id,
        effective_start_s=row.trim_start_s or 0.0,
        effective_end_s=row.trim_end_s if row.trim_end_s is not None else duration,
    )


def project_to_schema(
    row: m.Project, stats: ProjectStats | None = None, thumbnail_url: str | None = None
) -> Project:
    return Project(
        id=row.id,
        name=row.name,
        description=row.description or "",
        created_at=row.created_at,
        updated_at=row.updated_at,
        thumbnail_url=thumbnail_url,
        stats=stats or ProjectStats(),
    )


def analysis_to_schema(row: m.PoseAnalysis, cached: bool = False) -> PoseAnalysis:
    return PoseAnalysis(
        id=row.id,
        video_id=row.video_id,
        project_id=row.project_id,
        status=row.status,  # type: ignore[arg-type]
        backend=row.backend,
        model_name=row.model_name or "",
        recon3d_backend=row.recon3d_backend,
        segmentation_id=row.segmentation_id,
        config=row.config or {},
        segment_start_s=row.segment_start_s,
        segment_end_s=row.segment_end_s,
        device=row.device,
        processing_time_s=row.processing_time_s,
        frames_processed=row.frames_processed,
        quality=_maybe(AnalysisQuality, row.quality),
        warnings=list(row.warnings or []),
        error=row.error,
        error_hint=row.error_hint,
        job_id=row.job_id,
        cached=cached,
        has_mesh=row.mesh_path is not None,
        created_at=row.created_at,
        completed_at=row.completed_at,
    )


def segmentation_to_schema(row: m.SegmentationTrack) -> SegmentationTrack:
    prompts = []
    for p in row.prompts or []:
        v = _maybe(SegmentationPrompt, p)
        if v is not None:
            prompts.append(v)
    return SegmentationTrack(
        id=row.id,
        video_id=row.video_id,
        project_id=row.project_id,
        status=row.status,  # type: ignore[arg-type]
        model_name=row.model_name or "",
        device=row.device,
        segment_start_s=row.segment_start_s,
        segment_end_s=row.segment_end_s,
        sample_fps=row.sample_fps,
        prompts=prompts,
        quality=_maybe(SegmentationQuality, row.quality),
        warnings=list(row.warnings or []),
        processing_time_s=row.processing_time_s,
        error=row.error,
        error_hint=row.error_hint,
        job_id=row.job_id,
        created_at=row.created_at,
        completed_at=row.completed_at,
    )


def comparison_to_schema(row: m.Comparison, db: Session | None = None) -> Comparison:
    ref_video_id = perf_video_id = None
    if db is not None:
        ref = db.get(m.PoseAnalysis, row.reference_analysis_id)
        perf = db.get(m.PoseAnalysis, row.performance_analysis_id)
        ref_video_id = ref.video_id if ref else None
        perf_video_id = perf.video_id if perf else None
    options = _maybe(ComparisonOptions, row.options) or ComparisonOptions()
    pending = None
    if db is not None and row.job_id and row.status == "completed":
        job = db.get(m.Job, row.job_id)
        if job is not None and (job.payload or {}).get("realign") and job.status != "completed":
            pending = PendingRealign(
                status=job.status,  # type: ignore[arg-type]
                options=_maybe(ComparisonOptions, job.payload.get("options")) or options,
                job_id=job.id,
                analyses={k: v for k, v in (job.payload.get("analyses") or {}).items() if v},
                error=job.error,
                error_hint=job.error_hint,
            )
    return Comparison(
        id=row.id,
        project_id=row.project_id,
        reference_analysis_id=row.reference_analysis_id,
        performance_analysis_id=row.performance_analysis_id,
        reference_video_id=ref_video_id,
        performance_video_id=perf_video_id,
        status=row.status,  # type: ignore[arg-type]
        label=row.label or "",
        notes=row.notes or "",
        options=options,
        summary=_maybe(ComparisonSummary, row.summary),
        warnings=list(row.warnings or []),
        error=row.error,
        error_hint=row.error_hint,
        job_id=row.job_id,
        pending_realign=pending,
        created_at=row.created_at,
        completed_at=row.completed_at,
    )
