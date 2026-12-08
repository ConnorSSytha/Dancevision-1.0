"""Comparison job: load both completed analyses, run the 2D comparison engine, save the result."""

from __future__ import annotations

import json
import time

from app.analysis.beats import load_practice, track_beats
from app.analysis.compare import VideoContext, compare
from app.analysis.motion_events import label_and_pair
from app.core.config import ANALYSIS_ENGINE_VERSION, get_settings
from app.core.errors import AppError
from app.database import models as m
from app.database.models import utcnow
from app.database.session import session_scope
from app.schemas.comparison import ComparisonOptions
from app.schemas.jobs import Job
from app.services.jobs import JobContext, JobManager
from app.services.preferences import get_preferences
from app.vision.pose.sequence import PoseSequence


def _context(video: m.Video, analysis: m.PoseAnalysis) -> VideoContext:
    path = get_settings().to_absolute(video.working_path)
    if path is None or not path.is_file():
        raise AppError(f"The video file of “{video.label}” is missing.", hint="Re-upload the video.")
    return VideoContext(
        label=video.label,
        path=path,
        fps=float(video.fps or 30.0),
        duration=float(video.duration_s or 0.0),
        has_audio=bool(video.has_audio),
        start=analysis.segment_start_s,
        end=analysis.segment_end_s,
        practice_playback_rate=video.practice_playback_rate,
        sha256=video.sha256,
        frame_count=video.frame_count,
    )


def run_comparison(ctx: JobContext, payload: dict) -> dict:
    comparison_id = payload["comparison_id"]
    settings = get_settings()
    ctx.progress(0.01, "Loading pose data")
    with session_scope() as s:
        row = s.get(m.Comparison, comparison_id)
        if row is None:
            raise AppError("The comparison was deleted before it ran.")
        # A re-alignment of a completed comparison (e.g. a saved beat offset) leaves the row — and the
        # saved result — untouched until the new result has been written.
        realign = bool(payload.get("realign")) and row.status == "completed"
        if not realign:
            row.status = "running"
            row.error = row.error_hint = None
        analyses = []
        # A re-alignment may swap in another analysis of the same video (e.g. a repaired tracking).
        ids = {"reference": row.reference_analysis_id, "performance": row.performance_analysis_id}
        if realign:
            ids.update({k: v for k, v in (payload.get("analyses") or {}).items() if k in ids and v})
        for aid, role in ((ids["reference"], "reference"), (ids["performance"], "performance")):
            a = s.get(m.PoseAnalysis, aid)
            if a is None or a.status != "completed" or not a.pose_path:
                state = "missing" if a is None else a.status
                raise AppError(
                    f"The {role} pose analysis is not available ({state}).",
                    hint=(a.error_hint if a is not None and a.error_hint else "Run the comparison again."),
                )
            v = s.get(m.Video, a.video_id)
            if v is None:
                raise AppError(f"The {role} video was deleted.")
            analyses.append((settings.to_absolute(a.pose_path), _context(v, a), f"{a.backend}/{(a.config or {}).get('variant', '')}"))
        options = ComparisonOptions.model_validate(payload["options"] if realign and payload.get("options") is not None else (row.options or {}))
        threshold = options.reliability_threshold
        if threshold is None:
            threshold = get_preferences(s).reliability_threshold
        project_id = row.project_id
    (ref_path, ref_ctx, ref_backend), (perf_path, perf_ctx, perf_backend) = analyses
    ref_seq = PoseSequence.load(ref_path)
    perf_seq = PoseSequence.load(perf_path)
    ctx.check_cancelled()
    t0 = time.monotonic()

    def say(fraction: float, stage: str) -> None:
        ctx.check_cancelled()
        ctx.progress(0.05 + 0.9 * fraction, stage)

    result = compare(
        ref_seq, perf_seq, ref_ctx, perf_ctx, options, threshold,
        {"reference": ref_backend, "performance": perf_backend}, progress=say,
    )  # fmt: skip
    if ref_ctx.has_audio:
        ctx.progress(0.92, "Saving the reference beat clock")
        beats = track_beats(ref_ctx.path, ref_ctx.start, ref_ctx.end)
        if beats.reliable:
            result.alignment.beats_ref_s = beats.beats_s
    result.motion_events = label_and_pair(result, load_practice(project_id, comparison_id))
    ctx.check_cancelled()
    out_dir = settings.comparison_dir(project_id, comparison_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / "result.json.tmp"
    tmp.write_text(result.model_dump_json())
    tmp.replace(out_dir / "result.json")
    with session_scope() as s:
        row = s.get(m.Comparison, comparison_id)
        if row is None:
            from app.services.storage import remove_path

            remove_path(out_dir)
            raise AppError("The comparison was deleted while it was running.")
        row.status = "completed"
        if realign:
            row.options = options.model_dump(mode="json")
            row.reference_analysis_id, row.performance_analysis_id = ids["reference"], ids["performance"]
        row.result_path = settings.to_relative(out_dir / "result.json")
        row.summary = json.loads(result.summary.model_dump_json())
        row.warnings = list(result.summary.warnings)
        row.engine_version = ANALYSIS_ENGINE_VERSION
        row.completed_at = utcnow()
    return {"comparison_id": comparison_id, "findings": result.summary.n_findings, "seconds": round(time.monotonic() - t0, 2)}


def _on_finish(job: Job) -> None:
    cid = job.payload.get("comparison_id") or job.target_id
    with session_scope() as s:
        row = s.get(m.Comparison, cid)
        if row is None or row.status == "completed":
            return
        row.status = job.status if job.status in ("failed", "cancelled", "interrupted") else "failed"
        row.error = job.error or {"cancelled": "The comparison was cancelled.", "interrupted": "The comparison was interrupted because DanceVision stopped."}.get(job.status, "The comparison failed.")
        row.error_hint = job.error_hint or "Retry the comparison."


def _on_retry(job: Job) -> None:
    cid = job.payload.get("comparison_id") or job.target_id
    with session_scope() as s:
        row = s.get(m.Comparison, cid)
        if row is not None and row.status != "completed":
            row.status = "queued"
            row.error = row.error_hint = None


def register(manager: JobManager) -> None:
    manager.register("comparison", run_comparison, lane="light", on_finish=_on_finish, on_retry=_on_retry)
