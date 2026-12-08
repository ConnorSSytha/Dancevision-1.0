"""Comparison endpoints.

* ``POST /api/projects/{id}/comparisons``: with two analysis ids (both must belong to the project),
  or with two video ids — then the analyses are requested (or reused from cache) exactly like
  ``POST /api/videos/{id}/analyses`` and the comparison job waits for their jobs.
* ``GET /api/comparisons/{id}``: ComparisonDetail; ``result`` is read from result.json once completed.
* ``POST /api/comparisons/{id}/realign``: new options (mirror, manual sync offset/anchors, section).
  A completed comparison keeps its saved result and link while the job re-runs; the new result
  replaces it only when it was written successfully (``pending_realign`` reports progress/failure).
  A comparison without a result is cleared and re-run.
"""

from __future__ import annotations

import json
import logging

from fastapi import APIRouter, Depends, Query, Response, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.analysis.audio import audio_preview_peaks
from app.analysis.beats import load_practice, track_beats
from app.analysis.motion_event_rotation import pair_event_rotations
from app.analysis.motion_events import label_and_pair
from app.analysis.precision3d import alignment_key, music_clock, practice_inputs, result_file
from app.analysis.takes import compare_takes
from app.api.deps import db_session, get_comparison_or_404, get_project_or_404, get_video_or_404
from app.api.projects import cancel_jobs_for
from app.core.config import ANALYSIS_ENGINE_VERSION, get_settings
from app.core.errors import ConflictError, NotFoundError, ValidationError
from app.database import models as m
from app.database.models import utcnow
from app.schemas.analysis import AnalysisCreate
from app.schemas.comparison import (
    AudioPreview,
    BeatSuggestion,
    Comparison,
    ComparisonCreate,
    ComparisonDetail,
    ComparisonOptions,
    ComparisonRealign,
    ComparisonResult,
    ComparisonUpdate,
    PracticeData,
    ReferenceWaveform,
    RepairRequest,
    TakeComparison,
    UseAnalysisRequest,
)
from app.schemas.jobs import Job
from app.schemas.precision3d import (
    Engine3D,
    Motion3DBackend,
    Precision3DRequest,
    Precision3DResult,
    Precision3DState,
)
from app.services import storage
from app.services.jobs import get_job_manager
from app.services.preferences import get_preferences
from app.services.serializers import comparison_to_schema
from app.vision.analysis_service import cache_key, request_analysis, thorough_recovery
from app.vision.motion3d import motion3d_status

log = logging.getLogger("dancevision.comparisons")
router = APIRouter(prefix="/api", tags=["comparisons"])


def _submit(db: Session, row: m.Comparison, analyses: list[m.PoseAnalysis], extra: dict | None = None) -> None:
    deps = [a.job_id for a in analyses if a.status != "completed" and a.job_id]
    job = get_job_manager().submit(
        "comparison",
        {"comparison_id": row.id, **(extra or {})},
        project_id=row.project_id,
        target_id=row.id,
        depends_on=deps,
        message="Waiting for pose analysis" if deps else "Waiting to compare",
    )
    row.job_id = job.id
    db.commit()


@router.post(
    "/projects/{project_id}/comparisons",
    response_model=Comparison,
    status_code=status.HTTP_201_CREATED,
)
def create_comparison(project_id: str, body: ComparisonCreate, db: Session = Depends(db_session)) -> Comparison:
    get_project_or_404(db, project_id)
    if body.reference_analysis_id and body.performance_analysis_id:
        ref = db.get(m.PoseAnalysis, body.reference_analysis_id)
        perf = db.get(m.PoseAnalysis, body.performance_analysis_id)
        if ref is None or perf is None:
            raise NotFoundError("Analysis not found.")
        if ref.project_id != project_id or perf.project_id != project_id:
            raise ValidationError("Both analyses must belong to this project.")
    elif body.reference_video_id and body.performance_video_id:
        ref_v = get_video_or_404(db, body.reference_video_id)
        perf_v = get_video_or_404(db, body.performance_video_id)
        if ref_v.project_id != project_id or perf_v.project_id != project_id:
            raise ValidationError("Both videos must belong to this project.")
        if ref_v.id == perf_v.id:
            raise ValidationError("Choose two different videos to compare.")
        prefs = get_preferences(db)
        spec = body.analysis or AnalysisCreate()
        ref, _ = request_analysis(db, ref_v, spec, prefs)
        perf, _ = request_analysis(db, perf_v, spec, prefs)
    else:
        raise ValidationError(
            "Give either two analysis ids or two video ids.",
            hint="Pick a reference and a performance video.",
        )
    if ref.id == perf.id:
        raise ValidationError("An analysis cannot be compared with itself.")
    if body.options.baseline is not None:
        base = db.get(m.Comparison, body.options.baseline.comparison_id)
        base_ref = db.get(m.PoseAnalysis, base.reference_analysis_id) if base is not None else None
        if base is None or base.project_id != project_id:
            raise ValidationError("The earlier take's comparison was not found in this project.", hint="Start from its Comparison Studio.")
        if base_ref is None or base_ref.video_id != ref.video_id:
            raise ValidationError(
                "Another take must be compared against the same reference video as the earlier take.",
                hint="Choose the same reference video.",
            )
    row = m.Comparison(
        project_id=project_id,
        reference_analysis_id=ref.id,
        performance_analysis_id=perf.id,
        status="queued",
        label=body.label.strip()[:200],
        options=body.options.model_dump(mode="json"),
        engine_version=ANALYSIS_ENGINE_VERSION,
    )
    db.add(row)
    db.commit()
    _submit(db, row, [ref, perf])
    db.refresh(row)
    return comparison_to_schema(row, db)


@router.get("/projects/{project_id}/comparisons", response_model=list[Comparison])
def list_comparisons(project_id: str, db: Session = Depends(db_session)) -> list[Comparison]:
    get_project_or_404(db, project_id)
    rows = db.scalars(
        select(m.Comparison).where(m.Comparison.project_id == project_id).order_by(m.Comparison.created_at.desc())
    )
    return [comparison_to_schema(r, db) for r in rows]


@router.get("/comparisons/{comparison_id}", response_model=ComparisonDetail)
def get_comparison(comparison_id: str, db: Session = Depends(db_session)) -> ComparisonDetail:
    row = get_comparison_or_404(db, comparison_id)
    result = None
    if row.status == "completed" and row.result_path:
        path = get_settings().to_absolute(row.result_path)
        if path is None or not path.is_file():
            # The result file was deleted or moved outside DanceVision: record that, so every view
            # (Studio, workspace list) shows a failed comparison that can be run again.
            log.warning("comparison %s: result file missing (%s); marking it failed", row.id, row.result_path)
            row.status = "failed"
            row.error = "The saved result of this comparison is missing (its file was deleted or moved)."
            row.error_hint = "Run the comparison again — the videos and pose analyses are still there."
            row.result_path = None
            db.commit()
        else:
            result = ComparisonResult.model_validate(json.loads(path.read_text()))
            if result.motion_events is not None and result.motion_events.version >= 2:
                result.motion_events = label_and_pair(result, load_practice(row.project_id, row.id))
    return ComparisonDetail(**comparison_to_schema(row, db).model_dump(), result=result)


def _saved_result(row: m.Comparison) -> ComparisonResult | None:
    if row.status != "completed" or not row.result_path:
        return None
    path = get_settings().to_absolute(row.result_path)
    if path is None or not path.is_file():
        return None
    return ComparisonResult.model_validate(json.loads(path.read_text()))


@router.get("/comparisons/{comparison_id}/take-comparison", response_model=TakeComparison)
def take_comparison(
    comparison_id: str,
    feature: str | None = None,
    start: float | None = None,
    end: float | None = None,
    db: Session = Depends(db_session),
) -> TakeComparison:
    """This take vs the earlier take it is linked to (options.baseline): the same feature, side,
    units and reference interval, on the samples where the reference and both takes are reliable."""
    row = get_comparison_or_404(db, comparison_id)
    link = ComparisonOptions.model_validate(row.options or {}).baseline
    if link is None:
        raise NotFoundError(
            "This comparison is not linked to an earlier take.",
            hint="Upload another take from the Comparison Studio of the comparison you want to improve on.",
        )
    base = db.get(m.Comparison, link.comparison_id)
    if base is None:
        raise NotFoundError("The earlier take's comparison was deleted.", hint="Compare the takes again from the project page.")
    take_res, base_res = _saved_result(row), _saved_result(base)
    if take_res is None or base_res is None:
        raise ConflictError(
            "Both comparisons must be finished to compare the takes.",
            hint="Wait for the comparison to finish (or run it again if it failed).",
        )
    key = feature or link.feature or next((f.feature for f in base_res.findings if not f.suppressed), None) or "arm_elevation_l"
    if key not in base_res.series.features or key not in take_res.series.features:
        raise ValidationError(f"'{key}' is not a measured feature.", hint="Pick one of the charted features.")
    lo = start if start is not None else link.ref_start_s
    hi = end if end is not None else link.ref_end_s
    if lo is None or hi is None:
        t0 = max(base_res.alignment.ref_times_s[0], take_res.alignment.ref_times_s[0])
        t1 = min(base_res.alignment.ref_times_s[-1], take_res.alignment.ref_times_s[-1])
        lo, hi = (t0, t1) if lo is None and hi is None else (lo if lo is not None else t0, hi if hi is not None else t1)
    if hi - lo < 0.2:
        raise ValidationError("The interval to compare is too short.", hint="Choose at least 0.2 s of the reference.")
    return compare_takes(base.id, base_res, row.id, take_res, key, float(lo), float(hi))


def _reference(db: Session, row: m.Comparison) -> tuple[m.PoseAnalysis, m.Video]:
    a = db.get(m.PoseAnalysis, row.reference_analysis_id)
    v = db.get(m.Video, a.video_id) if a is not None else None
    if a is None or v is None or not v.working_path:
        raise NotFoundError("The reference video of this comparison is not available.", hint="Re-upload the reference video.")
    return a, v


@router.get("/comparisons/{comparison_id}/audio-preview", response_model=AudioPreview)
def comparison_audio_preview(
    comparison_id: str,
    offset_s: float = Query(allow_inf_nan=False),
    db: Session = Depends(db_session),
) -> AudioPreview:
    """Waveform excerpt on the auditioned offset, bounded to the shared analysis interval."""
    row = get_comparison_or_404(db, comparison_id)
    ref, ref_video = _reference(db, row)
    perf = db.get(m.PoseAnalysis, row.performance_analysis_id)
    perf_video = db.get(m.Video, perf.video_id) if perf is not None else None
    if perf is None or perf_video is None or not (ref_video.has_audio and perf_video.has_audio):
        return AudioPreview(reference=[], performance=[])
    settings = get_settings()
    ref_path = settings.to_absolute(ref_video.working_path)
    perf_path = settings.to_absolute(perf_video.working_path)
    options = ComparisonOptions.model_validate(row.options or {})
    start = max(ref.segment_start_s, options.section_start_s or 0.0, perf.segment_start_s - offset_s)
    stop = min(ref.segment_end_s, options.section_end_s or ref.segment_end_s, perf.segment_end_s - offset_s, start + 6.0)
    if stop <= start or ref_path is None or perf_path is None:
        return AudioPreview(reference=[], performance=[])
    return AudioPreview(
        reference=audio_preview_peaks(ref_path, start, stop),
        performance=audio_preview_peaks(perf_path, start + offset_s, stop + offset_s),
    )


@router.get("/comparisons/{comparison_id}/beats", response_model=BeatSuggestion)
def comparison_beats(comparison_id: str, db: Session = Depends(db_session)) -> BeatSuggestion:
    """Beat positions suggested from the reference audio (only offered as reliable when clearly rhythmic)."""
    row = get_comparison_or_404(db, comparison_id)
    a, v = _reference(db, row)
    if not v.has_audio:
        return BeatSuggestion(available=False, reliable=False, reason="The reference video has no audio — mark Count 1 and a second beat yourself.")
    path = get_settings().to_absolute(v.working_path)
    if path is None or not path.is_file():
        raise NotFoundError("The reference video file is missing.", hint="Re-upload the reference video.")
    b = track_beats(path, a.segment_start_s, a.segment_end_s, include_waveform=True)
    waveform = None
    if b.waveform and b.waveform_end_s is not None:
        waveform = ReferenceWaveform(start_s=a.segment_start_s, end_s=b.waveform_end_s, peaks=b.waveform)
    return BeatSuggestion(
        available=b.available, reliable=b.reliable, tempo_bpm=b.tempo_bpm, beats_s=b.beats_s,
        confidence=b.confidence, reason=b.reason, waveform=waveform,
    )


def _practice_path(row: m.Comparison):  # noqa: ANN202
    return get_settings().comparison_dir(row.project_id, row.id) / "practice.json"


@router.get("/comparisons/{comparison_id}/practice", response_model=PracticeData)
def get_practice(comparison_id: str, db: Session = Depends(db_session)) -> PracticeData:
    row = get_comparison_or_404(db, comparison_id)
    return load_practice(row.project_id, row.id)


@router.put("/comparisons/{comparison_id}/practice", response_model=PracticeData)
def put_practice(comparison_id: str, body: PracticeData, db: Session = Depends(db_session)) -> PracticeData:
    """Save the 8-count layout and choreography markers with the comparison (practice.json next to the
    result; the result itself is not touched)."""
    row = get_comparison_or_404(db, comparison_id)
    if row.status != "completed" or not row.result_path:
        raise ConflictError("Counts and markers can be saved once the comparison has finished.", hint="Wait for the comparison to finish.")
    _a, v = _reference(db, row)
    limit = float(v.duration_s or 0.0) + 1e-3
    times = [t for t in (body.count1_s, body.spacing_marker_s) if t is not None] + [mk.time_s for mk in body.markers]
    if any(t > limit for t in times):
        raise ValidationError("A count or marker lies after the end of the reference video.", hint="Place it inside the video.")
    if body.count1_s is not None and body.spacing_marker_s is not None and body.spacing_marker_s <= body.count1_s + 0.1:
        raise ValidationError("The second beat must come after Count 1.", hint="Place the second beat marker on a later beat.")
    saved = body.model_copy(update={"updated_at": utcnow()})
    path = _practice_path(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(saved.model_dump_json())
    tmp.replace(path)
    return saved


def _check_no_pending(db: Session, row: m.Comparison) -> None:
    if row.status != "completed" or not row.result_path:
        raise ConflictError("The comparison must be finished first.", hint="Wait for it to finish.")
    pending = db.get(m.Job, row.job_id) if row.job_id else None
    if pending is not None and pending.payload.get("realign") and pending.status in ("queued", "running"):
        raise ConflictError("This comparison is already being re-computed.", hint="Wait for it to finish, then try again.")


@router.post("/comparisons/{comparison_id}/repair", response_model=Comparison)
def repair_tracking(comparison_id: str, body: RepairRequest, db: Session = Depends(db_session)) -> Comparison:
    """Track one side again around a gap from a corrected dancer box. A separate, repaired analysis is
    created (the original stays); the comparison is re-computed with it and keeps its previous result
    at the same link until the new one is saved."""
    row = get_comparison_or_404(db, comparison_id)
    _check_no_pending(db, row)
    base = db.get(m.PoseAnalysis, row.reference_analysis_id if body.side == "reference" else row.performance_analysis_id)
    if base is None or base.status != "completed" or not base.pose_path:
        raise ConflictError("The analysis of that video is not available.", hint="Run the comparison again from the project page.")
    video = get_video_or_404(db, base.video_id)
    x1, y1, x2, y2 = body.box
    if not (0 <= x1 < x2 <= (video.width or 0) + 1 and 0 <= y1 < y2 <= (video.height or 0) + 1) or x2 - x1 < 8 or y2 - y1 < 8:
        raise ValidationError("The dancer box is outside the video.", hint="Draw the box around the dancer on the video.")
    lo, hi = max(base.segment_start_s, body.start_s), min(base.segment_end_s, body.end_s)
    if hi - lo < 0.3 or hi - lo > 30.0 or not (lo - 1e-3 <= body.time_s <= hi + 1e-3):
        raise ValidationError(
            "Choose an interval of 0.3–30 s inside the analysed range that contains the frame with the box.",
            hint="Pick a frame near the gap.",
        )
    cfg = dict(base.config or {})
    # Repair with the tracker the original analysis asked for (SAM 3 mode keeps its identity gate).
    tracker = ((cfg.get("recovery") or {}).get("tracker_requested") or "sam2") if cfg.get("mode") == "thorough" else "sam2"
    cfg.update({
        "mode": "thorough",
        "processing_fps": None if cfg.get("mode") == "thorough" else cfg.get("processing_fps"),
        "recovery": thorough_recovery(has_box=True, tracker=tracker),
        "repair": {"base_analysis_id": base.id, "base_pose_path": base.pose_path, "time_s": round(body.time_s, 3),
                   "box": [round(v, 1) for v in body.box], "start_s": round(lo, 3), "end_s": round(hi, 3)},
    })  # fmt: skip
    key = cache_key(video, cfg)
    done = db.scalars(
        select(m.PoseAnalysis).where(m.PoseAnalysis.video_id == video.id, m.PoseAnalysis.cache_key == key, m.PoseAnalysis.status == "completed")
    ).first()
    repaired = done
    if repaired is None:
        repaired = m.PoseAnalysis(
            video_id=video.id, project_id=video.project_id, status="queued", backend=base.backend, model_name=base.model_name,
            recon3d_backend=base.recon3d_backend, config=cfg, segment_start_s=base.segment_start_s,
            segment_end_s=base.segment_end_s, cache_key=key, pipeline_version=base.pipeline_version,
        )  # fmt: skip
        db.add(repaired)
        db.commit()
        job = get_job_manager().submit(
            "pose_analysis", {"analysis_id": repaired.id}, project_id=video.project_id, target_id=repaired.id,
            message=f"Waiting to repair the tracking of “{video.label}”",
        )  # fmt: skip
        repaired.job_id = job.id
        db.commit()
    _submit(db, row, [repaired], {"options": row.options, "realign": True, "analyses": {body.side: repaired.id}})
    db.refresh(row)
    return comparison_to_schema(row, db)


@router.post("/comparisons/{comparison_id}/use-analysis", response_model=Comparison)
def use_analysis(comparison_id: str, body: UseAnalysisRequest, db: Session = Depends(db_session)) -> Comparison:
    """Re-compute the comparison with another completed analysis of the same video (e.g. back to the
    original tracking after a repair). The previous result stays until the new one is saved."""
    row = get_comparison_or_404(db, comparison_id)
    _check_no_pending(db, row)
    current = db.get(m.PoseAnalysis, row.reference_analysis_id if body.side == "reference" else row.performance_analysis_id)
    other = db.get(m.PoseAnalysis, body.analysis_id)
    if current is None or other is None or other.video_id != current.video_id or other.status != "completed":
        raise ValidationError("That analysis is not a finished analysis of the same video.", hint="Pick another analysis.")
    _submit(db, row, [other], {"options": row.options, "realign": True, "analyses": {body.side: other.id}})
    db.refresh(row)
    return comparison_to_schema(row, db)


# ------------------------------------------------------------------------------ Precision 3D (opt-in)
def _precision_job(db: Session, row: m.Comparison, engine: str) -> m.Job | None:
    q = select(m.Job).where(m.Job.type == "precision3d", m.Job.target_id == row.id).order_by(m.Job.created_at.desc())
    return next((j for j in db.scalars(q) if (j.payload or {}).get("engine", "mediapipe") == engine), None)


def _precision_state(db: Session, row: m.Comparison, engine: str = "mediapipe") -> Precision3DState:
    res = _saved_result(row)
    ready, why = music_clock(res)
    job_row = _precision_job(db, row, engine)
    job = Job.model_validate(job_row) if job_row is not None else None
    path = get_settings().comparison_dir(row.project_id, row.id) / result_file(engine)
    result = None
    if path.is_file():
        try:
            result = Precision3DResult.model_validate_json(path.read_text())
        except Exception:  # noqa: BLE001 — an unreadable result is reported as absent, never half-shown
            log.warning("comparison %s: unreadable precision3d.json", row.id, exc_info=True)
    practice = load_practice(row.project_id, row.id)
    if result is not None and result.event_rotations is not None:
        rotations = result.event_rotations
        if res is None or rotations.comparison_generated_at != res.generated_at:
            result.event_rotations = None
        else:
            events = label_and_pair(res, practice)
            if events is not None:
                result.event_rotations = pair_event_rotations(rotations, events)
    analysis_jobs: dict[str, str | None] = {}
    for side, aid in ((job.payload.get("analyses") or {}) if job is not None else {}).items():
        a = db.get(m.PoseAnalysis, aid)
        analysis_jobs[side] = a.job_id if a is not None else None
    return Precision3DState(
        engine=engine, ready=ready, blocked_reason=why, job=job, analysis_jobs=analysis_jobs, result=result,
        stale=bool(result is not None and res is not None and result.alignment_key != alignment_key(res)),
        counts_changed=bool(result is not None and result.counts.practice != practice_inputs(practice)),
        backends=[Motion3DBackend(**b) for b in motion3d_status()],
    )  # fmt: skip


@router.get("/comparisons/{comparison_id}/precision3d", response_model=Precision3DState)
def get_precision3d(comparison_id: str, engine: Engine3D = "mediapipe", db: Session = Depends(db_session)) -> Precision3DState:
    return _precision_state(db, get_comparison_or_404(db, comparison_id), engine)


@router.post("/comparisons/{comparison_id}/precision3d", response_model=Precision3DState, status_code=status.HTTP_202_ACCEPTED)
def start_precision3d(comparison_id: str, body: Precision3DRequest | None = None, db: Session = Depends(db_session)) -> Precision3DState:
    """Opt-in Precision 3D: Thorough + Heavy pose analysis of both videos (the same model and settings;
    completed analyses are reused, so the reference is analysed once for all takes), then the estimated
    3D comparison on the confirmed music clock with the chosen engine — MediaPipe Heavy world landmarks,
    or GVHMR run in its isolated environment on the same frames and tracked dancer boxes. Runs in the
    background; GET reports progress. Each engine keeps its own saved result."""
    engine = (body or Precision3DRequest()).engine
    row = get_comparison_or_404(db, comparison_id)
    res = _saved_result(row)
    ok, why = music_clock(res)
    if not ok:
        raise ConflictError(why or "No confirmed music sync.", hint="Confirm the music sync in the Studio (Music sync), then start Precision 3D.")
    if engine == "gvhmr":
        gv = {b["id"]: b for b in motion3d_status()}["gvhmr"]
        if not gv["available"]:
            raise ConflictError("GVHMR is not set up on this computer.", hint="Missing: " + "; ".join(gv["missing"]))
    current = _precision_job(db, row, engine)
    if current is not None and current.status in ("queued", "running"):
        return _precision_state(db, row, engine)
    prefs = get_preferences(db)
    chosen: dict[str, m.PoseAnalysis] = {}
    for side, aid in (("reference", row.reference_analysis_id), ("performance", row.performance_analysis_id)):
        a = db.get(m.PoseAnalysis, aid)
        if a is None:
            raise ConflictError(f"The {side} analysis of this comparison was deleted.", hint="Start a new comparison from the project page.")
        cfg = a.config or {}
        if a.status == "completed" and cfg.get("mode") == "thorough" and cfg.get("variant") == "heavy":
            chosen[side] = a
            continue
        video = get_video_or_404(db, a.video_id)
        spec = AnalysisCreate(mode="thorough", variant="heavy", start_s=a.segment_start_s, end_s=a.segment_end_s)
        chosen[side], _ = request_analysis(db, video, spec, prefs)
    deps = [a.job_id for a in chosen.values() if a.status != "completed" and a.job_id]
    get_job_manager().submit(
        "precision3d", {"comparison_id": row.id, "engine": engine, "analyses": {k: a.id for k, a in chosen.items()}},
        project_id=row.project_id, target_id=row.id, depends_on=deps,
        message="Waiting for the Thorough + Heavy pose analysis" if deps else "Waiting to build the 3D comparison",
    )  # fmt: skip
    return _precision_state(db, row, engine)


@router.patch("/comparisons/{comparison_id}", response_model=Comparison)
def update_comparison(comparison_id: str, body: ComparisonUpdate, db: Session = Depends(db_session)) -> Comparison:
    row = get_comparison_or_404(db, comparison_id)
    if body.label is not None:
        row.label = body.label.strip()[:200]
    if body.notes is not None:
        row.notes = body.notes
    db.commit()
    return comparison_to_schema(row, db)


@router.post("/comparisons/{comparison_id}/realign", response_model=Comparison)
def realign_comparison(comparison_id: str, body: ComparisonRealign, db: Session = Depends(db_session)) -> Comparison:
    row = get_comparison_or_404(db, comparison_id)
    if row.status in ("queued", "running"):
        raise ConflictError("This comparison is still running.", hint="Wait for it to finish, then re-align.")
    analyses = [db.get(m.PoseAnalysis, row.reference_analysis_id), db.get(m.PoseAnalysis, row.performance_analysis_id)]
    if any(a is None or a.status != "completed" for a in analyses):
        raise ConflictError(
            "The pose analyses of this comparison are not available.",
            hint="Start a new comparison from the project page.",
        )
    if row.status == "completed" and row.result_path:
        # Keep the saved result (and the link) until the re-aligned result has been written; if the
        # re-alignment fails, the previous result stays and the failure is reported as pending_realign.
        pending = db.get(m.Job, row.job_id) if row.job_id else None
        if pending is not None and pending.payload.get("realign") and pending.status in ("queued", "running"):
            raise ConflictError("This comparison is already being re-aligned.", hint="Wait for it to finish, then try again.")
        _submit(db, row, [a for a in analyses if a is not None], {"options": body.options.model_dump(mode="json"), "realign": True})
        db.refresh(row)
        return comparison_to_schema(row, db)
    storage.delete_comparison_files(row)
    row.options = body.options.model_dump(mode="json")
    row.status = "queued"
    row.summary = None
    row.result_path = None
    row.warnings = []
    row.error = row.error_hint = None
    row.completed_at = None
    db.commit()
    _submit(db, row, [a for a in analyses if a is not None])
    db.refresh(row)
    return comparison_to_schema(row, db)


@router.delete("/comparisons/{comparison_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_comparison(comparison_id: str, db: Session = Depends(db_session)) -> Response:
    row = get_comparison_or_404(db, comparison_id)
    cancel_jobs_for(target_ids=[row.id])
    path = storage.comparison_dir(row)
    db.delete(row)
    db.commit()
    storage.remove_paths([path])
    return Response(status_code=status.HTTP_204_NO_CONTENT)
