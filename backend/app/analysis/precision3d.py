"""Precision 3D (opt-in) job: estimated single-camera 3D comparison of one reference and one dancer
video on the comparison's confirmed music clock.

Inputs: the completed comparison (its music-clock pairing ``alignment.expected_perf_times_s``, mirror
decision and 8-count layout) and one Thorough + Heavy pose analysis per video — the same model and
settings on both clips (SAM 2-guided crops where a dancer box was drawn, retries of weak spans).
Each analysis gets a cached ``motion3d.npz`` (+ ``motion3d_job.json``, the inputs a future GPU worker
needs to run another 3D model on exactly the same frames and crops), so the reference is computed
once and reused for later takes. The result is ``precision3d.json`` (MediaPipe) or
``precision3d_gvhmr.json`` (GVHMR, run by backend/engines/gvhmr/worker.py in its isolated environment)
next to the comparison result.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import time
from importlib import metadata
from typing import Any

import numpy as np

from app.analysis.beats import beat_grid, load_practice, track_beats
from app.analysis.compare3d import compare3d
from app.analysis.motion_event_rotation import measure_event_rotations
from app.core.config import get_settings
from app.core.errors import AppError
from app.database import models as m
from app.database.models import utcnow
from app.database.session import session_scope
from app.schemas.comparison import ComparisonResult, PracticeData
from app.schemas.precision3d import Precision3DResult
from app.services.jobs import JobContext, JobManager
from app.vision.flip3d import FLIP_PAD, flip_test
from app.vision.gvhmr_engine import run_gvhmr
from app.vision.motion3d import (
    F_IDENTITY,
    F_LOST,
    F_OCCLUDED,
    F_RECOVERED,
    LIMBS,
    Motion3D,
    build_motion3d,
    job_spec,
)
from app.vision.pose.sequence import PoseSequence
from app.vision.pose.skeleton import J

log = logging.getLogger("dancevision.precision3d")

RESULT_FORMAT = "dancevision.precision3d/1"
MOTION_VERSION = "2"  # bump when build_motion3d changes: cached motion3d.npz files are then rebuilt (2: flip test)
MODEL_ID = "mediapipe_heavy_world"
MODEL_NAME = "MediaPipe Pose Landmarker Heavy — world landmarks"
SIDE_LIKE = ("side", "three_quarter")
COVERAGE_JOINTS = ("left_knee", "right_knee", "left_ankle", "right_ankle", "left_wrist", "right_wrist", "left_elbow", "right_elbow")


# ------------------------------------------------------------------------------ music clock
def music_clock(res: ComparisonResult | None) -> tuple[bool, str | None]:
    """Precision 3D pairs moments by the music, so it needs a known offset: confirmed by the user,
    from a confident audio match, or the same recording."""
    if res is None:
        return False, "The comparison must be finished first."
    t = res.summary.timing
    if t.needs_confirmation:
        return False, "The music sync is ambiguous — confirm the offset in Music sync first."
    if t.offset_source in ("trim", "motion") or not res.alignment.expected_perf_times_s:
        return False, "There is no confirmed music sync — confirm the offset (or mark the beats) in Music sync first."
    if len(res.alignment.expected_perf_times_s) != len(res.alignment.ref_times_s):
        return False, "The music-clock pairing is incomplete — re-align the comparison."
    return True, None


def alignment_key(res: ComparisonResult) -> str:
    a = res.alignment
    key = {
        "ref": [round(v, 3) for v in a.ref_times_s],
        "exp": [round(v, 3) for v in a.expected_perf_times_s],
        "mirror": res.summary.mirror_used,
    }
    return hashlib.sha256(json.dumps(key).encode()).hexdigest()[:16]


def practice_inputs(p: PracticeData) -> dict[str, Any]:
    return {"count1_s": p.count1_s, "spacing_marker_s": p.spacing_marker_s, "spacing_beats": p.spacing_beats, "beat_source": p.beat_source}


# ------------------------------------------------------------------------------ 3D motion per analysis (cached)
def _sha256(path) -> str | None:  # noqa: ANN001
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def model_info(a: m.PoseAnalysis) -> dict[str, Any]:
    cfg = a.config or {}
    task = get_settings().models_dir / "mediapipe" / f"pose_landmarker_{cfg.get('variant', 'heavy')}.task"
    try:
        mp_version = metadata.version("mediapipe")
    except metadata.PackageNotFoundError:
        mp_version = None
    return {
        "id": MODEL_ID if cfg.get("variant") == "heavy" else f"mediapipe_{cfg.get('variant')}_world",
        "name": MODEL_NAME if cfg.get("variant") == "heavy" else f"MediaPipe Pose Landmarker {cfg.get('variant')} — world landmarks",
        "variant": cfg.get("variant"),
        "model_file": task.name,
        "model_sha256": _sha256(task),
        "mediapipe_version": mp_version,
        "pose_pipeline_version": a.pipeline_version,
        "tracking": {"mode": cfg.get("mode", "standard"), "guide": (cfg.get("recovery") or {}).get("guide")},
        "analysis_id": a.id,
    }


ENGINES = ("mediapipe", "gvhmr")
GVHMR_MOTION_VERSION = "gvhmr-1"


def result_file(engine: str) -> str:
    """Saved result per engine; MediaPipe keeps its original file name (existing results stay valid)."""
    return "precision3d.json" if engine == "mediapipe" else f"precision3d_{engine}.json"


def motion_for(a: m.PoseAnalysis, v: m.Video, engine: str = "mediapipe", progress=None, check_cancelled=None) -> tuple[Motion3D, bool]:  # noqa: ANN001
    if engine == "gvhmr":
        return _motion_gvhmr(a, v, progress=progress, check_cancelled=check_cancelled)
    return _motion_mediapipe(a, v, progress=progress, check_cancelled=check_cancelled)


def _load_pose(a: m.PoseAnalysis, v: m.Video) -> PoseSequence:
    pose_path = get_settings().to_absolute(a.pose_path)
    if pose_path is None or not pose_path.is_file():
        raise AppError(f"The pose data of “{v.label}” is missing.", hint="Run Precision 3D again to re-analyse the video.")
    return PoseSequence.load(pose_path)


def _motion_gvhmr(a: m.PoseAnalysis, v: m.Video, progress=None, check_cancelled=None) -> tuple[Motion3D, bool]:  # noqa: ANN001
    """GVHMR on the same frames and the same tracked dancer boxes as the Thorough analysis (run by the
    worker in GVHMR's isolated environment), with the flip test; cached per analysis."""
    settings = get_settings()
    d = settings.analysis_dir(a.project_id, a.id)
    path = d / "motion3d_gvhmr.npz"
    if path.is_file():
        try:
            mo = Motion3D.load(path)
            if mo.meta.get("motion_version") == GVHMR_MOTION_VERSION and mo.meta.get("analysis_id") == a.id:
                return mo, True
        except Exception:  # noqa: BLE001 — a damaged cache is rebuilt, never trusted
            log.warning("analysis %s: unreadable motion3d_gvhmr.npz; rebuilding", a.id, exc_info=True)
    seq = _load_pose(a, v)
    d.mkdir(parents=True, exist_ok=True)
    spec = job_spec(v, a, seq, "gvhmr")
    job_path = d / "gvhmr_job.json"
    tmp = d / "gvhmr_job.json.tmp"
    tmp.write_text(json.dumps(spec))
    tmp.replace(job_path)
    raw_path = d / "gvhmr_raw.npz"
    manifest = run_gvhmr(job_path, raw_path, progress=(lambda f, _stage: progress(f)) if progress else None, check_cancelled=check_cancelled)
    with np.load(raw_path, allow_pickle=False) as z:
        fi, joints, observed = z["frame_indices"], z["joints"], z["observed"]
        joints_flip = z["joints_flip"] if "joints_flip" in z.files else None
        pelvis = z["pelvis_world"] if "pelvis_world" in z.files else None
    keep = np.isin(seq.frame_indices, fi)
    if int(keep.sum()) != len(fi):
        raise AppError("The GVHMR result does not match the analysed frames.", hint="Run Precision 3D again.")
    sub = seq._select(keep)
    conf = np.where(observed[:, None], 1.0, 0.0).astype(np.float32) * np.ones((1, joints.shape[1]), np.float32)  # interpolated boxes: not observed
    sub = dataclasses.replace(sub, kp3d=joints.astype(np.float32), conf3d=conf, provided_3d=np.ones(joints.shape[1], bool), source_3d="gvhmr")
    mo = build_motion3d(sub, quality=a.quality, model=manifest, flip=(joints_flip, conf) if joints_flip is not None else None)
    if pelvis is not None and np.isfinite(pelvis).all():
        mo.floor_xz_m = np.where(observed[:, None], pelvis[:, [0, 2]], np.nan).astype(np.float32)
    mo.meta.update({"motion_version": GVHMR_MOTION_VERSION, "analysis_id": a.id, "video_id": v.id, "built_at": utcnow().isoformat(),
                    "floor": "world trajectory from GVHMR (gravity-aligned; camera rotation from SimpleVO); estimated"})  # fmt: skip
    mo.meta["flip_test"] = {**(mo.meta.get("flip_test") or {}), "method": "GVHMR on the horizontally mirrored video, mirrored back",
                            "frames_tried": int(len(fi)), "frames_matched": int(len(fi)) if joints_flip is not None else 0,
                            "seconds": (manifest.get("timings_s") or {}).get("total")}  # fmt: skip
    mo.save(path)
    return mo, False


def _motion_mediapipe(a: m.PoseAnalysis, v: m.Video, progress=None, check_cancelled=None) -> tuple[Motion3D, bool]:  # noqa: ANN001
    """The analysis's 3D motion (with the flip test), built once and cached next to its pose file."""
    settings = get_settings()
    d = settings.analysis_dir(a.project_id, a.id)
    path = d / "motion3d.npz"
    if path.is_file():
        try:
            mo = Motion3D.load(path)
            if mo.meta.get("motion_version") == MOTION_VERSION and mo.meta.get("analysis_id") == a.id:
                return mo, True
        except Exception:  # noqa: BLE001 — a damaged cache is rebuilt, never trusted
            log.warning("analysis %s: unreadable motion3d.npz; rebuilding", a.id, exc_info=True)
    pose_path = settings.to_absolute(a.pose_path)
    if pose_path is None or not pose_path.is_file():
        raise AppError(f"The pose data of “{v.label}” is missing.", hint="Run Precision 3D again to re-analyse the video.")
    seq = PoseSequence.load(pose_path)
    if seq.kp3d is None:
        raise AppError(f"The analysis of “{v.label}” has no 3D landmarks.", hint="Run Precision 3D again to re-analyse the video.")
    video_path = settings.to_absolute(v.working_path)
    if video_path is None or not video_path.is_file():
        raise AppError(f"The video file of “{v.label}” is missing.", hint="Re-upload the video.")
    flip = flip_test(seq, video_path, int(v.width or 0), int(v.height or 0), float(v.fps or 30.0),
                     (a.config or {}).get("variant", "heavy"), progress=progress, check_cancelled=check_cancelled)  # fmt: skip
    if flip.frames_decoded < flip.frames_tried:
        raise AppError(f"Only {flip.frames_decoded} of {flip.frames_tried} frames of “{v.label}” could be decoded for the flip test.",
                       hint="Re-upload the video, then run Precision 3D again.")  # fmt: skip
    mo = build_motion3d(seq, quality=a.quality, model=model_info(a), flip=(flip.kp3d, flip.conf3d))
    mo.meta.update({"motion_version": MOTION_VERSION, "analysis_id": a.id, "video_id": v.id, "built_at": utcnow().isoformat()})
    mo.meta["flip_test"] = {**(mo.meta.get("flip_test") or {}), "frames_tried": flip.frames_tried, "frames_matched": flip.frames_matched,
                            "seconds": flip.seconds, "infer_ms_median": flip.infer_ms_median, "crop": f"square, {FLIP_PAD} x the tracked box"}  # fmt: skip
    d.mkdir(parents=True, exist_ok=True)
    mo.save(path)
    spec = job_spec(v, a, seq, MODEL_ID)
    tmp = d / "motion3d_job.json.tmp"
    tmp.write_text(json.dumps(spec))
    tmp.replace(d / "motion3d_job.json")
    return mo, False


def side_summary(mo: Motion3D, lo: float, hi: float) -> dict[str, Any]:
    w = (mo.timestamps >= lo - 1e-6) & (mo.timestamps <= hi + 1e-6)
    n = int(w.sum())
    if n == 0:
        return {"frames": 0, "pose_fraction": 0.0, "full_limbs_fraction": 0.0, "occluded_fraction": 0.0,
                "identity_uncertain_fraction": 0.0, "recovered_fraction": 0.0, "joint_coverage": {}}  # fmt: skip
    fl = mo.flags[w]
    limbs = [J(x) for x in LIMBS]
    ok = (fl & (F_IDENTITY | F_LOST)) == 0

    def frac(mask: np.ndarray) -> float:
        return round(float(mask.mean()), 4)

    return {
        "frames": n,
        "pose_fraction": frac((fl & F_LOST) == 0),
        "full_limbs_fraction": frac(mo.valid[w][:, limbs].all(axis=1) & ok),
        "occluded_fraction": frac((fl & F_OCCLUDED) > 0),
        "identity_uncertain_fraction": frac((fl & F_IDENTITY) > 0),
        "recovered_fraction": frac((fl & F_RECOVERED) > 0),
        "joint_coverage": {j: frac(mo.valid[w][:, J(j)] & ok) for j in COVERAGE_JOINTS},
    }


def _view(dominant_2d: str | None, dominant_3d: str | None) -> str:
    """Conservative view: side-like only when the image-based (2D) and the 3D estimates agree."""
    a, b = dominant_2d or "unknown", dominant_3d or "unknown"
    if a in SIDE_LIKE and b in SIDE_LIKE:
        return a if a == b else "three_quarter"
    for v in (a, b):
        if v in ("frontal", "back"):
            return v
    return "unknown" if a == "unknown" and b == "unknown" else (a if a not in SIDE_LIKE else b)


# ------------------------------------------------------------------------------ job
def run_precision3d(ctx: JobContext, payload: dict) -> dict:
    cid = payload["comparison_id"]
    engine = payload.get("engine", "mediapipe")
    if engine not in ENGINES:
        raise AppError(f"Unknown 3D engine '{engine}'.", hint="Use mediapipe or gvhmr.")
    settings = get_settings()
    t_start = time.monotonic()
    ctx.progress(0.02, "Loading the comparison")
    with session_scope() as s:
        row = s.get(m.Comparison, cid)
        if row is None:
            raise AppError("The comparison was deleted.")
        if row.status != "completed" or not row.result_path:
            raise AppError("The comparison has no result.", hint="Wait for the comparison to finish, then start Precision 3D again.")
        res_path = settings.to_absolute(row.result_path)
        if res_path is None or not res_path.is_file():
            raise AppError("The comparison result is missing.", hint="Run the comparison again.")
        project_id = row.project_id
        ref_cmp = s.get(m.PoseAnalysis, row.reference_analysis_id)
        sides: dict[str, tuple[m.PoseAnalysis, m.Video]] = {}
        for side in ("reference", "performance"):
            a = s.get(m.PoseAnalysis, payload["analyses"][side])
            if a is None or a.status != "completed" or not a.pose_path:
                state = "missing" if a is None else a.status
                raise AppError(f"The Thorough + Heavy {side} analysis is not available ({state}).",
                               hint=(a.error_hint if a is not None and a.error_hint else "Start Precision 3D again."))  # fmt: skip
            v = s.get(m.Video, a.video_id)
            if v is None:
                raise AppError(f"The {side} video was deleted.")
            s.expunge(a)
            s.expunge(v)
            sides[side] = (a, v)
        ref_video = sides["reference"][1]
        beat_range = (ref_cmp.segment_start_s, ref_cmp.segment_end_s) if ref_cmp is not None else (sides["reference"][0].segment_start_s, sides["reference"][0].segment_end_s)
    res = ComparisonResult.model_validate(json.loads(res_path.read_text()))
    ok, why = music_clock(res)
    if not ok:
        raise AppError(why or "No confirmed music clock.", hint="Confirm the music sync in the Studio, then start Precision 3D again.")
    ctx.check_cancelled()

    # 3D motion per video (cached per analysis: the reference is reused for later takes)
    runtime: dict[str, float] = {}
    motions: dict[str, Motion3D] = {}
    cached: dict[str, bool] = {}
    for i, side in enumerate(("reference", "performance")):
        a, v = sides[side]
        who = "reference" if side == "reference" else "your video"
        stage = f"GVHMR 3D motion: {who}" if engine == "gvhmr" else f"Flip test and 3D motion: {who}"
        ctx.progress(0.05 + 0.32 * i, stage)
        t0 = time.monotonic()
        motions[side], cached[side] = motion_for(
            a, v, engine, progress=lambda f, i=i, stage=stage: ctx.progress(0.05 + 0.32 * (i + f), stage), check_cancelled=ctx.check_cancelled
        )
        runtime[f"{side}_motion"] = round(time.monotonic() - t0, 3)
        ctx.check_cancelled()

    # The same engine, code and weights on both clips (what actually ran, from each motion's own record).
    ref_model, perf_model = motions["reference"].meta.get("model", {}), motions["performance"].meta.get("model", {})
    if engine == "gvhmr":
        same = ref_model.get("engine") == perf_model.get("engine") == "gvhmr" and ref_model.get("checkpoints") == perf_model.get("checkpoints")
        if not same:
            raise AppError("The two videos were not reconstructed with the same GVHMR model and weights.", hint="Run Precision 3D again.")

    # 8-count layout: the Studio's beats (saved Count 1 / spacing, or reliable audio beats)
    ctx.progress(0.7, "Placing the 8-counts")
    practice = load_practice(project_id, cid)
    audio = res.alignment.beats_ref_s
    t0 = time.monotonic()
    if audio is None and practice.beat_source == "audio" and ref_video.has_audio:
        vpath = settings.to_absolute(ref_video.working_path)
        if vpath is not None and vpath.is_file():
            b = track_beats(vpath, beat_range[0], beat_range[1])
            audio = b.beats_s if b.reliable else None
    runtime["beats"] = round(time.monotonic() - t0, 3)
    times = res.series.times_s or res.alignment.ref_times_s
    grid = beat_grid(practice, audio, times[0], times[-1])
    beats = list(grid["beats"])
    if beats:
        beats.append(beats[-1] + grid["period"])  # closes the last count
    ctx.check_cancelled()

    # Compare on the music clock
    ctx.progress(0.8, "Comparing on the music clock")
    t0 = time.monotonic()
    view_2d = res.summary.camera_views or {}
    view_3d = {side: ((a.quality or {}).get("camera_view") or {}).get("dominant") for side, (a, _v) in sides.items()}
    views = {side: _view(view_2d.get(side), view_3d.get(side)) for side in sides}
    out = compare3d(
        motions["reference"], motions["performance"], res.alignment.ref_times_s, res.alignment.expected_perf_times_s,
        views, res.summary.mirror_used, beats or None,
    )  # fmt: skip
    runtime["compare"] = round(time.monotonic() - t0, 3)

    a_ref = res.alignment
    lo_r, hi_r = a_ref.ref_times_s[0], a_ref.ref_times_s[-1]
    lo_p, hi_p = min(a_ref.expected_perf_times_s), max(a_ref.expected_perf_times_s)
    side_out = {}
    warnings: list[str] = []
    for side, (lo, hi) in (("reference", (lo_r, hi_r)), ("performance", (lo_p, hi_p))):
        a, v = sides[side]
        summ = side_summary(motions[side], lo, hi)
        ft = motions[side].meta.get("flip_test") or {}
        summ["flip_matched_fraction"] = round(ft.get("frames_matched", 0) / max(1, ft.get("frames_tried", 0)), 4) if ft else 0.0
        summ["flip_seconds"] = ft.get("seconds")
        # The tracker that actually ran (a SAM 3 request may have fallen back to SAM 2.1).
        ran = (((a.quality or {}).get("recovery")) or {}).get("guide_used")
        side_out[side] = {
            "analysis_id": a.id, "video_id": v.id, "label": v.label, "model": a.model_name,
            "guide": ran or ((a.config or {}).get("recovery") or {}).get("guide"), "view": views[side],
            "view_2d": view_2d.get(side), "view_3d": view_3d.get(side), "analysis_seconds": a.processing_time_s,
            "motion_cached": cached[side], **summ,
        }  # fmt: skip
        if summ["identity_uncertain_fraction"] > 0.05:
            warnings.append(f"The {side} dancer's identity is uncertain in {summ['identity_uncertain_fraction']:.0%} of the compared frames (another person overlapping or a sudden tracking jump); those frames are left out.")
        if summ["full_limbs_fraction"] < 0.6:
            warnings.append(f"Only {summ['full_limbs_fraction']:.0%} of the {side} frames show all limbs reliably (occlusion or limbs out of view); 3D feedback there is limited.")
    guides = {side: side_out[side]["guide"] for side in side_out}
    if guides["reference"] != guides["performance"]:
        warnings.append(
            f"The dancers were followed differently (reference: {guides['reference']}, yours: {guides['performance']}) — "
            "draw a dancer box on both videos and use the same tracker so both are followed with the same settings."
        )
    for side in ("reference", "performance"):
        for w in motions[side].meta.get("model", {}).get("warnings") or []:
            warnings.append(f"{'Reference' if side == 'reference' else 'Your video'} ({engine}): {w}")
    hidden = [x["label"] for x in out["metrics"] if x["reliability"] == "hidden"]
    if hidden:
        warnings.append("Not enough reliable 3D coverage for: " + ", ".join(hidden) + ".")
    t = res.summary.timing
    rotations = measure_event_rotations(
        res, motions["reference"], motions["performance"],
        {metric["key"] for metric in out["metrics"] if metric["reliability"] == "numeric"},
    )
    result = {
        "format": RESULT_FORMAT,
        "generated_at": utcnow(),
        "estimated": True,
        "engine": engine,
        "model": {**ref_model, "performance_model_id": perf_model.get("id"), "performance_devices": perf_model.get("devices")},
        "clock": {"offset_source": t.offset_source, "confirmation": t.confirmation, "global_offset_s": t.global_offset_s,
                  "offset_confidence": t.offset_confidence, "timing_available": t.available},  # fmt: skip
        "alignment_key": alignment_key(res),
        "mirror_used": res.summary.mirror_used,
        "views": out["views"],
        "sides": side_out,
        "metrics": out["metrics"],
        "correction": out["correction"],
        "corrections": out["corrections"],
        "no_correction_reason": out["no_correction_reason"],
        "replay": out["replay"],
        "floor": out["floor"],
        "event_rotations": rotations,
        "coverage": out["coverage"],
        "counts": {"count1_s": grid["count1"], "period_s": round(grid["period"], 4), "source": grid["source"],
                   "beats": [round(b, 3) for b in grid["beats"]], "practice": practice_inputs(practice)},  # fmt: skip
        "runtime_s": {**runtime, "total": round(time.monotonic() - t_start, 3)},
        "warnings": warnings,
    }
    model = Precision3DResult.model_validate(result)
    ctx.progress(0.95, "Saving")
    out_dir = settings.comparison_dir(project_id, cid)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = result_file(engine)
    tmp = out_dir / f"{name}.tmp"
    tmp.write_text(model.model_dump_json())
    tmp.replace(out_dir / name)
    c = out["correction"]
    return {"comparison_id": cid, "engine": engine, "correction": c["text"] if c else None, "seconds": result["runtime_s"]["total"]}


def register(manager: JobManager) -> None:
    # Compute lane: the flip test runs the pose model (one inference job at a time).
    manager.register("precision3d", run_precision3d, lane="compute")
