"""Create (or reuse) pose analyses.

``request_analysis`` is the single entry point used by the analyses API and by comparisons that
are created from video ids. Identical requests (same video content, segment, model, sampling and
dancer selection) reuse the cached completed analysis or the one already queued/running.
"""

from __future__ import annotations

import hashlib
import json

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import POSE_PIPELINE_VERSION
from app.core.errors import ConflictError, ModelUnavailableError, ValidationError
from app.database import models as m
from app.schemas.analysis import AnalysisCreate
from app.schemas.settings import UserPreferences
from app.services.jobs import get_job_manager
from app.services.storage import analysis_dir, remove_path
from app.vision.identity_gate import DEFAULT_GATE, DEFAULT_JUMP_CHECK
from app.vision.registry import get_registry
from app.vision.sam2_guide import SAM2_GUIDE_VERSION, sam2_status
from app.vision.sam3_engine import cache_pin, sam3_status
from app.vision.thorough import DEFAULT_RECOVERY, JOINT_RECOVERY_VERSION

MIN_SEGMENT_S = 0.5
EPS = 1e-3
THOROUGH_DEFAULT_VARIANT = "heavy"
TRACKERS = ("sam2", "sam3")


def thorough_recovery(has_box: bool, tracker: str = "sam2") -> dict:
    """Thorough settings for the chosen mask tracker. "sam2" (the default) adds the jump check to its
    earlier settings. "sam3" asks for SAM 3 plus the identity gate; whether SAM 3 can actually run is
    decided by the job, which falls back to SAM 2.1 (Heavy stays) and records the reason."""
    recovery = dict(DEFAULT_RECOVERY)
    if tracker == "sam3":
        recovery["tracker_requested"] = "sam3"
        if has_box:
            recovery.update(guide="sam3", guide_reason=None, joint_recovery_version=JOINT_RECOVERY_VERSION,
                            identity_gate=dict(DEFAULT_GATE))  # fmt: skip
        else:
            recovery["guide_reason"] = "SAM 3 follows the dancer from the box you draw — no box was drawn."
        return recovery
    sam_ok, sam_why = sam2_status()
    if sam_ok and has_box:
        # jump_check: SAM 2.1's jump flags are judged against the last trusted mask, so one fast move
        # cannot switch mask guidance off for the rest of the clip (default since 2026-12-01).
        recovery.update(guide="sam2", guide_reason=None, joint_recovery_version=JOINT_RECOVERY_VERSION,
                        jump_check=dict(DEFAULT_JUMP_CHECK))  # fmt: skip
    else:
        recovery["guide_reason"] = sam_why or "SAM 2 follows the dancer from the box you draw — no box was drawn."
    return recovery


def fell_back_from_sam3(row: m.PoseAnalysis) -> bool:
    """A completed SAM 3 request whose job had to use another tracker."""
    if ((row.config or {}).get("recovery") or {}).get("guide") != "sam3":
        return False
    used = (((row.quality or {}).get("recovery")) or {}).get("guide_used")
    return used is not None and used != "sam3"


def effective_config(video: m.Video, body: AnalysisCreate, prefs: UserPreferences) -> dict:
    backend = body.backend or prefs.pose_backend
    if backend != "mediapipe":
        raise ModelUnavailableError(
            f"The '{backend}' pose backend is not available in this release.",
            hint="Use MediaPipe (the default).",
        )
    if body.segmentation_id:
        raise ValidationError(
            "SAM 2 segmentation is not available in this release.",
            hint="Draw a box around the dancer on the video instead.",
        )
    recon3d = body.recon3d or "mediapipe_world"
    if recon3d == "sam3d_body":
        raise ModelUnavailableError(
            "SAM 3D Body is not available in this release.", hint="Use MediaPipe's estimated 3D landmarks."
        )
    mode = body.mode or "standard"
    variant = body.variant or (THOROUGH_DEFAULT_VARIANT if mode == "thorough" else prefs.mediapipe_variant)
    if variant not in ("lite", "full", "heavy"):
        raise ValidationError(
            f"Unknown MediaPipe model variant '{variant}'.", hint="Use lite, full or heavy."
        )
    tracker = body.tracker or "sam2"
    if tracker == "sam3" and mode != "thorough":
        raise ValidationError("SAM 3 tracking is part of Thorough Analysis.", hint="Turn on Thorough analysis to use SAM 3.")
    if tracker == "sam3" and variant != THOROUGH_DEFAULT_VARIANT:
        raise ValidationError(
            "SAM 3 tracking runs with MediaPipe Heavy.",
            hint="Leave the model unset (Heavy is the Thorough default), or use SAM 2.1 for model comparisons.",
        )

    duration = video.duration_s or 0.0
    start = body.start_s if body.start_s is not None else (video.trim_start_s or 0.0)
    end = (
        body.end_s
        if body.end_s is not None
        else (video.trim_end_s if video.trim_end_s is not None else duration)
    )
    if start < -EPS or end > duration + EPS or end - start < MIN_SEGMENT_S - EPS:
        raise ValidationError(
            f"Invalid analysis range {start:.2f}–{end:.2f} s for a {duration:.2f} s video.",
            hint=f"Choose a range of at least {MIN_SEGMENT_S} s inside the video.",
        )
    fps = float(video.fps or 30.0)
    processing_fps = body.processing_fps or prefs.processing_fps
    if mode == "thorough":
        processing_fps = None  # every frame of the normalised working video, also above 30 fps
    elif processing_fps is None or processing_fps >= fps:
        processing_fps = None if fps <= 30.5 else 30.0  # every frame up to 30 fps
    selection = video.dancer_selection
    if selection is not None:
        t = float(selection.get("time_s", 0.0))
        if t < start - EPS or t > end + EPS:
            raise ValidationError(
                f"The dancer was selected at {t:.2f} s, outside the analyzed range {start:.2f}–{end:.2f} s.",
                hint="Draw the dancer box again on a frame inside the trimmed range.",
            )
    cfg = {
        "backend": "mediapipe",
        "variant": variant,
        "recon3d": recon3d,
        "segment": [round(max(0.0, start), 6), round(min(duration, end), 6)],
        "processing_fps": processing_fps,
        "dancer_selection": selection,
        "device": "cpu",
    }
    if mode == "thorough":
        # Standard analyses keep exactly their previous configuration (and cache key).
        cfg["mode"] = "thorough"
        cfg["recovery"] = thorough_recovery(bool(selection and selection.get("box")), tracker)
    return cfg


def cache_key(video: m.Video, cfg: dict) -> str:
    sel = cfg.get("dancer_selection")
    key = {
        "video_sha256": video.sha256,
        "working": [video.fps, video.frame_count, video.width, video.height],
        "segment": [round(v, 4) for v in cfg["segment"]],
        "backend": cfg["backend"],
        "variant": cfg["variant"],
        "recon3d": cfg["recon3d"],
        "processing_fps": cfg["processing_fps"],
        "selection": None
        if not sel
        else {
            "t": round(float(sel["time_s"]), 3),
            "box": [round(float(v), 1) for v in (sel.get("box") or [])],
        },
        "pipeline": POSE_PIPELINE_VERSION,
    }
    if cfg.get("mode", "standard") != "standard":
        # Only non-standard modes extend the key, so existing standard results stay cache hits.
        key["mode"] = cfg["mode"]
        key["recovery"] = cfg.get("recovery")
        if (key["recovery"] or {}).get("guide") == "sam2":
            key["sam2_guide_version"] = SAM2_GUIDE_VERSION
        elif (key["recovery"] or {}).get("guide") == "sam3":
            # A SAM 3 job may fall back to SAM 2.1, so both trackers' versions shape its result.
            key["sam3"] = cache_pin()
            key["sam2_guide_version"] = SAM2_GUIDE_VERSION
    if cfg.get("repair"):
        key["repair"] = {k: cfg["repair"][k] for k in ("base_analysis_id", "time_s", "box", "start_s", "end_s")}
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()


def request_analysis(
    db: Session, video: m.Video, body: AnalysisCreate, prefs: UserPreferences
) -> tuple[m.PoseAnalysis, bool]:
    """Return (analysis row, created). Reuses a completed or in-flight identical analysis unless
    ``body.force``. Raises AppError subclasses with recovery hints for invalid requests."""
    if video.status != "ready":
        raise ConflictError(
            f"“{video.label}” is not ready yet ({video.status}).",
            hint="Wait for processing to finish (or retry processing if it failed).",
        )
    cfg = effective_config(video, body, prefs)
    backend = get_registry().maybe_get("mediapipe_pose")
    if backend is None:
        raise ModelUnavailableError(
            "The MediaPipe backend could not be loaded.", hint="See the backend log for details."
        )
    ok, reason = backend.check_installed()
    if not ok:
        raise ModelUnavailableError("MediaPipe is not installed.", hint=reason)
    wok, wreason = backend.check_weights(cfg["variant"])
    if not wok:
        if cfg.get("mode") == "thorough" and cfg["variant"] == THOROUGH_DEFAULT_VARIANT:
            raise ModelUnavailableError(
                "Thorough Analysis needs the MediaPipe Heavy model.",
                hint=f"{wreason or 'The Heavy model weights are missing.'} You can run Standard Analysis with MediaPipe Full.",
                details={"analysis_mode": "thorough", "variant": "heavy", "fallback_mode": "standard"},
            )
        raise ModelUnavailableError(f"The MediaPipe '{cfg['variant']}' model is not available.", hint=wreason)

    key = cache_key(video, cfg)
    existing = list(
        db.scalars(
            select(m.PoseAnalysis)
            .where(m.PoseAnalysis.video_id == video.id, m.PoseAnalysis.cache_key == key)
            .order_by(m.PoseAnalysis.created_at.desc())
        )
    )
    sam3_ready: bool | None = None
    for row in existing:
        if row.status in ("queued", "running"):
            return row, False
        if row.status == "completed" and not body.force:
            if fell_back_from_sam3(row):
                # That request could not use SAM 3 when it ran; try SAM 3 again once it can run here.
                if sam3_ready is None:
                    sam3_ready = bool(sam3_status()["available"])
                if sam3_ready:
                    continue
            return row, False
    # Drop failed attempts of the same request so the list stays readable.
    for row in existing:
        if row.status in ("failed", "cancelled", "interrupted"):
            path = analysis_dir(row)
            db.delete(row)
            db.flush()
            remove_path(path)

    row = m.PoseAnalysis(
        video_id=video.id,
        project_id=video.project_id,
        status="queued",
        backend="mediapipe",
        model_name=f"MediaPipe pose_landmarker_{cfg['variant']}",
        recon3d_backend=cfg["recon3d"],
        config=cfg,
        segment_start_s=cfg["segment"][0],
        segment_end_s=cfg["segment"][1],
        cache_key=key,
        pipeline_version=POSE_PIPELINE_VERSION,
    )
    db.add(row)
    db.commit()  # the job worker reads the row from another session
    job = get_job_manager().submit(
        "pose_analysis",
        {"analysis_id": row.id},
        project_id=video.project_id,
        target_id=row.id,
        message=f"Waiting to analyze “{video.label}”",
    )
    row.job_id = job.id
    db.commit()
    db.refresh(row)
    return row, True
