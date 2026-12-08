"""Pose analysis job: real MediaPipe inference over a video segment, single selected dancer.

Flow
1. Plan the frames of [segment_start, segment_end] on the working-video timeline.
2. Start at the frame of the user's dancer selection (box). Track FORWARD to the segment end,
   then BACKWARD to the segment start (decoded in small chunks so memory stays bounded).
   Without a selection, tracking starts at the first frame where exactly one person is visible.
3. Per frame: crop around the predicted dancer position, run MediaPipe (IMAGE mode, up to 2
   people, raw per-frame predictions — no temporal smoothing), let the tracker pick the selected
   dancer or declare the frame lost / ambiguous.
4. Store raw 33-landmark outputs, the canonical 2D/3D mapping, per-frame status and quality
   (pose.npz + DB row). Nothing is interpolated or invented for gap frames.
"""

from __future__ import annotations

import logging
import time

import numpy as np

from app.core.config import POSE_PIPELINE_VERSION, get_settings
from app.core.errors import AppError, MediaError
from app.database import models as m
from app.database.models import utcnow
from app.database.session import session_scope
from app.schemas.jobs import Job
from app.services.frames import FrameReader, FrameSpec, plan_frames
from app.services.jobs import JobContext
from app.vision.leg_recovery import LEG_NAMES, unavailable
from app.vision.pose.mediapipe_backend import MediaPipePoseBackend, world_to_canonical
from app.vision.pose.quality import compute_quality
from app.vision.pose.sequence import (
    BLOCKED_JOINTS,
    FRAME_AMBIGUOUS,
    FRAME_LOST,
    FRAME_LOW_CONFIDENCE,
    FRAME_NOT_PROCESSED,
    FRAME_TRACKED,
    PoseSequence,
)
from app.vision.pose.skeleton import MAPPING_NOTES, MEDIAPIPE_33, J, map_to_canonical
from app.vision.pose.tracking import SingleDancerTracker
from app.vision.registry import get_registry

log = logging.getLogger("dancevision.pipeline")

BACKWARD_CHUNK = 24
LOW_CORE_VISIBILITY = 0.5
STATUS_CODE = {"tracked": FRAME_TRACKED, "lost": FRAME_LOST, "ambiguous": FRAME_AMBIGUOUS}


def _start_index(frames: list[FrameSpec], selection: dict | None) -> int:
    if not selection:
        return 0
    t = float(selection["time_s"])
    return int(np.argmin([abs(f.time_s - t) for f in frames]))


MAX_TAIL_SHORTFALL = 2  # frames the decoder may miss at the very end of a video


def _require_complete_read(
    ctx: JobContext, reader: FrameReader, got: int, want: int, *, at_video_end: bool
) -> None:
    """Never save a truncated analysis: fewer decoded frames than planned fails the job (or ends it as
    cancelled / interrupted when it was stopped). Only a frame or two missing at the very end of the
    video is tolerated; those frames keep the status ``not_processed``."""
    if got >= want:
        return
    ctx.check_cancelled()
    detail = reader.short_read[2][-300:] if reader.short_read else ""
    if at_video_end and want - got <= MAX_TAIL_SHORTFALL:
        ctx.warn(f"The last {want - got} frame(s) of the video could not be decoded; they have no pose.")
        return
    raise MediaError(
        f"Video decoding stopped early ({got} of {want} frames), so the analysis was not saved.",
        hint="Run the analysis again. If it keeps failing, re-process the video in the project workspace.",
        details={"ffmpeg": detail},
    )


def run_pose_analysis(ctx: JobContext, payload: dict) -> dict:
    analysis_id = payload["analysis_id"]
    settings = get_settings()
    with session_scope() as s:
        row = s.get(m.PoseAnalysis, analysis_id)
        if row is None:
            raise AppError("The analysis was deleted before it ran.")
        video = s.get(m.Video, row.video_id)
        if video is None or video.status != "ready":
            raise AppError(
                "The video is not available.", hint="Re-upload or re-process the video, then analyze again."
            )
        row.status = "running"
        row.error = row.error_hint = None
        cfg = dict(row.config or {})
        working = settings.to_absolute(video.working_path)
        fps, frame_count = float(video.fps or 30.0), int(video.frame_count or 0)
        width, height = int(video.width or 0), int(video.height or 0)
        seg_start, seg_end = row.segment_start_s, row.segment_end_s
        project_id = row.project_id
        out_dir = settings.analysis_dir(project_id, analysis_id)
    variant = cfg.get("variant", "full")
    selection = cfg.get("dancer_selection")

    backend = get_registry().get("mediapipe_pose")
    assert isinstance(backend, MediaPipePoseBackend)
    device = backend.resolve_device("cpu")
    ctx.progress(0.01, "Loading MediaPipe", f"MediaPipe {variant.title()} on {device.upper()}")
    backend.ensure_loaded(variant, device)

    frames = plan_frames(fps, frame_count, seg_start, seg_end, cfg.get("processing_fps"))
    if not frames:
        raise AppError("The selected time range contains no frames.", hint="Check the trim of this video.")
    T = len(frames)
    raw_img = np.full((T, 33, 5), np.nan, np.float32)
    raw_world = np.full((T, 33, 5), np.nan, np.float32)
    status = np.full(T, FRAME_NOT_PROCESSED, np.uint8)
    boxes = np.full((T, 4), np.nan, np.float32)
    reasons: dict[str, int] = {}
    reader = FrameReader(working, width, height, fps, max_side=None)
    t0 = time.monotonic()
    infer_ms: list[float] = []
    done = 0

    def process(k: int, rgb: np.ndarray, tracker: SingleDancerTracker) -> None:
        nonlocal done
        x1, y1, x2, y2 = tracker.search_region()
        crop = rgb[y1:y2, x1:x2]
        keep = tracker.keep_region()
        if keep is not None:
            # Show the detector only the selected dancer's surroundings (see tracking.keep_region).
            masked = np.full_like(crop, 114)
            kx1, ky1 = max(keep[0] - x1, 0), max(keep[1] - y1, 0)
            kx2, ky2 = min(keep[2] - x1, crop.shape[1]), min(keep[3] - y1, crop.shape[0])
            if kx2 > kx1 and ky2 > ky1:
                masked[ky1:ky2, kx1:kx2] = crop[ky1:ky2, kx1:kx2]
            crop = masked
        t_inf = time.perf_counter()
        poses = backend.run_with_oom_fallback(
            lambda: backend.detect(crop, num_poses=3, variant=variant), variant=variant, on_warning=ctx.warn
        )
        infer_ms.append((time.perf_counter() - t_inf) * 1000)
        decision = tracker.update([p.shifted(x1, y1) for p in poses], rgb)
        if decision.status == "tracked" and decision.pose is not None:
            raw_img[k] = decision.pose.image
            if decision.pose.world is not None:
                raw_world[k] = decision.pose.world
            boxes[k] = decision.box
            status[k] = (
                FRAME_LOW_CONFIDENCE
                if decision.pose.core_visibility() < LOW_CORE_VISIBILITY
                else FRAME_TRACKED
            )
        else:
            status[k] = STATUS_CODE[decision.status]
            if decision.reason:
                reasons[decision.reason] = reasons.get(decision.reason, 0) + 1
        done += 1
        if done % 3 == 0 or done == T:
            elapsed = time.monotonic() - t0
            rate = done / elapsed if elapsed > 0 else 0.0
            eta = (T - done) / rate if rate > 0 else 0.0
            ctx.progress(
                0.03 + 0.92 * done / T,
                "Estimating poses",
                f"frame {done}/{T} · {rate:.1f} fps · ~{eta:.0f}s left",
            )

    thorough = cfg.get("mode") == "thorough"
    recovered: np.ndarray | None = None
    repaired: np.ndarray | None = None
    recovery_summary: dict | None = None
    leg_evidence: dict[str, np.ndarray] = {}
    if cfg.get("repair"):
        # "Fix tracking here": re-track one interval from a corrected box; the rest is copied from the
        # original analysis, which itself stays unchanged.
        from app.vision.repair import repair_interval

        res, repaired, _rep = repair_interval(
            ctx, backend, reader, frames, width, height, variant, cfg, _require_complete_read, frame_count
        )  # fmt: skip
        raw_img, raw_world, status, boxes = res.raw_img, res.raw_world, res.status, res.boxes
        reasons, infer_ms, recovered, recovery_summary = res.reasons, res.infer_ms, res.recovered, res.summary
        leg_evidence = res.leg_evidence
    elif thorough:
        # Opt-in Thorough Analysis: every frame, full-body track box, recovery of weak spans.
        from app.vision.thorough import track_thorough

        res = track_thorough(
            ctx, backend, reader, frames, selection, width, height, variant, cfg.get("recovery"),
            _require_complete_read, frame_count,
        )  # fmt: skip
        raw_img, raw_world, status, boxes = res.raw_img, res.raw_world, res.status, res.boxes
        reasons, infer_ms, recovered, recovery_summary = res.reasons, res.infer_ms, res.recovered, res.summary
        leg_evidence = res.leg_evidence
    else:
        i0 = _start_index(frames, selection)
        # Forward pass: selection frame -> end.
        fwd = (
            SingleDancerTracker.from_selection(selection["box"], width, height)
            if selection and selection.get("box")
            else SingleDancerTracker(frame_w=width, frame_h=height)
        )
        n_fwd = 0
        for k_off, (_spec, rgb) in enumerate(reader.iter_frames(frames[i0:])):
            ctx.check_cancelled()
            process(i0 + k_off, rgb, fwd)
            n_fwd += 1
        _require_complete_read(ctx, reader, n_fwd, T - i0, at_video_end=frames[-1].index >= frame_count - 3)
        # Backward pass: selection frame - 1 -> start, decoded in small forward chunks.
        if i0 > 0:
            bwd = (
                SingleDancerTracker.from_selection(selection["box"], width, height)
                if selection and selection.get("box")
                else None
            )
            if bwd is not None:
                bwd.appearance = fwd.appearance  # learned on the selection frame during the forward pass
            if bwd is None:
                # Auto mode: continue from the identity found at the first tracked frame, if any.
                first = int(np.argmax(status == FRAME_TRACKED)) if np.any(status == FRAME_TRACKED) else None
                bwd = SingleDancerTracker(
                    frame_w=width, frame_h=height, box=boxes[first].copy() if first is not None else None
                )
            hi = i0
            while hi > 0:
                lo = max(0, hi - BACKWARD_CHUNK)
                chunk = [rgb for _spec, rgb in reader.iter_frames(frames[lo:hi])]
                _require_complete_read(ctx, reader, len(chunk), hi - lo, at_video_end=False)
                for j in range(len(chunk) - 1, -1, -1):
                    ctx.check_cancelled()
                    process(lo + j, chunk[j], bwd)
                hi = lo

    ctx.progress(0.96, "Saving pose data")
    tracked = (status == FRAME_TRACKED) | (status == FRAME_LOW_CONFIDENCE)
    img_xy = np.where(tracked[:, None, None], raw_img[..., :2], np.nan)
    kp2d, conf2d, provided = map_to_canonical(img_xy, np.nan_to_num(raw_img[..., 3]), "mediapipe_33")
    world_xyz = world_to_canonical(np.where(tracked[:, None, None], raw_world[..., :3], np.nan))
    kp3d, conf3d, provided3d = map_to_canonical(world_xyz, np.nan_to_num(raw_world[..., 3]), "mediapipe_33")
    if leg_evidence:
        from app.vision.thorough import RECOVERED_LEGS

        blocked = unavailable(leg_evidence)
        kp2d[blocked], conf2d[blocked] = np.nan, 0
        blocked3d = blocked.copy()
        # Image joints chosen across crops cannot splice independent world landmark estimates.
        replaced = leg_evidence["leg_retry_recovered"] & (recovered == RECOVERED_LEGS)[:, None]
        blocked3d[:, [J(name) for name in LEG_NAMES]] |= replaced
        kp3d[blocked3d], conf3d[blocked3d] = np.nan, 0
        leg_evidence[BLOCKED_JOINTS] = blocked
    box_jumps = []
    prev = None
    for k in range(T):
        if not tracked[k]:
            continue
        if prev is not None:
            a, b = boxes[prev], boxes[k]
            diag = float(np.hypot(a[2] - a[0], a[3] - a[1]))
            jump = float(np.hypot((a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2))
            if k - prev == 1 and diag > 0 and jump > 0.5 * diag:
                box_jumps.append(frames[k].time_s)
        prev = k
    seq = PoseSequence(
        timestamps=np.array([f.time_s for f in frames]),
        frame_indices=np.array([f.index for f in frames]),
        image_size=(width, height),
        kp2d=kp2d,
        conf2d=conf2d,
        detected=tracked,
        bbox=boxes,
        provided=provided,
        source_2d="mediapipe",
        kp3d=kp3d,
        conf3d=conf3d,
        provided_3d=provided3d,
        source_3d="mediapipe_world",
        raw={
            "mediapipe_image": raw_img,
            "mediapipe_world": raw_world,
            **({"recovered": recovered} if recovered is not None else {}),
            **({"repaired": repaired} if repaired is not None else {}),
            **leg_evidence,
        },
        frame_status=status,
        meta={
            "backend": "mediapipe_pose",
            "model": f"pose_landmarker_{variant}.task",
            "variant": variant,
            "device": device,
            "running_mode": (
                "VIDEO (one MediaPipe session per pass, temporal tracking)"
                if recovery_summary and recovery_summary.get("running_mode") == "VIDEO"
                else "IMAGE (per-frame, no temporal smoothing)"
            ),
            "mode": "thorough" if thorough else "standard",
            "tracker": (recovery_summary or {}).get("guide_used") if thorough or cfg.get("repair") else None,
            "recovery": recovery_summary,
            "processing_fps": cfg.get("processing_fps"),
            "dancer_selection": selection,
            "tracking": "single selected dancer; crop search; lost/ambiguous frames left empty",
            "confidence_semantics": "conf2d/conf3d = MediaPipe landmark visibility (0..1)",
            "raw_skeletons": {"mediapipe_image": list(MEDIAPIPE_33), "mediapipe_world": list(MEDIAPIPE_33)},
            "raw_units": {
                "mediapipe_image": "x_px, y_px (working video), z_rel, visibility, presence",
                "mediapipe_world": "x, y, z metres in MediaPipe world axes (y down, z away), visibility, presence",
            },
            "mapping_notes": MAPPING_NOTES["mediapipe_33"],
            "gap_reasons": reasons,
            "pipeline_version": POSE_PIPELINE_VERSION,
        },
    )
    quality = compute_quality(seq, box_jumps, recovery_summary)
    out_dir.mkdir(parents=True, exist_ok=True)
    seq.save(out_dir / "pose.npz")
    elapsed = time.monotonic() - t0
    fps_proc = T / elapsed if elapsed > 0 else None
    backend.record_inference(float(np.median(infer_ms)) if infer_ms else None, fps_proc)
    with session_scope() as s:
        row = s.get(m.PoseAnalysis, analysis_id)
        if row is None:
            from app.services.storage import remove_path

            remove_path(out_dir)
            raise AppError("The analysis was deleted while it was running.")
        row.status = "completed"
        row.pose_path = settings.to_relative(out_dir / "pose.npz")
        row.quality = quality.model_dump(mode="json")
        row.warnings = list(quality.warnings)
        row.device = device
        row.model_name = f"MediaPipe pose_landmarker_{variant}"
        row.processing_time_s = round(elapsed, 2)
        row.frames_processed = T
        row.completed_at = utcnow()
    rs = recovery_summary or {}
    # Job diagnostics: what actually ran (also in the analysis quality.recovery and pose.npz meta).
    diagnostics = {"pose_model": f"MediaPipe pose_landmarker_{variant}", "tracker": rs.get("guide_used")}
    if rs.get("tracker_requested"):
        diagnostics["tracker_requested"] = rs["tracker_requested"]
    if rs.get("tracker_fallback_reason"):
        diagnostics["tracker_fallback_reason"] = rs["tracker_fallback_reason"]
    return {"analysis_id": analysis_id, "frames": T, "detection_rate": quality.detection_rate,
            "seconds": round(elapsed, 2), "fps": round(fps_proc or 0, 2), **diagnostics}  # fmt: skip


def on_pose_job_finished(job: Job) -> None:
    analysis_id = job.payload.get("analysis_id") or job.target_id
    with session_scope() as s:
        row = s.get(m.PoseAnalysis, analysis_id)
        if row is None or row.status == "completed":
            return
        row.status = job.status if job.status in ("failed", "cancelled", "interrupted") else "failed"
        row.error = job.error or {
            "cancelled": "The analysis was cancelled.",
            "interrupted": "The analysis was interrupted because DanceVision stopped.",
        }.get(job.status, "The analysis failed.")
        row.error_hint = job.error_hint or "Retry the analysis."


def on_pose_job_retried(job: Job) -> None:
    analysis_id = job.payload.get("analysis_id") or job.target_id
    with session_scope() as s:
        row = s.get(m.PoseAnalysis, analysis_id)
        if row is not None and row.status != "completed":
            row.status = "queued"
            row.error = row.error_hint = None
