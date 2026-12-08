"""Repair the tracking of one interval ("Fix tracking here").

The user picks a nearby frame where the dancer is visible and draws a box. A new analysis is made
from the original one: the frames of the chosen interval are tracked again — forward and backward
from the corrected frame, with Thorough tracking (SAM 2 guidance when available, wider crops,
full-frame and Heavy retries) — and replace the original frames of that interval; all other frames
are copied unchanged. The original analysis stays as it was, so previous results remain available.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from app.core.config import get_settings
from app.core.errors import AppError
from app.services.frames import FrameReader, FrameSpec
from app.services.jobs import JobContext
from app.vision.leg_recovery import empty_evidence
from app.vision.pose.mediapipe_backend import MediaPipePoseBackend
from app.vision.pose.sequence import FRAME_LOW_CONFIDENCE, FRAME_TRACKED, PoseSequence
from app.vision.thorough import ThoroughResult, track_thorough


def repair_interval(
    ctx: JobContext,
    backend: MediaPipePoseBackend,
    reader: FrameReader,
    frames: list[FrameSpec],
    width: int,
    height: int,
    variant: str,
    cfg: dict,
    require_complete_read: Any,
    frame_count: int,
) -> tuple[ThoroughResult, np.ndarray, dict]:
    """Returns (merged arrays as a ThoroughResult, per-frame 'repaired' mask, repair summary)."""
    rep = cfg["repair"]
    base_path = get_settings().to_absolute(rep["base_pose_path"])
    if base_path is None or not base_path.is_file():
        raise AppError("The original analysis to repair is missing.", hint="Run the analysis again from the project page.")
    base = PoseSequence.load(base_path)
    T = len(frames)
    if len(base.timestamps) != T or not np.allclose(base.timestamps, [f.time_s for f in frames], atol=1e-4):
        raise AppError("The original analysis does not match this video's frames.", hint="Run the analysis again from the project page.")
    raw_img = np.array(base.raw["mediapipe_image"], np.float32, copy=True)
    raw_world = np.array(base.raw["mediapipe_world"], np.float32, copy=True)
    status = np.array(base.frame_status, np.uint8, copy=True)
    boxes = np.array(base.bbox, np.float32, copy=True)
    recovered = np.array(base.raw.get("recovered", np.zeros(T, np.uint8)), np.uint8, copy=True)
    times = np.array([f.time_s for f in frames])
    ia = int(np.searchsorted(times, float(rep["start_s"]) - 1e-6))
    ib = int(np.searchsorted(times, float(rep["end_s"]) + 1e-6)) - 1
    if ib - ia + 1 < 3:
        raise AppError("The interval to repair is too short.", hint="Choose at least a few frames around the gap.")
    sub = frames[ia : ib + 1]
    present = (status == FRAME_TRACKED) | (status == FRAME_LOW_CONFIDENCE)
    before = int(present[ia : ib + 1].sum())
    sel = {"time_s": float(rep["time_s"]), "method": "box", "box": [float(v) for v in rep["box"]]}
    ctx.progress(0.02, "Repairing tracking", f"{len(sub)} frames from {sub[0].time_s:.2f} to {sub[-1].time_s:.2f} s")
    res = track_thorough(ctx, backend, reader, sub, sel, width, height, variant, cfg.get("recovery"), require_complete_read, frame_count)
    raw_img[ia : ib + 1] = res.raw_img
    raw_world[ia : ib + 1] = res.raw_world
    status[ia : ib + 1] = res.status
    boxes[ia : ib + 1] = res.boxes
    recovered[ia : ib + 1] = res.recovered
    evidence = {}
    if res.leg_evidence or "leg_retry_reasons" in base.raw:
        evidence = empty_evidence(T)
        sub_evidence = res.leg_evidence or empty_evidence(len(sub))
        for key, arr in evidence.items():
            if key in base.raw:
                arr[:] = base.raw[key]
            arr[ia : ib + 1] = sub_evidence[key]
    repaired = np.zeros(T, np.uint8)
    repaired[ia : ib + 1] = 1
    after = int(((res.status == FRAME_TRACKED) | (res.status == FRAME_LOW_CONFIDENCE)).sum())
    summary = {
        **res.summary,
        "repair": {
            "base_analysis_id": rep["base_analysis_id"],
            "start_s": round(float(times[ia]), 4),
            "end_s": round(float(times[ib]), 4),
            "time_s": sel["time_s"],
            "frames": int(ib - ia + 1),
            "dancer_frames_before": before,
            "dancer_frames_after": after,
        },
    }
    merged = ThoroughResult(raw_img, raw_world, status, boxes, recovered, dict(res.reasons), list(res.infer_ms), summary, evidence)
    return merged, repaired, summary["repair"]
