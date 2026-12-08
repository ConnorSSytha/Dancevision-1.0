"""Flip test for single-camera 3D (Precision 3D).

The same model runs again on the horizontally mirrored crop of every tracked frame; its 3D result is
mirrored back (x -> -x, left/right labels swapped) so it describes the original body. A model whose
depth were consistent would give the same pose both ways. Measured on a clip and its mirrored copy,
MediaPipe Heavy's world landmarks are *not* mirror-consistent (torso yaw differed by tens of degrees
for seconds at a time), so:

* the two estimates are averaged (the standard "flip test" of pose estimation: it cancels the part of
  the model's error that flips with the image), and
* their disagreement is kept per frame: it is the evidence for how far each 3D metric can be trusted
  (``compare3d`` hides or downgrades metrics whose flip disagreement is too large).

The crop is a padded square around the tracked dancer box (full limbs inside); the detection that
matches the tracked dancer's 2D joints is used, others (another person in the crop) are ignored.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.services.frames import FrameReader, FrameSpec
from app.vision.pose.mediapipe_backend import MediaPipePoseBackend, world_to_canonical
from app.vision.pose.sequence import FRAME_LOW_CONFIDENCE, FRAME_TRACKED, PoseSequence
from app.vision.pose.skeleton import MIRROR_PERMUTATION, NUM_JOINTS, J, map_to_canonical
from app.vision.registry import get_registry

FLIP_PAD = 1.3  # square crop side = 1.3 x the longer side of the tracked box
MAX_MATCH = 0.2  # a flipped detection must lie within 0.2 box diagonals of the tracked dancer
CORE = [J(n) for n in ("left_shoulder", "right_shoulder", "left_hip", "right_hip")]


@dataclass
class FlipResult:
    kp3d: np.ndarray  # (T, J, 3) canonical axes, mirrored back to the original body; NaN where no match
    conf3d: np.ndarray  # (T, J)
    frames_tried: int
    frames_decoded: int
    frames_matched: int
    seconds: float
    infer_ms_median: float | None


def square_crop(box: np.ndarray, scale: float, w: int, h: int) -> tuple[int, int, int, int]:
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    side = min(max(box[2] - box[0], box[3] - box[1]) * scale, max(w, h))
    x1 = int(round(min(max(cx - side / 2, 0), max(w - side, 0))))
    y1 = int(round(min(max(cy - side / 2, 0), max(h - side, 0))))
    return x1, y1, int(round(min(w, x1 + side))), int(round(min(h, y1 + side)))


def flip_test(
    seq: PoseSequence,
    video_path: Path,
    width: int,
    height: int,
    fps: float,
    variant: str,
    progress: Callable[[float], None] | None = None,
    check_cancelled: Callable[[], None] | None = None,
) -> FlipResult:
    backend = get_registry().get("mediapipe_pose")
    assert isinstance(backend, MediaPipePoseBackend)
    backend.ensure_loaded(variant, backend.resolve_device("cpu"))
    T = len(seq.timestamps)
    status = seq.frame_status if seq.frame_status is not None else np.where(seq.detected, FRAME_TRACKED, 2)
    ok = ((status == FRAME_TRACKED) | (status == FRAME_LOW_CONFIDENCE)) & np.isfinite(seq.bbox).all(axis=1)
    idx = np.flatnonzero(ok)
    out = np.full((T, NUM_JOINTS, 3), np.nan, np.float32)
    conf = np.zeros((T, NUM_JOINTS), np.float32)
    reader = FrameReader(video_path, width, height, fps, max_side=None)
    specs = [FrameSpec(int(seq.frame_indices[k]), float(seq.timestamps[k])) for k in idx]
    by_index = {int(seq.frame_indices[k]): int(k) for k in idx}
    t0 = time.monotonic()
    infer: list[float] = []
    decoded = matched = 0
    for spec, rgb in reader.iter_frames(specs):
        if check_cancelled is not None:
            check_cancelled()
        k = by_index[spec.index]
        decoded += 1
        box = seq.bbox[k]
        x1, y1, x2, y2 = square_crop(box, FLIP_PAD, width, height)
        crop = rgb[y1:y2, x1:x2]
        if crop.shape[0] < 16 or crop.shape[1] < 16:
            continue
        cw = crop.shape[1]
        ti = time.perf_counter()
        poses = backend.run_with_oom_fallback(
            lambda c=crop: backend.detect(np.ascontiguousarray(c[:, ::-1]), num_poses=2, variant=variant), variant=variant
        )
        infer.append((time.perf_counter() - ti) * 1000)
        target = seq.kp2d[k][CORE]
        have = np.isfinite(target).all(axis=1)
        if not have.any():
            continue
        best, best_d = None, np.inf
        for p in poses:
            if p.world is None:
                continue
            img = p.image[:, :2].copy()
            img[:, 0] = x1 + (cw - img[:, 0])  # undo the flip, back to working-video pixels
            img[:, 1] += y1
            kp2, _c, _p = map_to_canonical(img, p.image[:, 3], "mediapipe_33")
            kp2 = kp2[MIRROR_PERMUTATION]  # the mirrored person's left is the original body's right
            d = np.linalg.norm(kp2[CORE][have] - target[have], axis=1)
            d = float(np.mean(d)) if np.isfinite(d).all() else np.inf
            if d < best_d:
                best, best_d = p, d
        diag = float(np.hypot(box[2] - box[0], box[3] - box[1]))
        if best is None or best.world is None or best_d > MAX_MATCH * diag:
            continue
        kp3, c3, _p = map_to_canonical(world_to_canonical(best.world[:, :3]), best.world[:, 3], "mediapipe_33")
        kp3 = kp3[MIRROR_PERMUTATION].copy()
        kp3[:, 0] *= -1.0  # mirror back
        out[k] = kp3
        conf[k] = c3[MIRROR_PERMUTATION]
        matched += 1
        if progress is not None and decoded % 10 == 0:
            progress(decoded / max(1, len(idx)))
    return FlipResult(
        kp3d=out, conf3d=conf, frames_tried=len(idx), frames_decoded=decoded, frames_matched=matched,
        seconds=round(time.monotonic() - t0, 2), infer_ms_median=round(float(np.median(infer)), 1) if infer else None,
    )  # fmt: skip
