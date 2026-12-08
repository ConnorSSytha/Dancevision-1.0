"""Precision 3D: single-camera 3D motion for one dancer, in a portable file format.

Backends (`motion3d_status`):
* ``gvhmr`` — GVHMR (gravity-view full-sequence SMPL-X recovery). Needs its code, checkpoints and
  the SMPL-X/SMPL body models, which are licence-gated (registration at smpl-x.is.tue.mpg.de and
  smpl.is.tue.mpg.de); the status lists exactly what is missing.
* ``wham`` — WHAM (world-grounded SMPL motion). Same body-model requirement.
* ``mediapipe_heavy_world`` — available locally: MediaPipe Pose Landmarker **Heavy** world landmarks
  (an estimated 3D pose per frame, metres, hip-centred) on the Thorough tracking (SAM 2-guided crops,
  recovery of weak spans). This is the working checkpoint until GVHMR/WHAM can run.

`build_motion3d` turns a completed pose analysis into a Motion3D: joints smoothed over reliable
frames only (gaps stay gaps), body-segment lengths (to normalise for proportions), pelvis and torso
orientations, a separately tracked floor-movement estimate, and per-frame quality flags (occluded
joints, uncertain identity, recovered frames). Files: ``motion3d.npz`` (result) and
``motion3d_job.json`` (inputs a GPU worker needs to produce the same result with another model).
"""

from __future__ import annotations

import importlib.util
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from app.core.config import get_settings
from app.vision.pose.sequence import (
    BLOCKED_JOINTS,
    FRAME_AMBIGUOUS,
    FRAME_LOW_CONFIDENCE,
    FRAME_TRACKED,
    PoseSequence,
)
from app.vision.pose.skeleton import CANONICAL_JOINTS, J

FORMAT = "dancevision.motion3d/1"
JOB_FORMAT = "dancevision.motion3d-job/1"
MIN_CONF = 0.5
SMOOTH_HALF = 2  # frames each side (centred moving average over reliable runs)
LIMBS = ("left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
         "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle")  # fmt: skip

# Flags (bit field per frame)
F_OCCLUDED = 1  # at least one limb joint below the confidence threshold
F_IDENTITY = 2  # identity uncertain (another person overlapping, or a SAM 2 mask jump nearby)
F_LOST = 4  # no pose for the dancer in this frame
F_RECOVERED = 8  # pose found again by a retry (wider crop / full frame / Heavy)


@dataclass
class Motion3D:
    timestamps: np.ndarray  # (T,)
    frame_indices: np.ndarray  # (T,)
    joints: np.ndarray  # (T, J, 3) metres, X right, Y up, Z toward camera, hip-midpoint origin
    valid: np.ndarray  # (T, J) bool
    pelvis_rot: np.ndarray  # (T, 3, 3) columns: left, up, forward (NaN when unknown)
    torso_rot: np.ndarray  # (T, 3, 3)
    pelvis_yaw: np.ndarray  # (T,) deg, 0 = facing the camera, + = turned to the dancer's left
    torso_yaw: np.ndarray  # (T,) deg
    floor_x_m: np.ndarray  # (T,) estimated sideways position on the floor (image-based)
    depth_rel: np.ndarray  # (T,) relative distance to the camera (1 = first frame), unreliable
    flags: np.ndarray  # (T,) uint8 bit field (F_*)
    segments: dict[str, float] = field(default_factory=dict)  # median lengths (m)
    meta: dict[str, Any] = field(default_factory=dict)
    # Flip test (see app/vision/flip3d.py): the model on the original crop and on the mirrored crop
    # (mirrored back), each smoothed like ``joints``; ``joints`` is their average where both exist.
    joints_orig: np.ndarray | None = None  # (T, J, 3)
    joints_flip: np.ndarray | None = None  # (T, J, 3), NaN where the mirrored crop gave no match
    # World-grounded horizontal position (T, 2: x, z in metres, gravity-aligned) when the 3D model
    # estimates one (GVHMR); None for per-frame models (MediaPipe), whose floor_x_m is image-based.
    floor_xz_m: np.ndarray | None = None

    def save(self, path: Path) -> None:
        header = {"format": FORMAT, "joints": list(CANONICAL_JOINTS), "segments": self.segments, "meta": self.meta}
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp, header_json=np.frombuffer(json.dumps(header).encode(), np.uint8), timestamps=self.timestamps,
            frame_indices=self.frame_indices, joints=self.joints, valid=self.valid, pelvis_rot=self.pelvis_rot,
            torso_rot=self.torso_rot, pelvis_yaw=self.pelvis_yaw, torso_yaw=self.torso_yaw, floor_x_m=self.floor_x_m,
            depth_rel=self.depth_rel, flags=self.flags,
            **({"joints_orig": self.joints_orig} if self.joints_orig is not None else {}),
            **({"joints_flip": self.joints_flip} if self.joints_flip is not None else {}),
            **({"floor_xz_m": self.floor_xz_m} if self.floor_xz_m is not None else {}),
        )  # fmt: skip
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> Motion3D:
        with np.load(path, allow_pickle=False) as z:
            header = json.loads(bytes(z["header_json"]).decode())
            if header.get("format") != FORMAT:
                raise ValueError(f"Unsupported 3D motion file format: {header.get('format')}")
            if list(header.get("joints", [])) != list(CANONICAL_JOINTS):
                raise ValueError("The 3D motion file uses a different joint set.")
            arrays = {k: z[k] for k in z.files if k != "header_json"}
        return cls(**arrays, segments=header.get("segments", {}), meta=header.get("meta", {}))  # type: ignore[arg-type]


# ------------------------------------------------------------------------------ backend status
def _files(root: Path, rels: list[str]) -> list[str]:
    return [r for r in rels if not (root / r).is_file()]


def gvhmr_paths() -> dict[str, Path]:
    """GVHMR runs in its own isolated environment (data/engines/gvhmr), never in the app's Python."""
    data = get_settings().data_dir
    engine = data / "engines" / "gvhmr"
    return {
        "engine_dir": engine,
        "python": engine / ".venv" / "bin" / "python",
        "checkout": engine / "GVHMR",
        "worker": Path(__file__).resolve().parents[2] / "engines" / "gvhmr" / "worker.py",
    }


def motion3d_status() -> list[dict[str, Any]]:
    """Which 3D backends can run here, and exactly what is missing for the others."""
    root = get_settings().models_dir
    body = ["body_models/smplx/SMPLX_NEUTRAL.npz", "body_models/smpl/SMPL_NEUTRAL.pkl"]
    out = []
    gv_missing = _files(root / "gvhmr", ["gvhmr/gvhmr_siga24_release.ckpt", "hmr2/epoch=10-step=25000.ckpt",
                                          "vitpose/vitpose-h-multi-coco.pth", "yolo/yolov8x.pt"])  # fmt: skip
    gv_missing += [f"models/{b}" for b in _files(root, body)]
    gp = gvhmr_paths()
    if not gp["python"].is_file():
        gv_missing.append("isolated GVHMR environment data/engines/gvhmr/.venv (see scripts/setup_gvhmr.sh)")
    if not (gp["checkout"] / "hmr4d" / "__init__.py").is_file():
        gv_missing.append("GVHMR code checkout data/engines/gvhmr/GVHMR (github.com/zju3dv/GVHMR)")
    if not gp["worker"].is_file():
        gv_missing.append("DanceVision GVHMR worker backend/engines/gvhmr/worker.py")
    out.append({"id": "gvhmr", "name": "GVHMR (SIGGRAPH Asia 2024)", "available": not gv_missing, "missing": gv_missing,
                "blocker": None if not gv_missing else "The SMPL-X and SMPL body models are licence-gated: register at "
                "smpl-x.is.tue.mpg.de and smpl.is.tue.mpg.de, then place SMPLX_NEUTRAL.npz and SMPL_NEUTRAL.pkl under "
                "data/models/body_models/; the GVHMR environment and checkpoints are set up by scripts/setup_gvhmr.sh."})  # fmt: skip
    wh_missing = _files(root / "wham", ["checkpoints/wham_vit_bedlam_w_3dpw.pth.tar", "checkpoints/vitpose-h-multi-coco.pth",
                                         "checkpoints/yolov8x.pt"])  # fmt: skip
    wh_missing += [f"models/{b}" for b in _files(root, ["body_models/smpl/SMPL_NEUTRAL.pkl"])]
    if importlib.util.find_spec("wham") is None:
        wh_missing.append("python package 'wham' (WHAM code, github.com/yohanshin/WHAM)")
    out.append({"id": "wham", "name": "WHAM (CVPR 2024)", "available": not wh_missing, "missing": wh_missing,
                "blocker": None if not wh_missing else "Needs the licence-gated SMPL body model (smpl.is.tue.mpg.de) and "
                "WHAM's code and checkpoints, which are not installed."})  # fmt: skip
    heavy = (root / "mediapipe" / "pose_landmarker_heavy.task").is_file()
    out.append({"id": "mediapipe_heavy_world", "name": "MediaPipe Pose Landmarker Heavy — world landmarks", "available": heavy,
                "missing": [] if heavy else ["models/mediapipe/pose_landmarker_heavy.task"],
                "blocker": None if heavy else "Download the MediaPipe Heavy model on the System page."})  # fmt: skip
    return out


# ------------------------------------------------------------------------------ building
def _smooth(x: np.ndarray, ok: np.ndarray, half: int = SMOOTH_HALF) -> np.ndarray:
    """Centred moving average of (T, 3) over runs of valid frames only; invalid frames stay NaN."""
    out = np.full_like(x, np.nan)
    T = len(x)
    t = 0
    while t < T:
        if not ok[t]:
            t += 1
            continue
        e = t
        while e + 1 < T and ok[e + 1]:
            e += 1
        run = x[t : e + 1]
        n = len(run)
        cs = np.concatenate([np.zeros((1, 3)), np.cumsum(run, axis=0)])
        for i in range(n):
            w = min(half, i, n - 1 - i)
            out[t + i] = (cs[i + w + 1] - cs[i - w]) / (2 * w + 1)
        t = e + 1
    return out


def _frame(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotation (columns left, up, forward) and yaw from a left-pointing lateral vector (T, 3)."""
    up = np.array([0.0, 1.0, 0.0])
    lat = a.copy()
    lat[:, 1] = 0.0  # horizontal component
    n = np.linalg.norm(lat, axis=1, keepdims=True)
    lat = np.where(n > 1e-6, lat / np.maximum(n, 1e-9), np.nan)
    fwd = np.cross(lat, up)  # left x up = forward (toward the camera when facing it)
    R = np.stack([lat, np.broadcast_to(up, lat.shape), fwd], axis=-1)
    R[~np.isfinite(lat).all(axis=1)] = np.nan
    yaw = np.degrees(np.arctan2(fwd[:, 0], fwd[:, 2]))  # + = forward turned toward image right = dancer's left
    return R.astype(np.float32), yaw.astype(np.float32)


def orient(joints: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(pelvis_rot, pelvis_yaw, torso_rot, torso_yaw) from the hip and shoulder lines."""
    pel_ok = valid[:, J("left_hip")] & valid[:, J("right_hip")]
    tor_ok = valid[:, J("left_shoulder")] & valid[:, J("right_shoulder")]
    pelvis_rot, pelvis_yaw = _frame(np.where(pel_ok[:, None], joints[:, J("left_hip")] - joints[:, J("right_hip")], np.nan))
    torso_rot, torso_yaw = _frame(np.where(tor_ok[:, None], joints[:, J("left_shoulder")] - joints[:, J("right_shoulder")], np.nan))
    return pelvis_rot, pelvis_yaw, torso_rot, torso_yaw


def _smooth_all(kp: np.ndarray, ok: np.ndarray) -> np.ndarray:
    out = np.full(kp.shape, np.nan, dtype=np.float64)
    for j in range(kp.shape[1]):
        out[:, j] = _smooth(kp[:, j].astype(np.float64), ok[:, j])
    return out


def build_motion3d(
    seq: PoseSequence,
    quality: dict | None = None,
    model: dict | None = None,
    flip: tuple[np.ndarray, np.ndarray] | None = None,
) -> Motion3D:
    """``flip``: (kp3d, conf3d) of the flip test (mirrored crop, mirrored back) — averaged with the
    original where both are reliable; both estimates are kept for the uncertainty."""
    if seq.kp3d is None or seq.conf3d is None:
        raise ValueError("This analysis has no 3D landmarks.")
    T = seq.kp3d.shape[0]
    status = seq.frame_status if seq.frame_status is not None else np.where(seq.detected, FRAME_TRACKED, 2)
    present = (status == FRAME_TRACKED) | (status == FRAME_LOW_CONFIDENCE)
    raw_ok = present[:, None] & (seq.conf3d >= MIN_CONF) & np.isfinite(seq.kp3d).all(axis=-1)
    if BLOCKED_JOINTS in seq.raw:
        raw_ok &= ~seq.raw[BLOCKED_JOINTS]
    joints_orig = _smooth_all(seq.kp3d, raw_ok)
    joints_flip = None
    flip_frames = 0
    if flip is not None:
        fk, fc = flip
        flip_ok = raw_ok & (fc >= MIN_CONF) & np.isfinite(fk).all(axis=-1)
        joints_flip = _smooth_all(fk, flip_ok)
        avg = np.where(flip_ok[..., None], (seq.kp3d.astype(np.float64) + np.nan_to_num(fk)) / 2, seq.kp3d)
        joints = _smooth_all(avg, raw_ok)
        flip_frames = int(flip_ok[:, [J(n) for n in LIMBS]].all(axis=1).sum())
    else:
        joints = joints_orig
    valid = raw_ok & np.isfinite(joints).all(axis=-1)

    def seg(a: str, b: str) -> float:
        ok = valid[:, J(a)] & valid[:, J(b)]
        d = np.linalg.norm(joints[ok, J(a)] - joints[ok, J(b)], axis=1)
        return float(np.median(d)) if len(d) else float("nan")

    segments = {
        "upper_arm": float(np.nanmean([seg("left_shoulder", "left_elbow"), seg("right_shoulder", "right_elbow")])),
        "forearm": float(np.nanmean([seg("left_elbow", "left_wrist"), seg("right_elbow", "right_wrist")])),
        "thigh": float(np.nanmean([seg("left_hip", "left_knee"), seg("right_hip", "right_knee")])),
        "shin": float(np.nanmean([seg("left_knee", "left_ankle"), seg("right_knee", "right_ankle")])),
        "hip_width": seg("left_hip", "right_hip"),
        "shoulder_width": seg("left_shoulder", "right_shoulder"),
    }
    sh_mid = (joints[:, J("left_shoulder")] + joints[:, J("right_shoulder")]) / 2
    hip_mid = (joints[:, J("left_hip")] + joints[:, J("right_hip")]) / 2
    trunk_ok = valid[:, [J(n) for n in ("left_shoulder", "right_shoulder", "left_hip", "right_hip")]].all(axis=1)
    segments["torso"] = float(np.median(np.linalg.norm(sh_mid[trunk_ok] - hip_mid[trunk_ok], axis=1))) if trunk_ok.any() else float("nan")
    segments["arm"] = segments["upper_arm"] + segments["forearm"]
    segments["leg"] = segments["thigh"] + segments["shin"]

    pelvis_rot, pelvis_yaw, torso_rot, torso_yaw = orient(joints, valid)

    # Floor movement, tracked separately: sideways from the image position of the feet, scaled by the
    # dancer's estimated height; distance to the camera only as a relative (unreliable) value.
    floor_x = np.full(T, np.nan, np.float32)
    depth_rel = np.full(T, np.nan, np.float32)
    b = seq.bbox
    height_m = segments["leg"] + segments["torso"] + 0.25 if np.isfinite(segments["leg"]) and np.isfinite(segments["torso"]) else np.nan
    if b is not None and np.isfinite(height_m):
        h_px = b[:, 3] - b[:, 1]
        cx = (b[:, 0] + b[:, 2]) / 2
        okb = present & np.isfinite(h_px) & (h_px > 10)
        if okb.any():
            ref_h = float(np.median(h_px[okb]))
            k0 = int(np.argmax(okb))
            floor_x[okb] = ((cx[okb] - cx[k0]) * height_m / ref_h).astype(np.float32)
            depth_rel[okb] = (h_px[k0] / h_px[okb]).astype(np.float32)

    flags = np.zeros(T, np.uint8)
    limb_idx = [J(n) for n in LIMBS]
    flags[present & ~valid[:, limb_idx].all(axis=1)] |= F_OCCLUDED
    flags[~present] |= F_LOST
    flags[status == FRAME_AMBIGUOUS] |= F_IDENTITY
    rec = seq.raw.get("recovered") if seq.raw else None
    if rec is not None and len(rec) == T:
        flags[np.asarray(rec) > 0] |= F_RECOVERED
    for fl in ((quality or {}).get("recovery") or {}).get("sam_flags", []) or []:
        near = np.abs(seq.timestamps - float(fl.get("time_s", -1e9))) <= 0.2
        flags[near] |= F_IDENTITY
    meta = {
        "model": model or {"id": "mediapipe_heavy_world", "name": "MediaPipe Pose Landmarker Heavy — world landmarks"},
        "units": "metres (estimated, single camera)",
        "axes": "X image-right, Y up (camera assumed level), Z toward the camera; origin hip midpoint",
        "orientation": "columns: dancer's left, up, forward; yaw 0 = facing the camera, + = turned to the dancer's left",
        "floor": "sideways position from the image (estimated); depth only relative and unreliable",
        "smoothing": f"centred moving average ±{SMOOTH_HALF} frames over reliable frames only",
        "image_size": list(seq.image_size),
        "flip_test": None if flip is None else {
            "frames_with_both_estimates": flip_frames,
            "note": "joints = average of the model on the original and on the mirrored crop (mirrored back)",
        },
    }
    return Motion3D(
        timestamps=np.asarray(seq.timestamps, np.float64), frame_indices=np.asarray(seq.frame_indices, np.int64),
        joints=joints.astype(np.float32), valid=valid, pelvis_rot=pelvis_rot, torso_rot=torso_rot,
        pelvis_yaw=pelvis_yaw, torso_yaw=torso_yaw, floor_x_m=floor_x, depth_rel=depth_rel, flags=flags,
        segments={k: round(v, 4) if np.isfinite(v) else None for k, v in segments.items()}, meta=meta,  # type: ignore[misc]
        joints_orig=joints_orig.astype(np.float32) if flip is not None else None,
        joints_flip=joints_flip.astype(np.float32) if joints_flip is not None else None,
    )  # fmt: skip


def job_spec(video: Any, analysis: Any, seq: PoseSequence, model_id: str) -> dict[str, Any]:
    """Inputs a (future) GPU worker needs to run another 3D model on exactly the same frames and
    dancer crops: the working video, frame plan, the tracked dancer box per frame and the selection."""
    boxes = [None if not np.isfinite(bx).all() else [round(float(v), 1) for v in bx] for bx in (seq.bbox if seq.bbox is not None else [])]
    return {
        "format": JOB_FORMAT,
        "model": {"id": model_id},
        "video": {"path": video.working_path, "sha256": video.sha256, "fps": video.fps, "frame_count": video.frame_count,
                  "width": video.width, "height": video.height},  # fmt: skip
        "segment": [analysis.segment_start_s, analysis.segment_end_s],
        "frames": [int(f) for f in seq.frame_indices],
        "timestamps": [round(float(t), 6) for t in seq.timestamps],
        "dancer_boxes": boxes,
        "dancer_selection": (analysis.config or {}).get("dancer_selection"),
        "result": {"file": "motion3d.npz", "format": FORMAT, "joints": list(CANONICAL_JOINTS)},
    }
