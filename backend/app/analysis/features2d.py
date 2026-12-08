"""2D motion features from MediaPipe image landmarks (working-video pixels).

All angles are measured in the image plane. They are directly comparable between two videos only
when both are filmed from a similar angle; the comparison estimates the view of each video and
lowers confidence (with a stated reason) when they differ. Depth (forward/backward) quantities
are NOT derived here — single-camera depth is an estimate and is outside this release's feedback.

Body-relative limb directions are expressed in a torso frame (up = hip midpoint -> shoulder
midpoint), so a leaning torso does not count as an arm difference; torso tilt is its own feature.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from app.analysis.signal import CleanPose
from app.vision.pose.skeleton import J

ANALYSIS_RATE_HZ = 15.0

SEGMENTS: dict[str, tuple[str, str]] = {
    "left_upper_arm": ("left_shoulder", "left_elbow"),
    "left_forearm": ("left_elbow", "left_wrist"),
    "right_upper_arm": ("right_shoulder", "right_elbow"),
    "right_forearm": ("right_elbow", "right_wrist"),
    "left_thigh": ("left_hip", "left_knee"),
    "left_shin": ("left_knee", "left_ankle"),
    "right_thigh": ("right_hip", "right_knee"),
    "right_shin": ("right_knee", "right_ankle"),
}

REGION_SEGMENTS: dict[str, tuple[str, ...]] = {
    "left_arm": ("left_upper_arm", "left_forearm"),
    "right_arm": ("right_upper_arm", "right_forearm"),
    "left_leg": ("left_thigh", "left_shin"),
    "right_leg": ("right_thigh", "right_shin"),
}

CORE = ("left_shoulder", "right_shoulder", "left_hip", "right_hip")


@dataclass(frozen=True)
class AngleDef:
    key: str
    label: str
    region: str
    side: str | None
    joints: tuple[str, ...]


ANGLES: tuple[AngleDef, ...] = (
    AngleDef("arm_elevation_l", "Left arm height (angle from torso)", "left_arm", "left", ("left_shoulder", "left_elbow", *CORE)),
    AngleDef("arm_elevation_r", "Right arm height (angle from torso)", "right_arm", "right", ("right_shoulder", "right_elbow", *CORE)),
    AngleDef("elbow_flexion_l", "Left elbow bend", "left_arm", "left", ("left_shoulder", "left_elbow", "left_wrist")),
    AngleDef("elbow_flexion_r", "Right elbow bend", "right_arm", "right", ("right_shoulder", "right_elbow", "right_wrist")),
    AngleDef("leg_lift_l", "Left leg lift (angle from torso)", "left_leg", "left", ("left_hip", "left_knee", *CORE)),
    AngleDef("leg_lift_r", "Right leg lift (angle from torso)", "right_leg", "right", ("right_hip", "right_knee", *CORE)),
    AngleDef("knee_flexion_l", "Left knee bend", "left_leg", "left", ("left_hip", "left_knee", "left_ankle")),
    AngleDef("knee_flexion_r", "Right knee bend", "right_leg", "right", ("right_hip", "right_knee", "right_ankle")),
    AngleDef("torso_tilt", "Torso tilt (from vertical, image plane)", "torso", "center", CORE),
)
ANGLE_BY_KEY = {a.key: a for a in ANGLES}


@dataclass
class Features:
    times: np.ndarray  # (T,)
    scale: float
    seg: dict[str, np.ndarray] = field(default_factory=dict)  # (T, 2) unit vectors, torso frame
    seg_conf: dict[str, np.ndarray] = field(default_factory=dict)  # (T,)
    angle: dict[str, np.ndarray] = field(default_factory=dict)  # (T,) degrees
    angle_conf: dict[str, np.ndarray] = field(default_factory=dict)  # (T,)
    view_ratio: np.ndarray | None = None  # (T,) shoulder width / torso length
    core_ok: np.ndarray | None = None  # (T,) torso frame available
    reliability: np.ndarray | None = None  # (T,) mean confidence of core joints (0 if not ok)


def _angle_between(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Unsigned angle (deg) between 2D vectors, rows; NaN-propagating, numerically stable."""
    cross = u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    dot = (u * v).sum(axis=-1)
    return np.degrees(np.arctan2(np.abs(cross), dot))


def _up(v: np.ndarray) -> np.ndarray:
    """Image coordinates (y down) -> y-up coordinates."""
    out = v.copy()
    out[..., 1] = -out[..., 1]
    return out


def compute_features(cp: CleanPose) -> Features:
    kp, valid, conf = cp.kp, cp.valid, cp.conf
    T = len(cp.times)
    P = {name: _up(kp[:, J(name)]) for name in (
        "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
        "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
    )}  # fmt: skip
    ok = {name: valid[:, J(name)] for name in P}
    c = {name: conf[:, J(name)] * np.where(cp.interpolated[:, J(name)], 0.8, 1.0) for name in P}

    mid_s = (P["left_shoulder"] + P["right_shoulder"]) / 2
    mid_h = (P["left_hip"] + P["right_hip"]) / 2
    torso = mid_s - mid_h
    torso_len = np.linalg.norm(torso, axis=-1)
    core_ok = np.all([ok[n] for n in CORE], axis=0) & (torso_len > 1e-6)
    up = np.where(core_ok[:, None], torso / np.maximum(torso_len, 1e-9)[:, None], np.nan)
    right = np.stack([up[:, 1], -up[:, 0]], axis=-1)  # up rotated clockwise -> image right when upright
    down = -up
    core_conf = np.min([c[n] for n in CORE], axis=0)

    f = Features(times=cp.times, scale=cp.scale)
    for seg, (a, b) in SEGMENTS.items():
        v = P[b] - P[a]
        n = np.linalg.norm(v, axis=-1)
        good = ok[a] & ok[b] & core_ok & (n > 1e-6)
        u = v / np.maximum(n, 1e-9)[:, None]
        rel = np.stack([(u * right).sum(-1), (u * up).sum(-1)], axis=-1)
        f.seg[seg] = np.where(good[:, None], rel, np.nan)
        f.seg_conf[seg] = np.where(good, np.minimum(np.minimum(c[a], c[b]), core_conf), 0.0)

    def joint_angle(a: str, b: str, cpt: str) -> tuple[np.ndarray, np.ndarray]:
        good = ok[a] & ok[b] & ok[cpt]
        ang = 180.0 - _angle_between(P[a] - P[b], P[cpt] - P[b])
        return np.where(good, ang, np.nan), np.where(good, np.minimum(np.minimum(c[a], c[b]), c[cpt]), 0.0)

    for side, s in (("l", "left"), ("r", "right")):
        f.angle[f"elbow_flexion_{side}"], f.angle_conf[f"elbow_flexion_{side}"] = joint_angle(
            f"{s}_shoulder", f"{s}_elbow", f"{s}_wrist"
        )
        f.angle[f"knee_flexion_{side}"], f.angle_conf[f"knee_flexion_{side}"] = joint_angle(
            f"{s}_hip", f"{s}_knee", f"{s}_ankle"
        )
        for key, a, b in ((f"arm_elevation_{side}", f"{s}_shoulder", f"{s}_elbow"), (f"leg_lift_{side}", f"{s}_hip", f"{s}_knee")):
            good = ok[a] & ok[b] & core_ok
            f.angle[key] = np.where(good, _angle_between(P[b] - P[a], down), np.nan)
            f.angle_conf[key] = np.where(good, np.minimum(np.minimum(c[a], c[b]), core_conf), 0.0)

    tilt = np.degrees(np.arctan2(up[:, 0], up[:, 1]))  # + = top of torso toward image right
    f.angle["torso_tilt"] = np.where(core_ok, tilt, np.nan)
    f.angle_conf["torso_tilt"] = np.where(core_ok, core_conf, 0.0)

    shoulder_w = np.linalg.norm(P["left_shoulder"] - P["right_shoulder"], axis=-1)
    f.view_ratio = np.where(core_ok, shoulder_w / np.maximum(torso_len, 1e-9), np.nan)
    f.core_ok = core_ok
    f.reliability = np.where(core_ok, np.mean([c[n] for n in CORE], axis=0), 0.0)
    assert len(f.reliability) == T
    return f


# ============================================================================== resampling
def _interp_valid(t_src: np.ndarray, y: np.ndarray, t_dst: np.ndarray, max_gap: float) -> np.ndarray:
    """Linear interpolation that never bridges NaNs or gaps longer than ``max_gap`` seconds."""
    out = np.full((len(t_dst),) + y.shape[1:], np.nan)
    if len(t_src) == 0:
        return out
    i1 = np.searchsorted(t_src, t_dst, side="left")
    i0 = np.clip(i1 - 1, 0, len(t_src) - 1)
    i1 = np.clip(i1, 0, len(t_src) - 1)
    span = t_src[i1] - t_src[i0]
    w = np.where(span > 0, (t_dst - t_src[i0]) / np.where(span > 0, span, 1), 0.0)
    y0, y1 = y[i0], y[i1]
    if y.ndim > 1:
        w = w[:, None]
    res = y0 + (y1 - y0) * w
    ok = (span <= max_gap) & (t_dst >= t_src[0] - 1e-9) & (t_dst <= t_src[-1] + 1e-9)
    if y.ndim > 1:
        ok = ok[:, None]
    out[...] = np.where(ok, res, np.nan)
    return out


def resample(f: Features, grid: np.ndarray) -> Features:
    dt = float(np.median(np.diff(f.times))) if len(f.times) > 1 else 1 / 30
    gap = 1.6 * dt
    g = Features(times=grid, scale=f.scale)
    for k, v in f.seg.items():
        r = _interp_valid(f.times, v, grid, gap)
        n = np.linalg.norm(r, axis=-1, keepdims=True)
        g.seg[k] = r / np.where(n > 1e-9, n, np.nan)
        g.seg_conf[k] = np.nan_to_num(_interp_valid(f.times, f.seg_conf[k], grid, gap))
    for k, v in f.angle.items():
        if k == "torso_tilt":  # interpolate via the unit vector to respect angle wrap
            rad = np.radians(v)
            vec = np.stack([np.sin(rad), np.cos(rad)], axis=-1)
            r = _interp_valid(f.times, vec, grid, gap)
            g.angle[k] = np.degrees(np.arctan2(r[:, 0], r[:, 1]))
        else:
            g.angle[k] = _interp_valid(f.times, v, grid, gap)
        g.angle_conf[k] = np.nan_to_num(_interp_valid(f.times, f.angle_conf[k], grid, gap))
    g.view_ratio = _interp_valid(f.times, f.view_ratio, grid, gap) if f.view_ratio is not None else None
    core = _interp_valid(f.times, f.core_ok.astype(float), grid, gap) if f.core_ok is not None else None
    g.core_ok = np.nan_to_num(core) > 0.99 if core is not None else None
    g.reliability = np.nan_to_num(_interp_valid(f.times, f.reliability, grid, gap)) if f.reliability is not None else None
    return g


def analysis_grid(start: float, end: float, rate: float = ANALYSIS_RATE_HZ) -> np.ndarray:
    n = int(np.floor((end - start) * rate + 1e-9)) + 1
    return start + np.arange(max(n, 1)) / rate


def view_class(ratio: float | None) -> str:
    """Rough 2D camera-angle estimate from the median shoulder-width / torso-length ratio."""
    if ratio is None or not np.isfinite(ratio):
        return "unknown"
    if ratio >= 0.55:
        return "frontal"
    if ratio >= 0.3:
        return "three_quarter"
    return "side"
