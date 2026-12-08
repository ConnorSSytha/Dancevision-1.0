"""Precision 3D comparison on the confirmed music clock.

Each reference moment (the comparison's 15 Hz reference grid) is paired with the moment the dancer
*should* be at by the music (alignment.expected_perf_times_s — the confirmed or independently
reliable timing baseline), never with a movement-matched moment: being late shows up as different
posture at the count. Metrics are body-relative and normalised by each dancer's own segment
lengths. Each metric gets a reliability for this pair of camera views and this coverage:

* ``numeric`` — the measured difference may be shown as a number (still labelled "estimated 3D");
* ``direction`` — only the direction of the change is shown (depth-dominant metric seen from the
  front or back, or a noisy series);
* ``hidden`` — too little reliable coverage.

Image-plane metrics (knee bend, elbow extension, sideways lean, landing depth = pelvis height) can be
numeric; depth-dominant ones (forward lean, forward reach, step depth, torso/pelvis turn) only when
neither camera faces the dancer from the front or back. No ground truth is available on this machine,
so these limits come from the viewing geometry and the measured noise, not from a validated error.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from app.vision.motion3d import F_IDENTITY, F_LOST, Motion3D, orient
from app.vision.pose.skeleton import BONES, CANONICAL_JOINTS, J

LEFT_RIGHT = [(J(n), J(n.replace("left_", "right_"))) for n in CANONICAL_JOINTS if n.startswith("left_")]


@dataclass(frozen=True)
class Metric:
    key: str
    label: str
    part: str  # body part shown to the dancer
    side: str | None
    unit: str  # deg | leg | arm
    threshold: float  # smallest difference worth a correction
    kind: str  # "plane" | "depth"
    less: str  # what to do when yours is smaller than the reference
    more: str  # ... larger


METRICS: tuple[Metric, ...] = (
    Metric("knee_bend_left", "Left knee bend", "left knee", "left", "deg", 12.0, "plane", "bend your {side} knee more", "bend your {side} knee less"),
    Metric("knee_bend_right", "Right knee bend", "right knee", "right", "deg", 12.0, "plane", "bend your {side} knee more", "bend your {side} knee less"),
    Metric("elbow_ext_left", "Left elbow extension", "left arm", "left", "deg", 15.0, "plane", "straighten your {side} arm more", "keep your {side} elbow a little softer"),
    Metric("elbow_ext_right", "Right elbow extension", "right arm", "right", "deg", 15.0, "plane", "straighten your {side} arm more", "keep your {side} elbow a little softer"),
    Metric("lean_side", "Sideways torso lean", "torso", None, "deg", 8.0, "plane", "lean more to your left", "lean more to your right"),
    Metric("landing_depth", "Landing depth (pelvis drop below standing)", "hips and knees", None, "leg", 0.06, "plane", "land a little higher (less deep)", "sink lower into the landing"),
    Metric("lean_forward", "Forward torso lean", "torso", None, "deg", 10.0, "depth", "lean further forward", "stay more upright (lean forward less)"),
    Metric("reach_forward_left", "Left arm forward reach", "left arm", "left", "arm", 0.15, "depth", "reach further forward with your {side} arm", "reach less far forward with your {side} arm"),
    Metric("reach_forward_right", "Right arm forward reach", "right arm", "right", "arm", 0.15, "depth", "reach further forward with your {side} arm", "reach less far forward with your {side} arm"),
    Metric("step_depth", "Step depth (front foot)", "legs", None, "leg", 0.12, "depth", "step further forward", "take a shorter step"),
    # yaw + = turned to the dancer's left (relative to their own typical direction): smaller than the
    # reference = turned further to the right
    Metric("torso_turn", "Torso turn", "upper body", None, "deg", 15.0, "depth", "turn your upper body further to your left", "turn your upper body further to your right"),
    Metric("pelvis_turn", "Pelvis turn", "hips", None, "deg", 15.0, "depth", "turn your hips further to your left", "turn your hips further to your right"),
)
METRIC = {m.key: m for m in METRICS}
SIDE_VIEWS = ("side", "three_quarter")


def _mirror_joints(x: np.ndarray | None) -> np.ndarray | None:
    if x is None:
        return None
    x = x.copy()
    x[..., 0] *= -1
    for a, b in LEFT_RIGHT:
        x[:, [a, b]] = x[:, [b, a]]
    return x


def mirror_motion(m: Motion3D) -> Motion3D:
    """Left <-> right mirror image (for comparisons that matched the performer mirrored). Body frames
    are recomputed from the mirrored joints (a mirrored body's forward axis is not the original's)."""
    joints = _mirror_joints(m.joints)
    valid = m.valid.copy()
    for a, b in LEFT_RIGHT:
        valid[:, [a, b]] = valid[:, [b, a]]
    pr, py, tr, ty = orient(joints, valid)  # type: ignore[arg-type]
    return Motion3D(m.timestamps, m.frame_indices, joints, valid, pr, tr, py, ty, -m.floor_x_m, m.depth_rel, m.flags,  # type: ignore[arg-type]
                    m.segments, {**m.meta, "mirrored": True}, _mirror_joints(m.joints_orig), _mirror_joints(m.joints_flip),
                    None if m.floor_xz_m is None else m.floor_xz_m * np.array([-1.0, 1.0]))  # fmt: skip


def estimate(m: Motion3D, which: str) -> Motion3D | None:
    """The motion as seen by one estimate of the flip test ("orig" or "flip"), or None."""
    x = m.joints_orig if which == "orig" else m.joints_flip
    if x is None:
        return None
    valid = m.valid & np.isfinite(x).all(axis=-1)
    pr, py, tr, ty = orient(x, valid)
    return Motion3D(m.timestamps, m.frame_indices, x, valid, pr, tr, py, ty, m.floor_x_m, m.depth_rel, m.flags, m.segments, m.meta,
                    floor_xz_m=m.floor_xz_m)  # fmt: skip


def flip_disagreement(m: Motion3D, idx: np.ndarray) -> dict[str, np.ndarray] | None:
    """Per metric and sample: |metric on the original-crop estimate - on the mirrored-crop estimate|."""
    a, b = estimate(m, "orig"), estimate(m, "flip")
    if a is None or b is None:
        return None
    sa, sb = metric_series(a, idx), metric_series(b, idx)
    out = {}
    for k in sa:
        d = np.abs(sa[k] - sb[k])
        if k.endswith("_turn"):
            d = np.abs(_wrap(sa[k] - sb[k]))
        out[k] = d
    return out


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    u, v = a - b, c - b
    cos = (u * v).sum(-1) / np.maximum(np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1), 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def _wrap(d: np.ndarray) -> np.ndarray:
    return (d + 180.0) % 360.0 - 180.0


def metric_series(m: Motion3D, idx: np.ndarray) -> dict[str, np.ndarray]:
    """Metric values at frame indices idx (-1 = no frame); NaN where not measurable."""
    ok_frame = idx >= 0
    k = np.where(ok_frame, idx, 0)
    P = m.joints[k].astype(np.float64)
    V = m.valid[k] & ok_frame[:, None] & ((m.flags[k] & (F_IDENTITY | F_LOST)) == 0)[:, None]

    def pt(name: str) -> np.ndarray:
        return np.where(V[:, J(name), None], P[:, J(name)], np.nan)

    seg = m.segments
    leg, arm = float(seg.get("leg") or np.nan), float(seg.get("arm") or np.nan)
    out: dict[str, np.ndarray] = {}
    for side in ("left", "right"):
        out[f"knee_bend_{side}"] = 180.0 - _angle(pt(f"{side}_hip"), pt(f"{side}_knee"), pt(f"{side}_ankle"))
        out[f"elbow_ext_{side}"] = _angle(pt(f"{side}_shoulder"), pt(f"{side}_elbow"), pt(f"{side}_wrist"))
    sh = (pt("left_shoulder") + pt("right_shoulder")) / 2
    hip = (pt("left_hip") + pt("right_hip")) / 2
    trunk = sh - hip
    R = m.pelvis_rot[k].astype(np.float64)
    Rt = m.torso_rot[k].astype(np.float64)
    lat, up, fwd = R[:, :, 0], R[:, :, 1], R[:, :, 2]
    out["lean_forward"] = np.degrees(np.arctan2((trunk * fwd).sum(-1), (trunk * up).sum(-1)))
    out["lean_side"] = np.degrees(np.arctan2((trunk * lat).sum(-1), (trunk * up).sum(-1)))
    # Landing depth: pelvis height over the lower foot relative to the dancer's own standing height
    # (90th percentile over the clip), in leg lengths — a constant per-video bias of the model's leg
    # extent (measured by the flip test) cancels.
    ankle_y = np.fmin(pt("left_ankle")[:, 1], pt("right_ankle")[:, 1])
    out["landing_depth"] = (hip[:, 1] - ankle_y - _standing_height(m)) / leg
    for side in ("left", "right"):
        out[f"reach_forward_{side}"] = ((pt(f"{side}_wrist") - pt(f"{side}_shoulder")) * Rt[:, :, 2]).sum(-1) / arm
    step = np.stack([((pt(f"{s}_ankle") - hip) * fwd).sum(-1) for s in ("left", "right")], axis=1)
    out["step_depth"] = np.nanmax(np.where(np.isfinite(step), step, -np.inf), axis=1) / leg
    out["step_depth"][~np.isfinite(out["step_depth"])] = np.nan
    # Turns: each segment's yaw relative to its own typical direction over the clip. The shoulder-vs-
    # hip twist itself is not used: on real clips the model's two flip-test estimates disagreed on it
    # by ~50 degrees (one put the turn in the hips, the other in the shoulders).
    out["torso_turn"] = np.where(ok_frame & np.isfinite(sh[:, 0]), _wrap(m.torso_yaw[k] - _typical(m.torso_yaw)), np.nan)
    out["pelvis_turn"] = np.where(ok_frame & np.isfinite(hip[:, 0]), _wrap(m.pelvis_yaw[k] - _typical(m.pelvis_yaw)), np.nan)
    return out


def _typical(yaw: np.ndarray) -> float:
    """Circular median-like typical direction (deg) of a yaw series."""
    ok = np.isfinite(yaw)
    if not ok.any():
        return 0.0
    r = np.radians(yaw[ok])
    return float(np.degrees(np.arctan2(np.median(np.sin(r)), np.median(np.cos(r)))))


def _standing_height(m: Motion3D) -> float:
    """The dancer's standing pelvis height over the lower foot (90th percentile over the clip)."""
    ok = m.valid[:, [J("left_hip"), J("right_hip")]].all(axis=1) & (m.valid[:, J("left_ankle")] | m.valid[:, J("right_ankle")])
    ok &= (m.flags & (F_IDENTITY | F_LOST)) == 0
    if ok.sum() < 5:
        return float("nan")
    hip_y = (m.joints[ok, J("left_hip"), 1] + m.joints[ok, J("right_hip"), 1]) / 2
    lo = np.fmin(np.where(m.valid[ok, J("left_ankle")], m.joints[ok, J("left_ankle"), 1], np.nan),
                 np.where(m.valid[ok, J("right_ankle")], m.joints[ok, J("right_ankle"), 1], np.nan))  # fmt: skip
    return float(np.nanpercentile(hip_y - lo, 90))


def _noise(m: Motion3D, key: str) -> float:
    """Frame-to-frame noise of a metric at the clip's own frame rate (robust: MAD of the second
    difference over consecutive valid frames, scaled to a standard deviation)."""
    s = metric_series(m, np.arange(len(m.timestamps)))[key]
    d2 = s[2:] - 2 * s[1:-1] + s[:-2]
    d2 = d2[np.isfinite(d2)]
    return float(1.4826 * np.median(np.abs(d2)) / np.sqrt(6)) if len(d2) > 10 else float("nan")


def _nearest(ts: np.ndarray, t: np.ndarray, tol: float) -> np.ndarray:
    i = np.clip(np.searchsorted(ts, t), 1, len(ts) - 1)
    j = np.where(np.abs(ts[i - 1] - t) <= np.abs(ts[i] - t), i - 1, i)
    return np.where(np.abs(ts[j] - t) <= tol, j, -1)


def _window_unc(ur: dict[str, np.ndarray] | None, up: dict[str, np.ndarray] | None, key: str, w: np.ndarray) -> float:
    """Combined flip-test disagreement of both videos over the samples w (mean per video)."""
    if ur is None or up is None:
        return float("nan")
    a, b = ur[key][w], up[key][w]
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    return float(np.hypot(np.mean(a), np.mean(b)))


def count_windows(beats: list[float], t0: float, t1: float) -> list[tuple[int, int, float, float]]:
    """(section index, count 1-8, start, end) per beat interval inside [t0, t1]."""
    out = []
    for i, b in enumerate(beats[:-1]):
        a, e = b, beats[i + 1]
        if e <= t0 or a >= t1:
            continue
        out.append((i // 8, i % 8 + 1, max(a, t0), min(e, t1)))
    return out


def _view(v: str | None) -> str:
    return v or "unknown"


def compare3d(
    ref: Motion3D,
    perf: Motion3D,
    ref_times: list[float],
    expected_perf_times: list[float],
    views: dict[str, str | None],
    mirror_used: bool,
    beats: list[float] | None,
) -> dict[str, Any]:
    if mirror_used:
        perf = mirror_motion(perf)
    t = np.asarray(ref_times, float)
    e = np.asarray(expected_perf_times, float)
    fps_r = 1.0 / max(1e-6, float(np.median(np.diff(ref.timestamps)))) if len(ref.timestamps) > 1 else 30.0
    fps_p = 1.0 / max(1e-6, float(np.median(np.diff(perf.timestamps)))) if len(perf.timestamps) > 1 else 30.0
    ri = _nearest(ref.timestamps, t, 0.6 / fps_r)
    pi = _nearest(perf.timestamps, e, 0.6 / fps_p)
    R = metric_series(ref, ri)
    Pm = metric_series(perf, pi)
    # Flip test: how much the model's two estimates of the same frame disagree (per metric, per sample).
    UR, UP = flip_disagreement(ref, ri), flip_disagreement(perf, pi)
    vr, vp = _view(views.get("reference")), _view(views.get("performance"))
    side_views = vr in SIDE_VIEWS and vp in SIDE_VIEWS
    metrics_out = []
    rel: dict[str, str] = {}
    unc: dict[str, float] = {}

    def _med(u: dict[str, np.ndarray] | None, key: str) -> float:
        if u is None:
            return float("nan")
        v = u[key][np.isfinite(u[key])]
        return float(np.median(v)) if len(v) >= 5 else float("nan")

    for m in METRICS:
        both = np.isfinite(R[m.key]) & np.isfinite(Pm[m.key])
        cov = float(both.mean()) if len(both) else 0.0
        nr, np_ = _noise(ref, m.key), _noise(perf, m.key)
        noise = float(np.nanmax([nr, np_])) if np.isfinite([nr, np_]).any() else float("nan")
        ur, up = _med(UR, m.key), _med(UP, m.key)
        u = float(np.hypot(ur, up)) if np.isfinite(ur) and np.isfinite(up) else float("nan")
        unc[m.key] = u
        fmt_u = (f"{u:.0f}°" if m.unit == "deg" else f"{u:.2f} {m.unit} lengths") if np.isfinite(u) else ""
        if cov < 0.4:
            r, why = "hidden", f"only {cov:.0%} of the compared moments have this measurement in both videos"
        elif np.isfinite(u) and u > m.threshold:
            r, why = "hidden", (f"the model's estimates from the original and the mirrored image disagree by {fmt_u} (median) — "
                                "more than the smallest difference worth correcting")  # fmt: skip
        elif not np.isfinite(u):
            r, why = "direction", "no flip-test evidence for this measurement"
        elif m.kind == "depth" and not side_views:
            r, why = "direction", f"mostly toward/away from the camera in these views ({vr} / {vp}); single-camera depth is too uncertain for numbers"
        elif cov < 0.6 or (np.isfinite(noise) and noise > m.threshold / 3) or u > m.threshold / 2:
            r, why = "direction", f"partly covered, noisy, or flip-test disagreement {fmt_u}"
        else:
            r, why = "numeric", (f"enough coverage; flip-test disagreement {fmt_u}" if m.kind == "plane"
                                 else f"seen from the side in both videos; flip-test disagreement {fmt_u}")  # fmt: skip
        rel[m.key] = r
        d = (Pm[m.key] - R[m.key])[both]
        metrics_out.append({
            "key": m.key, "label": m.label, "unit": m.unit, "kind": m.kind, "reliability": r, "why": why,
            "coverage": round(cov, 3), "noise": round(noise, 4) if np.isfinite(noise) else None,
            "uncertainty": round(u, 4) if np.isfinite(u) else None,
            "mean_diff": round(float(np.mean(d)), 4) if len(d) else None,
            "mean_abs_diff": round(float(np.mean(np.abs(d))), 4) if len(d) else None,
        })  # fmt: skip

    # Per count: the clearest consistent difference.
    windows = count_windows(beats, float(t[0]), float(t[-1])) if beats and len(beats) > 1 else []
    if not windows:  # no 8-count layout: half-second windows labelled by time
        edges = np.arange(t[0], t[-1], 0.5)
        windows = [(-1, 0, float(a), float(min(a + 0.5, t[-1]))) for a in edges]
    cands = []
    for sec, cnt, a, b in windows:
        w = (t >= a) & (t < b)
        n = int(w.sum())
        if n < 3:
            continue
        for m in METRICS:
            if rel[m.key] == "hidden":
                continue
            both = w & np.isfinite(R[m.key]) & np.isfinite(Pm[m.key])
            k = int(both.sum())
            if k < 3 or k / n < 0.6:
                continue
            d = Pm[m.key][both] - R[m.key][both]
            md = float(np.mean(d))
            consistency = float(np.mean(np.sign(d) == np.sign(md)))
            if consistency < 0.7 or abs(md) < m.threshold:
                continue
            # The difference must stand out from the model's own disagreement at this count (flip test),
            # or — without flip evidence — be at least twice the threshold.
            uw = _window_unc(UR, UP, m.key, both)
            u_here = uw if np.isfinite(uw) else unc[m.key]
            if (np.isfinite(u_here) and abs(md) < 2 * u_here) or (not np.isfinite(u_here) and abs(md) < 2 * m.threshold):
                continue
            score = abs(md) / m.threshold * (1.0 if rel[m.key] == "numeric" else 0.75) * consistency
            cands.append((score, sec, cnt, a, b, m, md, consistency, k / n, u_here))
    cands.sort(key=lambda c: c[0], reverse=True)

    def phrase(c: tuple) -> dict[str, Any]:
        score, sec, cnt, a, b, m, md, consistency, cover, u_here = c
        side = m.side
        if side and mirror_used:
            side = "right" if side == "left" else "left"  # say it for the performer's own body
        action = (m.less if md < 0 else m.more).format(side=side or "")
        if mirror_used and m.side is None:
            # compared mirrored: directions in the mirrored frame are the opposite for the performer
            action = action.replace("left", "\0").replace("right", "left").replace("\0", "right")
        part = m.part if not (side and mirror_used) else m.part.replace(m.side or "", side or "")
        numeric = rel[m.key] == "numeric"
        mag = abs(md)
        amount = None
        if numeric:
            amount = f"about {mag:.0f}°" if m.unit == "deg" else (f"about {mag * 100:.0f}% of your leg length" if m.unit == "leg" else f"about {mag:.2f} arm lengths")
        where = f"8-count {sec + 1}, count {cnt}" if sec >= 0 else f"{a:.1f}–{b:.1f} s"
        loop_a, loop_b = (a, b) if b - a >= 1.0 else (max(float(t[0]), (a + b) / 2 - 0.6), min(float(t[-1]), (a + b) / 2 + 0.6))
        return {
            "section": sec, "count": cnt, "where": where, "ref_start_s": round(a, 3), "ref_end_s": round(b, 3),
            "loop_start_s": round(loop_a, 3), "loop_end_s": round(loop_b, 3), "metric": m.key, "label": m.label,
            "body_part": part, "side": side, "direction": "less" if md < 0 else "more", "action": action,
            "text": f"{where} · {part}: {action}" + (f" ({amount})." if amount else " (direction only — estimated 3D)."),
            "difference": round(md, 4) if numeric else None, "unit": m.unit, "reliability": rel[m.key],
            "consistency": round(consistency, 2), "coverage": round(cover, 2), "score": round(score, 2),
            "uncertainty": round(float(u_here), 4) if np.isfinite(u_here) else None,
        }  # fmt: skip

    corrections = [phrase(c) for c in cands[:6]]

    # Synchronised 3D replay from a common virtual angle: each dancer turned so their own median
    # facing direction faces the virtual camera and scaled to a common body height.
    def normalised(mo: Motion3D, idx: np.ndarray) -> list:
        yaw_ok = np.isfinite(mo.pelvis_yaw)
        facing = np.radians(np.degrees(np.arctan2(np.nanmedian(np.sin(np.radians(mo.pelvis_yaw[yaw_ok]))), np.nanmedian(np.cos(np.radians(mo.pelvis_yaw[yaw_ok])))))) if yaw_ok.any() else 0.0
        c, s = np.cos(-facing), np.sin(-facing)
        rot = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        height = float((mo.segments.get("leg") or 0.9) + (mo.segments.get("torso") or 0.5))
        frames = []
        for k in idx:
            if k < 0 or (mo.flags[k] & F_LOST):
                frames.append(None)
                continue
            p = (mo.joints[k].astype(np.float64) @ rot.T) / max(height, 0.3)
            frames.append([None if not mo.valid[k, j] else [round(float(v), 3) for v in p[j]] for j in range(len(p))])
        return frames

    def floor_travel(mo: Motion3D) -> float | None:
        if mo.floor_xz_m is not None:  # world-grounded: furthest distance from the starting point
            p = mo.floor_xz_m[np.isfinite(mo.floor_xz_m).all(axis=1)]
            return round(float(np.linalg.norm(p - p[0], axis=1).max()), 2) if len(p) else None
        x = mo.floor_x_m[np.isfinite(mo.floor_x_m)]
        return round(float(x.max() - x.min()), 2) if len(x) else None

    world = ref.floor_xz_m is not None and perf.floor_xz_m is not None

    return {
        "available": True,
        "views": {"reference": vr, "performance": vp},
        "metrics": metrics_out,
        "correction": corrections[0] if corrections else None,
        "corrections": corrections,
        "no_correction_reason": None if corrections else "No consistent 3D difference above the thresholds at any count.",
        "replay": {
            "times_s": [round(float(v), 3) for v in t],
            "perf_times_s": [round(float(v), 3) for v in e],
            "reference": normalised(ref, ri),
            "performance": normalised(perf, pi),
            "bones": [[J(a), J(b)] for a, b in BONES],
            "joint_names": list(CANONICAL_JOINTS),
        },
        "floor": {
            "reference_travel_m": floor_travel(ref), "performance_travel_m": floor_travel(perf),
            "note": ("Furthest distance from the starting point on the floor, from the 3D model's gravity-aligned world "
                     "trajectory (camera rotation compensated); estimated." if world else
                     "Sideways travel estimated from the image and the dancer's height; distance to the camera is not measured."),
        },  # fmt: skip
        "coverage": {"reference": round(float((ri >= 0).mean()), 3), "performance": round(float((pi >= 0).mean()), 3)},
    }
