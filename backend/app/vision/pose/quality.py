"""Quality report for an analyzed pose sequence (what the user sees next to the analysis)."""

from __future__ import annotations

import numpy as np

from app.schemas.analysis import AnalysisQuality, CameraViewEstimate, CoverageGap, RecoverySummary
from app.vision.pose.sequence import (
    FRAME_AMBIGUOUS,
    FRAME_LOST,
    FRAME_LOW_CONFIDENCE,
    FRAME_STATUS_NAMES,
    FRAME_TRACKED,
    PoseSequence,
)
from app.vision.pose.skeleton import CANONICAL_JOINTS, J

LOW_CONF = 0.5
FEET = ("left_ankle", "right_ankle", "left_heel", "right_heel", "left_toe", "right_toe")


def _fmt(t: float) -> str:
    m, s = divmod(max(0.0, t), 60)
    return f"{int(m)}:{s:05.2f}"


def body_scale_px(seq: PoseSequence) -> float | None:
    """Median 2D torso length (shoulder midpoint to hip midpoint) over confident frames."""
    kp, c = seq.kp2d, seq.conf2d
    idx = [J("left_shoulder"), J("right_shoulder"), J("left_hip"), J("right_hip")]
    ok = (c[:, idx] >= LOW_CONF).all(axis=1) & seq.detected
    if ok.sum() < 3:
        return None
    s = (kp[ok][:, idx[0]] + kp[ok][:, idx[1]]) / 2
    h = (kp[ok][:, idx[2]] + kp[ok][:, idx[3]]) / 2
    return float(np.median(np.linalg.norm(s - h, axis=1)))


def gaps_from_status(seq: PoseSequence, min_duration_s: float = 0.0) -> list[CoverageGap]:
    if seq.frame_status is None or seq.n_frames == 0:
        return []
    st = seq.frame_status
    ts = seq.timestamps
    dt = float(np.median(np.diff(ts))) if len(ts) > 1 else 1 / 30
    reason_of = {FRAME_LOST: "lost", FRAME_AMBIGUOUS: "ambiguous", FRAME_LOW_CONFIDENCE: "low_confidence"}
    gaps: list[CoverageGap] = []
    i = 0
    while i < len(st):
        code = int(st[i])
        if code not in reason_of:
            i += 1
            continue
        k = i
        while k + 1 < len(st) and int(st[k + 1]) == code:
            k += 1
        start, end = float(ts[i]), float(ts[k] + dt)
        if end - start >= min_duration_s:
            gaps.append(CoverageGap(start_s=round(start, 4), end_s=round(end, 4), reason=reason_of[code]))  # type: ignore[arg-type]
        i = k + 1
    return gaps


def camera_view(seq: PoseSequence) -> CameraViewEstimate:
    """Facing direction from the *estimated* 3D hip axis (0 deg = facing the camera)."""
    if seq.kp3d is None:
        return CameraViewEstimate()
    lh, rh = seq.kp3d[:, J("left_hip")], seq.kp3d[:, J("right_hip")]
    ok = seq.detected & np.isfinite(lh).all(axis=1) & np.isfinite(rh).all(axis=1)
    if ok.sum() < 3:
        return CameraViewEstimate()
    x = (lh - rh)[ok]
    x[:, 1] = 0.0  # horizontal component of the hip axis (dancer's left)
    norm = np.linalg.norm(x, axis=1)
    x = x[norm > 1e-6] / norm[norm > 1e-6, None]
    # forward = x_hat cross up(0,1,0) = (-x_z, 0, x_x)
    fwd_x, fwd_z = -x[:, 2], x[:, 0]
    yaw = np.degrees(np.arctan2(fwd_x, fwd_z))
    a = np.abs(yaw)
    classes = np.where(
        a < 30,
        "frontal",
        np.where(a > 150, "back", np.where((a >= 60) & (a <= 120), "side", "three_quarter")),
    )
    fractions = {
        k: round(float(np.mean(classes == k)), 3) for k in ("frontal", "three_quarter", "side", "back")
    }
    dominant = max(fractions, key=fractions.get)  # type: ignore[arg-type]
    q1, q3 = np.percentile(yaw, [25, 75])
    return CameraViewEstimate(
        dominant=dominant,  # type: ignore[arg-type]
        yaw_median_deg=round(float(np.median(yaw)), 1),
        yaw_iqr_deg=round(float(q3 - q1), 1),
        fractions=fractions,
    )


def compute_quality(
    seq: PoseSequence, box_jumps_s: list[float] | None = None, recovery: dict | None = None
) -> AnalysisQuality:
    T = seq.n_frames
    detected = seq.detected
    nd = int(detected.sum())
    provided = seq.provided
    conf = seq.conf2d
    per_joint: dict[str, float] = {}
    for j, name in enumerate(CANONICAL_JOINTS):
        if provided[j] and nd:
            per_joint[name] = round(float(conf[detected, j].mean()), 3)
    mean_conf = float(np.mean(list(per_joint.values()))) if per_joint else 0.0
    low = [n for n, v in per_joint.items() if v < LOW_CONF]
    missing = [n for j, n in enumerate(CANONICAL_JOINTS) if not provided[j]]
    scale = body_scale_px(seq)

    jitter = None
    spikes = 0
    if scale and nd > 3:
        kp = np.where((conf >= LOW_CONF)[..., None] & detected[:, None, None], seq.kp2d, np.nan)
        acc = kp[2:] - 2 * kp[1:-1] + kp[:-2]
        mag = np.linalg.norm(acc, axis=-1) / scale
        if np.isfinite(mag).any():
            jitter = round(float(np.nanmedian(mag)), 4)
        d_prev = np.linalg.norm(kp[1:-1] - kp[:-2], axis=-1)
        d_next = np.linalg.norm(kp[1:-1] - kp[2:], axis=-1)
        d_skip = np.linalg.norm(kp[2:] - kp[:-2], axis=-1)
        with np.errstate(invalid="ignore"):
            spike = (
                (d_prev > 0.35 * scale)
                & (d_next > 0.35 * scale)
                & (d_skip < 0.5 * np.minimum(d_prev, d_next))
            )
        spikes = int(np.any(spike, axis=1).sum())

    counts = {}
    if seq.frame_status is not None:
        for code, name in enumerate(FRAME_STATUS_NAMES):
            n = int(np.sum(seq.frame_status == code))
            if n:
                counts[name] = n
    gaps = gaps_from_status(seq)
    view = camera_view(seq)

    warnings: list[str] = []
    rate = nd / T if T else 0.0
    lost = counts.get("lost", 0)
    amb = counts.get("ambiguous", 0)
    if lost:
        spans = [g for g in gaps if g.reason == "lost"]
        where = ", ".join(f"{_fmt(g.start_s)}–{_fmt(g.end_s)}" for g in spans[:3]) + (
            "…" if len(spans) > 3 else ""
        )
        warnings.append(
            f"The dancer was not found in {lost} of {T} frames ({where}). These frames are left as gaps."
        )
    if amb:
        warnings.append(
            f"In {amb} frames another person overlapped the dancer or several people were visible; those frames are gaps "
            "(the dancer was not guessed). Selecting the dancer on a clear frame helps."
        )
    if counts.get("low_confidence"):
        warnings.append(
            f"Shoulders/hips had low visibility in {counts['low_confidence']} frames; measurements there are less reliable."
        )
    feet = [per_joint.get(f, 0.0) for f in FEET if f in per_joint]
    if feet and float(np.mean(feet)) < LOW_CONF:
        warnings.append(
            "Feet are mostly low-confidence (occluded or out of frame); footwork is not assessed."
        )
    if scale is not None and scale < 60:
        warnings.append(
            f"The dancer is small in the frame (torso ≈ {scale:.0f} px). Pose accuracy improves when the dancer fills more of the frame."
        )
    if view.dominant in ("side", "back"):
        warnings.append(
            f"The dancer is mostly seen from the {view.dominant} (estimated); 2D angle comparisons need a similar camera angle in both videos."
        )
    if rate < 0.5:
        warnings.append(
            "Less than half of the frames have a usable pose; results will cover only part of the movement."
        )
    summary = RecoverySummary.model_validate(recovery) if recovery else None
    if summary is not None:
        unresolved = summary.unresolved_gaps
        seconds = sum(g.end_s - g.start_s for g in unresolved)
        method = (
            f"{'SAM 3' if summary.guide_used == 'sam3' else 'SAM 2'} followed the dancer ({summary.sam_samples} mask samples, "
            f"{len(summary.sam_flags)} sudden mask change(s) flagged) and guided the pose crop"
            if summary.guide_used in ("sam2", "sam3")
            else f"MediaPipe tracking (no SAM 2: {summary.guide_reason or 'not used'})"
        )
        if summary.tracker_requested == "sam3" and summary.guide_used != "sam3":
            method = f"SAM 3 was requested but did not run, so {method[0].lower()}{method[1:]}"
        jumps = summary.jump_check
        if jumps is not None and jumps.breaks:
            method += (
                f"; {len(jumps.breaks)} mask jump(s) were checked against your selection and "
                f"{len(jumps.reacquisitions)} re-trusted after a stable mask that looks like your dancer"
            )
        gate = summary.identity_gate
        if gate is not None:
            method += (
                f"; identity was verified against your selection before the track resumed "
                f"({len(gate.reacquisitions)} re-acquisition(s), {gate.blocked_frames} unverified frame(s) left as gaps"
                + (f", {len(gate.anchor_requests)} place(s) need a new dancer box" if gate.anchor_requests else "")
                + ")"
            )
        warnings.append(
            f"Thorough analysis — {method}. Every frame analysed; retries found the dancer again in {summary.recovered_frames} frames "
            f"and supplied leg annotations in {summary.recovered_leg_frames} frames. "
            + (
                f"{len(unresolved)} gap(s) ({seconds:.1f} s) remain unresolved and are left empty."
                if unresolved
                else "No gaps remain."
            )
        )
    return AnalysisQuality(
        frames_total=T,
        frames_detected=nd,
        detection_rate=round(rate, 4),
        mean_confidence=round(mean_conf, 3),
        per_joint_confidence=per_joint,
        low_confidence_joints=low,
        missing_joints=missing,
        jitter_index=jitter,
        outlier_frames=spikes,
        camera_view=view,
        body_scale_px_median=round(scale, 1) if scale else None,
        identity_switch_suspects_s=[round(t, 3) for t in (box_jumps_s or [])],
        frame_status_counts=counts,
        gaps=gaps,
        recovery=summary,
        warnings=warnings,
    )


__all__ = ["compute_quality", "gaps_from_status", "body_scale_px", "camera_view", "FRAME_TRACKED"]
