"""Pose signal preprocessing (docs/ANALYSIS_METHODS.md §0), 2D.

* confidence masking: joints below ``min_conf`` or in untracked frames become NaN;
* spike removal: only out-and-back jumps (a joint leaves and returns within one frame) — sustained
  fast motion is untouched;
* short gaps (<= 0.1 s) are linearly interpolated and flagged;
* One Euro filter (Casiez et al. 2012) in body-scale units: the cutoff rises with speed, so jitter
  is reduced on slow motion while fast movements keep their amplitude.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from app.vision.pose.sequence import BLOCKED_JOINTS, PoseSequence
from app.vision.pose.skeleton import J

MIN_CONF = 0.5
SPIKE_FRACTION = 0.35
MAX_GAP_S = 0.1
ONE_EURO_MIN_CUTOFF = 1.7  # Hz
# beta = 2.0: measured to keep 97 % of a 0.25 s arm swing and 94 % of a 2 Hz dance movement while
# reducing stationary jitter by ~78 % (beta 0.3 flattened a 2 Hz movement to 76 % — too smooth).
ONE_EURO_BETA = 2.0  # per (body lengths / s)
ONE_EURO_D_CUTOFF = 1.0  # Hz


@dataclass
class CleanPose:
    times: np.ndarray  # (T,)
    kp: np.ndarray  # (T, J, 2) px, NaN where invalid (filtered)
    conf: np.ndarray  # (T, J) original confidences
    valid: np.ndarray  # (T, J) usable joints after cleaning
    interpolated: np.ndarray  # (T, J) filled short gaps
    scale: float  # sequence body scale (median torso length, px)
    n_spikes: int
    detected: np.ndarray  # (T,)


def sequence_scale(kp: np.ndarray, valid: np.ndarray) -> float | None:
    idx = [J("left_shoulder"), J("right_shoulder"), J("left_hip"), J("right_hip")]
    ok = valid[:, idx].all(axis=1)
    if ok.sum() < 3:
        return None
    s = (kp[ok][:, idx[0]] + kp[ok][:, idx[1]]) / 2
    h = (kp[ok][:, idx[2]] + kp[ok][:, idx[3]]) / 2
    return float(np.median(np.linalg.norm(s - h, axis=1)))


def remove_spikes(kp: np.ndarray, scale: float, fraction: float = SPIKE_FRACTION) -> tuple[np.ndarray, int]:
    """NaN out samples that jump away by > fraction*scale and come straight back.

    Sequential per joint against the last *kept* sample, so a removed spike never makes its
    normal neighbour look like a spike, and a sustained fast move (no return) is kept."""
    out = kp.copy()
    T, nj = kp.shape[:2]
    if T < 3:
        return out, 0
    thr = fraction * scale
    removed = 0
    finite = np.isfinite(kp).all(axis=-1)
    for j in range(nj):
        last = None  # last kept valid sample
        for t in range(T - 1):
            if not finite[t, j]:
                continue
            if last is not None and finite[t + 1, j]:
                p, c, n = out[last, j], kp[t, j], kp[t + 1, j]
                d_prev = float(np.hypot(*(c - p)))
                d_next = float(np.hypot(*(c - n)))
                d_skip = float(np.hypot(*(n - p)))
                if d_prev > thr and d_next > thr and d_skip < 0.5 * min(d_prev, d_next):
                    out[t, j] = np.nan
                    removed += 1
                    continue
            last = t
    return out, removed


def fill_short_gaps(kp: np.ndarray, times: np.ndarray, max_gap_s: float = MAX_GAP_S) -> tuple[np.ndarray, np.ndarray]:
    """Linearly interpolate NaN runs no longer than ``max_gap_s`` between valid samples."""
    out = kp.copy()
    filled = np.zeros(kp.shape[:2], bool)
    T, nj = kp.shape[:2]
    for j in range(nj):
        valid = np.isfinite(kp[:, j]).all(axis=-1)
        t = 0
        while t < T:
            if valid[t]:
                t += 1
                continue
            start = t
            while t < T and not valid[t]:
                t += 1
            end = t  # first valid after the run (or T)
            if start == 0 or end >= T:
                continue
            if times[end] - times[start - 1] > max_gap_s + 1e-9 + (times[end] - times[end - 1]):
                continue
            a, b = kp[start - 1, j], kp[end, j]
            span = times[end] - times[start - 1]
            for k in range(start, end):
                w = (times[k] - times[start - 1]) / span
                out[k, j] = a + (b - a) * w
                filled[k, j] = True
    return out, filled


def _alpha(cutoff: float, dt: float) -> float:
    tau = 1.0 / (2 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


def one_euro(
    x: np.ndarray,
    t: np.ndarray,
    min_cutoff: float = ONE_EURO_MIN_CUTOFF,
    beta: float = ONE_EURO_BETA,
    d_cutoff: float = ONE_EURO_D_CUTOFF,
) -> np.ndarray:
    """One Euro filter of a 1D signal; NaN breaks the signal into independently filtered runs."""
    out = np.full_like(x, np.nan, dtype=np.float64)
    x_prev = dx_prev = None
    t_prev = None
    for i in range(len(x)):
        xi = x[i]
        if not math.isfinite(xi):
            x_prev = dx_prev = t_prev = None
            continue
        if x_prev is None:
            out[i] = xi
            x_prev, dx_prev, t_prev = xi, 0.0, t[i]
            continue
        dt = max(float(t[i] - t_prev), 1e-6)
        dx = (xi - x_prev) / dt
        a_d = _alpha(d_cutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * dx_prev
        a = _alpha(min_cutoff + beta * abs(dx_hat), dt)
        x_hat = a * xi + (1 - a) * x_prev
        out[i] = x_hat
        x_prev, dx_prev, t_prev = x_hat, dx_hat, t[i]
    return out


def clean(seq: PoseSequence, min_conf: float = MIN_CONF) -> CleanPose:
    kp = seq.kp2d.astype(np.float64).copy()
    valid = (seq.conf2d >= min_conf) & seq.detected[:, None] & np.isfinite(kp).all(axis=-1)
    blocked = seq.raw.get(BLOCKED_JOINTS)
    if blocked is not None:
        valid &= ~blocked
    kp[~valid] = np.nan
    scale = sequence_scale(kp, valid)
    if scale is None or scale <= 1:
        boxes = seq.bbox[np.isfinite(seq.bbox).all(axis=1)]
        scale = float(np.median(boxes[:, 3] - boxes[:, 1]) / 3.0) if len(boxes) else 100.0
    kp, n_spikes = remove_spikes(kp, scale)
    kp, filled = fill_short_gaps(kp, seq.timestamps)
    if blocked is not None:
        kp[blocked] = np.nan  # preserve explicit recovery vetoes through alignment and scoring
    out = np.full_like(kp, np.nan)
    for j in range(kp.shape[1]):
        for d in range(2):
            out[:, j, d] = one_euro(kp[:, j, d] / scale, seq.timestamps) * scale
    valid_final = np.isfinite(out).all(axis=-1)
    return CleanPose(
        times=seq.timestamps.astype(np.float64),
        kp=out,
        conf=seq.conf2d.astype(np.float64),
        valid=valid_final,
        interpolated=filled & valid_final,
        scale=float(scale),
        n_spikes=n_spikes,
        detected=seq.detected.copy(),
    )
