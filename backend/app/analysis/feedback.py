"""Deterministic, evidence-based feedback (docs/ANALYSIS_METHODS.md §6, 2D subset).

A finding is produced only where
* both poses cover the window (>= 70 % of aligned frames valid for the rule's joints),
* the difference is large (rule threshold) AND consistent (>= 70 % of frames share the sign),
and it carries its measurement, confidence (with plain-language reasons), time ranges and a
practice suggestion. Low-confidence findings are returned with ``suppressed=True``.
No message is produced without a measurement behind it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.analysis.features2d import ANGLE_BY_KEY
from app.schemas.comparison import Finding, Measurement, PracticeSuggestion

WINDOW_S = 1.0
HOP_S = 0.5
MIN_COVERAGE = 0.7
MIN_SIGN_CONSISTENCY = 0.7
MAX_FINDINGS = 20
MAX_PER_RULE = 4


@dataclass(frozen=True)
class AngleRule:
    """Templates are phrased for the performer: ``{side}`` is the performer's own side (which is the
    reference's opposite side when the comparison was mirrored); ``{left}``/``{right}`` are frame
    directions in the performer's video."""

    key: str  # feature key (features2d.ANGLES)
    threshold: float  # degrees
    positive: str  # message when performance - reference > 0
    negative: str
    tip: str
    limb: str | None = None  # body part named in mirrored messages ("arm", "elbow", ...)


SIDE = {"l": "left", "r": "right"}
OPPOSITE = {"left": "right", "right": "left"}

RULES: tuple[AngleRule, ...] = tuple(
    r
    for side in ("l", "r")
    for r in (
        AngleRule(
            f"arm_elevation_{side}",
            15.0,
            "Your {side} arm was higher than the reference",
            "Your {side} arm remained lower than the reference",
            "Watch your {side} elbow height against the reference at reduced speed.",
            "arm",
        ),
        AngleRule(
            f"elbow_flexion_{side}",
            20.0,
            "Your {side} elbow was more bent than the reference",
            "Your {side} elbow was straighter than the reference",
            "Match the bend of your {side} elbow; pause on the frame and compare the forearm angle.",
            "elbow",
        ),
        AngleRule(
            f"leg_lift_{side}",
            15.0,
            "Your {side} leg was lifted higher than the reference",
            "Your {side} leg was lifted less than the reference",
            "Focus on how high your {side} knee comes up relative to your hips.",
            "leg",
        ),
        AngleRule(
            f"knee_flexion_{side}",
            15.0,
            "Your {side} knee was more bent than the reference",
            "Your {side} knee was straighter than the reference",
            "Match the depth of your {side} knee bend.",
            "knee",
        ),
    )
) + (
    AngleRule(
        "torso_tilt",
        10.0,
        "Your torso tilted more toward the {right} side of the frame than the reference",
        "Your torso tilted more toward the {left} side of the frame than the reference",
        "Keep your shoulders stacked over your hips the way the reference does.",
    ),
)


def rule_side(key: str) -> str | None:
    """Reference body side a rule measures ("left"/"right"), or None for whole-body rules."""
    return SIDE[key[-1]] if key.endswith(("_l", "_r")) else None


def phrase_for_performer(rule: AngleRule, mirrored: bool) -> tuple[dict[str, str], str | None]:
    """Template fields describing the performer's own body, and the performer's side.

    A mirrored comparison matches the reference's left limb with the performer's right limb (and
    flips left/right frame directions), so the words must follow the performer's actual body."""
    ref_side = rule_side(rule.key)
    perf_side = (OPPOSITE[ref_side] if mirrored else ref_side) if ref_side else None
    fields = {"left": "right", "right": "left"} if mirrored else {"left": "left", "right": "right"}
    if perf_side:
        fields["side"] = perf_side
    return fields, perf_side


def focus_joints(feature: str) -> list[str]:
    """Joints to highlight / practise for a feature (the limb it measures)."""
    if feature == "torso_tilt":
        return ["left_shoulder", "right_shoulder", "left_hip", "right_hip"]
    side = "left" if feature.endswith("_l") else "right"
    if feature.startswith(("arm_", "elbow_")):
        return [f"{side}_shoulder", f"{side}_elbow", f"{side}_wrist"]
    return [f"{side}_hip", f"{side}_knee", f"{side}_ankle"]


def severity_for(diff: float, threshold: float) -> str:
    a = abs(diff)
    if a >= 2.3 * threshold:
        return "major"
    if a >= 1.5 * threshold:
        return "moderate"
    return "minor"


def level_for(conf: float) -> str:
    return "high" if conf >= 0.7 else "medium" if conf >= 0.45 else "low"


@dataclass
class AlignedPair:
    """Aligned feature values on the reference grid (perf sampled at f(t))."""

    times: np.ndarray  # ref grid times (aligned range)
    perf_times: np.ndarray  # matched performance times
    ref: dict[str, np.ndarray]
    perf: dict[str, np.ndarray]
    ref_conf: dict[str, np.ndarray]
    perf_conf: dict[str, np.ndarray]
    unreliable: np.ndarray  # (N,) bool, inside an unreliable alignment section


def _windows(n: int, rate: float) -> list[tuple[int, int]]:
    w = max(2, int(round(WINDOW_S * rate)))
    h = max(1, int(round(HOP_S * rate)))
    if n < w:
        return [(0, n)] if n >= 2 else []
    return [(s, s + w) for s in range(0, n - w + 1, h)]


def _performer_region(region: str, mirrored: bool) -> str:
    """Body region named for the performer ("left_arm" <-> "right_arm" when compared mirrored)."""
    if not mirrored:
        return region
    if region.startswith("left_"):
        return "right_" + region[5:]
    if region.startswith("right_"):
        return "left_" + region[6:]
    return region


def angle_findings(
    pair: AlignedPair,
    rate: float,
    view_factor: float,
    view_reason: str | None,
    reliability_threshold: float,
    ref_bounds: tuple[float, float],
    mirrored: bool = False,
) -> list[Finding]:
    """``mirrored``: the performance was compared mirrored (its left/right labels swapped), so
    messages, tips and ``side`` name the performer's actual limb; ``joints`` stay the reference's
    joint names (the performer's are the left/right-swapped names)."""
    out: list[Finding] = []
    for rule in RULES:
        if rule.key not in pair.ref:
            continue
        r, p = pair.ref[rule.key], pair.perf[rule.key]
        rc, pc = pair.ref_conf[rule.key], pair.perf_conf[rule.key]
        if rule.key == "torso_tilt":
            d = (p - r + 180.0) % 360.0 - 180.0
        else:
            d = p - r
        valid = np.isfinite(d)
        hits: list[tuple[int, int, int]] = []  # (start, end, sign)
        for s, e in _windows(len(d), rate):
            v = valid[s:e]
            if v.mean() < MIN_COVERAGE:
                continue
            seg = d[s:e][v]
            mean = float(seg.mean())
            if abs(mean) < rule.threshold:
                continue
            sign = 1 if mean > 0 else -1
            if np.mean(np.sign(seg) == sign) < MIN_SIGN_CONSISTENCY:
                continue
            if hits and hits[-1][2] == sign and s <= hits[-1][1]:
                hits[-1] = (hits[-1][0], e, sign)  # merge overlapping windows of the same sign
            else:
                hits.append((s, e, sign))
        adef = ANGLE_BY_KEY[rule.key]
        fields, perf_side = phrase_for_performer(rule, mirrored)
        ref_side = rule_side(rule.key)
        for s, e, sign in hits:
            v = valid[s:e]
            seg_d = d[s:e][v]
            mean = float(seg_d.mean())
            ref_mean = float(np.nanmean(r[s:e][v]))
            perf_mean = float(np.nanmean(p[s:e][v]))
            joint_conf = float(np.mean(np.minimum(rc[s:e][v], pc[s:e][v])))
            align_factor = max(0.3, 1.0 - float(pair.unreliable[s:e].mean()))
            conf = float(np.clip(joint_conf * view_factor * align_factor, 0.0, 1.0))
            reasons = []
            if joint_conf < 0.85:
                reasons.append(f"Landmark visibility for {adef.label.lower()} averaged {joint_conf:.0%} in this section.")
            if view_factor < 1.0 and view_reason:
                reasons.append(view_reason)
            if align_factor < 0.85:
                reasons.append("Part of this section could not be aligned reliably between the two videos.")
            t0, t1 = float(pair.times[s]), float(pair.times[e - 1])
            pt0, pt1 = float(pair.perf_times[s]), float(pair.perf_times[e - 1])
            sev = severity_for(mean, rule.threshold)
            msg = (rule.positive if sign > 0 else rule.negative).format(**fields)
            note = ""
            if mirrored:
                note = f"; matched with the reference's {ref_side} {rule.limb}, mirrored" if ref_side else "; compared mirrored"
            label = adef.label
            if mirrored and ref_side:
                label = f"{adef.label} (your {perf_side} {rule.limb}, compared mirrored)"
            pad = 0.5
            out.append(
                Finding(
                    id=f"{rule.key}-{s}",
                    kind="angle",
                    feature=rule.key,
                    region=_performer_region(adef.region, mirrored),  # type: ignore[arg-type]
                    side=perf_side or adef.side,  # type: ignore[arg-type]
                    severity=sev,  # type: ignore[arg-type]
                    ref_start_s=round(t0, 3),
                    ref_end_s=round(t1, 3),
                    perf_start_s=round(pt0, 3),
                    perf_end_s=round(pt1, 3),
                    measurement=Measurement(
                        statistic="mean",
                        reference_value=round(ref_mean, 1),
                        performance_value=round(perf_mean, 1),
                        difference=round(mean, 1),
                        unit="deg",
                    ),
                    confidence=round(conf, 3),
                    reliability=level_for(conf),  # type: ignore[arg-type]
                    reliability_reasons=reasons,
                    estimated_depth=False,
                    message=f"{msg} ({abs(mean):.0f}° on average{note}).",
                    detail=(
                        f"{label}: reference {ref_mean:.0f}°, you {perf_mean:.0f}° (mean over {t1 - t0 + 1 / rate:.1f} s of "
                        "matched movement). Measured as a 2D angle in the image plane from MediaPipe landmarks; it assumes both "
                        "videos were filmed from a similar angle."
                    ),
                    practice=PracticeSuggestion(
                        ref_start_s=round(max(ref_bounds[0], t0 - pad), 3),
                        ref_end_s=round(min(ref_bounds[1], t1 + pad), 3),
                        playback_rate=0.5 if sev == "major" else 0.75,
                        focus_joints=focus_joints(adef.key),
                        tip=rule.tip.format(**fields),
                    ),
                    joints=focus_joints(adef.key),
                    suppressed=conf < reliability_threshold,
                )
            )
    return out


def timing_findings(
    times: np.ndarray,
    perf_times: np.ndarray,
    error: np.ndarray,
    reliability: np.ndarray,
    rate: float,
    reliability_threshold: float,
    ref_bounds: tuple[float, float],
) -> list[Finding]:
    """Sustained lateness/earliness (only called when a defensible timing baseline exists)."""
    out: list[Finding] = []
    thr = 0.15
    min_len = int(round(1.0 * rate))
    sign = np.where(error >= thr, 1, np.where(error <= -thr, -1, 0))
    i = 0
    n = len(error)
    while i < n:
        if sign[i] == 0 or not np.isfinite(error[i]):
            i += 1
            continue
        k = i
        while k + 1 < n and sign[k + 1] == sign[i]:
            k += 1
        if k - i + 1 >= min_len:
            seg = error[i : k + 1]
            mean = float(np.mean(seg))
            conf = float(np.clip(np.mean(reliability[i : k + 1]), 0.0, 1.0))
            late = mean > 0
            ms = abs(mean) * 1000
            sev = "major" if ms >= 300 else "moderate" if ms >= 200 else "minor"
            t0, t1 = float(times[i]), float(times[k])
            out.append(
                Finding(
                    id=f"timing-{i}",
                    kind="timing",
                    feature="timing",
                    region="whole_body",
                    side=None,
                    severity=sev,  # type: ignore[arg-type]
                    ref_start_s=round(t0, 3),
                    ref_end_s=round(t1, 3),
                    perf_start_s=round(float(perf_times[i]), 3),
                    perf_end_s=round(float(perf_times[k]), 3),
                    measurement=Measurement(
                        statistic="lag", reference_value=0.0, performance_value=round(mean, 3), difference=round(mean, 3), unit="s"
                    ),
                    confidence=round(conf, 3),
                    reliability=level_for(conf),  # type: ignore[arg-type]
                    reliability_reasons=[] if conf >= 0.85 else [f"Pose reliability averaged {conf:.0%} in this section."],
                    estimated_depth=False,
                    message=f"You were {'behind' if late else 'ahead of'} the reference timing by about {ms:.0f} ms here.",
                    detail=(
                        "Timing is measured against the music: the audio of both videos was matched, so each moment of the "
                        "reference has an expected moment in your video. The difference between where your matching movement "
                        "happened and where it was expected is the timing error."
                    ),
                    practice=PracticeSuggestion(
                        ref_start_s=round(max(ref_bounds[0], t0 - 0.5), 3),
                        ref_end_s=round(min(ref_bounds[1], t1 + 0.5), 3),
                        playback_rate=1.0,
                        focus_joints=[],
                        tip="Count along with the music and land each accent with the reference.",
                    ),
                    joints=[],
                    suppressed=conf < reliability_threshold,
                )
            )
        i = k + 1
    return out


def rank_and_cap(findings: list[Finding]) -> list[Finding]:
    """Keep the most important findings (score = |diff|/threshold x confidence x duration)."""
    thresholds = {r.key: r.threshold for r in RULES}

    def score(f: Finding) -> float:
        thr = thresholds.get(f.feature, 0.15 if f.kind == "timing" else 15.0)
        mag = abs(f.measurement.difference or 0.0) / thr
        dur = max(0.2, f.ref_end_s - f.ref_start_s)
        return mag * f.confidence * dur

    per_rule: dict[str, int] = {}
    kept_visible: list[Finding] = []
    kept_suppressed: list[Finding] = []
    for f in sorted(findings, key=score, reverse=True):
        n = per_rule.get(f.feature, 0)
        if n >= MAX_PER_RULE:
            continue
        per_rule[f.feature] = n + 1
        (kept_suppressed if f.suppressed else kept_visible).append(f)
    visible = kept_visible[:MAX_FINDINGS]
    return sorted(visible + kept_suppressed[:MAX_FINDINGS], key=lambda f: f.ref_start_s)
