"""Take vs take: did another take get closer to the reference on the practised feature?

Both comparisons are measured against the same reference video, so they share the reference
timeline. A feature is compared on the same reference-time samples in both — those inside the
practised interval where the reference and BOTH takes are reliable for that specific feature — so a
take is never "better" merely because the hard moments were missing from it. The same feature key
means the same reference limb; when exactly one take was compared mirrored that limb is a different
side of the performer's body, so the comparison is withheld rather than mixing sides.
"""

from __future__ import annotations

import numpy as np

from app.analysis.features2d import ANGLE_BY_KEY
from app.schemas.comparison import ComparisonResult, FeaturePair, TakeComparison, TakeMeasure

MIN_COMMON_COVERAGE = 0.6  # of the interval's samples
MIN_COMMON_SAMPLES = 8  # ~0.5 s at the 15 Hz analysis rate
SIMILAR_DEG = 3.0  # changes smaller than this are within measurement noise for 2D angles


def feature_validity(result: ComparisonResult, key: str) -> np.ndarray:
    """Per-sample validity of a feature: persisted in new results; derived for older ones (both
    values present, reliable pose, outside unreliable alignment sections)."""
    fp: FeaturePair = result.series.features[key]
    if fp.valid is not None and len(fp.valid) == len(fp.ref):
        return np.asarray(fp.valid, bool)
    t = np.asarray(result.series.times_s, float)
    ok = np.array([a is not None and b is not None for a, b in zip(fp.ref, fp.perf, strict=False)], bool)
    rel = np.asarray(result.series.reliability, float)
    if len(rel) == len(ok):
        ok &= rel >= 0.5
    for sec in result.alignment.unreliable_sections:
        ok &= ~((t >= sec.start_s - 1e-9) & (t <= sec.end_s + 1e-9))
    return ok


def _values(fp: FeaturePair) -> tuple[np.ndarray, np.ndarray]:
    ref = np.array([np.nan if v is None else v for v in fp.ref], float)
    perf = np.array([np.nan if v is None else v for v in fp.perf], float)
    return ref, perf


def compare_takes(
    baseline_id: str,
    baseline: ComparisonResult,
    take_id: str,
    take: ComparisonResult,
    feature: str,
    start: float,
    end: float,
) -> TakeComparison:
    if feature not in baseline.series.features or feature not in take.series.features:
        raise KeyError(feature)
    fp_b, fp_t = baseline.series.features[feature], take.series.features[feature]
    tb, tt = np.asarray(baseline.series.times_s, float), np.asarray(take.series.times_s, float)
    vb, vt = feature_validity(baseline, feature), feature_validity(take, feature)
    rb, pb = _values(fp_b)
    rt, pt = _values(fp_t)
    in_b = np.flatnonzero((tb >= start - 1e-6) & (tb <= end + 1e-6))
    # The take's sample at each baseline sample time (same reference timeline; grids may be shifted).
    step = float(np.median(np.diff(tb))) if len(tb) > 1 else 1 / 15
    common: list[tuple[int, int]] = []
    if len(tt):
        for i in in_b:
            j = int(np.argmin(np.abs(tt - tb[i])))
            if abs(tt[j] - tb[i]) <= step / 2 + 1e-6 and vb[i] and vt[j]:
                common.append((i, j))
    n_int = len(in_b)
    n_common = len(common)
    coverage = n_common / n_int if n_int else 0.0
    bi = np.array([i for i, _ in common], int)
    tj = np.array([j for _, j in common], int)
    d_b = pb[bi] - rb[bi] if n_common else np.zeros(0)
    d_t = pt[tj] - rt[tj] if n_common else np.zeros(0)
    measure = lambda cid, mirror, d, nvalid: TakeMeasure(  # noqa: E731
        comparison_id=cid,
        mirror_used=mirror,
        mean_abs_difference=round(float(np.mean(np.abs(d))), 2) if len(d) else None,
        mean_signed_difference=round(float(np.mean(d)), 2) if len(d) else None,
        valid_samples=nvalid,
    )
    valid_t_in = int(sum(1 for i in in_b if len(tt) and vt[int(np.argmin(np.abs(tt - tb[i])))]))
    base_m = measure(baseline_id, baseline.summary.mirror_used, d_b, int(vb[in_b].sum()) if n_int else 0)
    take_m = measure(take_id, take.summary.mirror_used, d_t, valid_t_in)
    adef = ANGLE_BY_KEY.get(feature)
    label, unit = fp_b.label.split(" — yours")[0], fp_b.unit
    change = None
    if base_m.mean_abs_difference is not None and take_m.mean_abs_difference is not None:
        change = round(take_m.mean_abs_difference - base_m.mean_abs_difference, 2)
    where = f"{start:.2f}–{end:.2f} s of the reference"
    if baseline.summary.mirror_used != take.summary.mirror_used:
        judgement, reason = "withheld", (
            "One take was compared mirrored and the other was not, so this feature is a different side of your body "
            "in the two takes; no improvement judgment is made."
        )
    elif n_common < MIN_COMMON_SAMPLES or coverage < MIN_COMMON_COVERAGE:
        judgement, reason = "withheld", (
            f"Only {n_common} of {n_int} samples ({coverage:.0%}) in {where} are reliable for {label.lower()} in the reference "
            f"and both takes (at least {MIN_COMMON_COVERAGE:.0%} and {MIN_COMMON_SAMPLES} are needed), so there is not "
            "enough shared evidence to say whether this take is closer."
        )
    elif change is not None and change <= -SIMILAR_DEG:
        judgement, reason = "closer", (
            f"On the {n_common} samples in {where} where the reference and both takes are reliable, this take is "
            f"{abs(change):.0f}{'°' if unit == 'deg' else ' ' + unit} closer to the reference."
        )
    elif change is not None and change >= SIMILAR_DEG:
        judgement, reason = "further", (
            f"On the {n_common} samples in {where} where the reference and both takes are reliable, this take is "
            f"{change:.0f}{'°' if unit == 'deg' else ' ' + unit} further from the reference."
        )
    else:
        judgement, reason = "similar", (
            f"On the {n_common} samples in {where} where the reference and both takes are reliable, both takes are within "
            f"{SIMILAR_DEG:.0f}° of each other — about the same."
        )
    return TakeComparison(
        feature=feature,
        label=label,
        unit=unit,
        side=adef.side if adef else None,  # type: ignore[arg-type]
        ref_start_s=round(start, 3),
        ref_end_s=round(end, 3),
        interval_samples=n_int,
        common_samples=n_common,
        common_coverage=round(coverage, 3),
        baseline=base_m,
        take=take_m,
        change=change,
        judgement=judgement,  # type: ignore[arg-type]
        reason=reason,
    )
