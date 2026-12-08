"""Take vs take on the practised feature: same feature, side, units and reference interval, judged
only on samples where the reference and both takes are reliable."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from app.analysis.compare import VideoContext, compare
from app.analysis.takes import compare_takes, feature_validity
from app.schemas.comparison import ComparisonOptions, SyncAnchor
from app.vision.pose.skeleton import J
from tests.synth_pose import make_dancer, wave

FPS = 30.0


def times(start: float, end: float) -> np.ndarray:
    return np.arange(int(round(start * FPS)), int(round(end * FPS)) + 1) / FPS


def ctx(seq) -> VideoContext:
    return VideoContext(label="x", path=Path("/nonexistent.mp4"), fps=FPS, duration=float(seq.end_s) + 1,
                        has_audio=False, start=seq.start_s, end=seq.end_s)  # fmt: skip


def run(ref, perf, **opts):
    options = ComparisonOptions(use_audio_sync=False, anchors=[SyncAnchor(ref_time_s=1.0, perf_time_s=1.0)], **opts)
    return compare(ref, perf, ctx(ref), ctx(perf), options, 0.5, {"reference": "s", "performance": "s"})


T = times(0, 8)
REF = make_dancer(T, arm_l=wave(60, 40, 2.0))


def take(arm_offset: float):
    return make_dancer(T, arm_l=lambda t: 60 + 40 * np.sin(2 * np.pi * t / 2.0) - arm_offset)


def test_a_closer_take_is_reported_on_the_common_reliable_samples() -> None:
    base, better = run(REF, take(25.0)), run(REF, take(5.0))
    tc = compare_takes("a", base, "b", better, "arm_elevation_l", 2.0, 6.0)
    assert tc.unit == "deg" and tc.side == "left" and tc.label.startswith("Left arm")
    assert tc.common_coverage > 0.9 and tc.common_samples >= 50
    # (the alignment absorbs part of a constant offset in a waving arm, so compare the two takes)
    assert tc.baseline.mean_abs_difference > tc.take.mean_abs_difference + 5
    assert tc.judgement == "closer" and tc.change is not None and tc.change < -5


def test_judgment_is_withheld_when_the_take_lacks_reliable_samples_there() -> None:
    occluded = take(5.0)
    hide = (occluded.timestamps >= 2.0) & (occluded.timestamps <= 5.5)
    occluded.conf2d[hide, J("left_elbow")] = 0.1  # the arm is not reliable during most of the moment
    base, other = run(REF, take(25.0)), run(REF, occluded)
    tc = compare_takes("a", base, "b", other, "arm_elevation_l", 2.0, 6.0)
    assert tc.judgement == "withheld" and tc.common_coverage < 0.6 and "not enough shared evidence" in tc.reason
    assert tc.take.valid_samples < tc.interval_samples


def test_mirroring_mismatch_withholds_instead_of_mixing_body_sides() -> None:
    base = run(REF, take(25.0), mirror="off")
    other = run(REF, take(5.0), mirror="off")
    other.summary.mirror_used = True  # as if the second take had been compared mirrored
    tc = compare_takes("a", base, "b", other, "arm_elevation_l", 2.0, 6.0)
    assert tc.judgement == "withheld" and "mirrored" in tc.reason


def test_older_results_without_persisted_validity_are_derived() -> None:
    res = run(REF, take(5.0))
    persisted = feature_validity(res, "arm_elevation_l")
    res.series.features["arm_elevation_l"].valid = None
    derived = feature_validity(res, "arm_elevation_l")
    assert derived.shape == persisted.shape and (derived == persisted).mean() > 0.95
