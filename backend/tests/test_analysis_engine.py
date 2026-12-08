"""Comparison engine on synthetic motions with known answers (no models, fast)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app.analysis import audio
from app.analysis.beats import track_beats
from app.analysis.compare import VideoContext, compare
from app.analysis.dtw import band_limits, constrained_dtw
from app.analysis.features2d import compute_features
from app.analysis.signal import clean, one_euro, remove_spikes
from app.core.errors import AppError
from app.schemas.comparison import ComparisonOptions, SyncAnchor
from app.vision.pose.skeleton import J
from tests.synth_pose import make_dancer, wave

FPS = 30.0


def times(start: float, end: float) -> np.ndarray:
    return np.arange(int(round(start * FPS)), int(round(end * FPS)) + 1) / FPS


def ctx(seq, has_audio: bool = False) -> VideoContext:
    return VideoContext(label="x", path=Path("/nonexistent.mp4"), fps=FPS, duration=float(seq.end_s) + 1,
                        has_audio=has_audio, start=seq.start_s, end=seq.end_s)  # fmt: skip


def run(ref, perf, **opts):
    options = ComparisonOptions(**{"use_audio_sync": False, **opts})
    return compare(ref, perf, ctx(ref), ctx(perf), options, 0.5, {"reference": "synth", "performance": "synth"})


def test_audio_preview_uses_bounded_real_audio(synthetic_video: Path, counter_video: Path) -> None:
    levels = audio.audio_preview_peaks(synthetic_video, 0, 1)
    assert len(levels) == 72
    assert all(0 <= level <= 1 for level in levels) and max(levels) > 0
    assert audio.audio_preview_peaks(counter_video, 0, 1) == []
    assert audio.audio_preview_peaks(synthetic_video, 2, 1) == []


def test_reference_waveform_works_without_reliable_beats(synthetic_video: Path, counter_video: Path) -> None:
    track = track_beats(synthetic_video, 0.25, 1, include_waveform=True)
    assert not track.reliable and track.waveform_end_s == pytest.approx(1, abs=0.001)
    assert len(track.waveform) == 480 and max(track.waveform) > 0
    assert not track_beats(counter_video, 0, 1, include_waveform=True).waveform


# ---------------------------------------------------------------- features / signal
def test_features_recover_known_angles() -> None:
    t = times(0, 2)
    f = compute_features(clean(make_dancer(t, arm_l=lambda t: np.full_like(t, 90.0), elbow_r=lambda t: np.full_like(t, 45.0))))
    assert np.nanmedian(f.angle["arm_elevation_l"]) == pytest.approx(90.0, abs=1.0)
    assert np.nanmedian(f.angle["arm_elevation_r"]) == pytest.approx(30.0, abs=1.0)
    assert np.nanmedian(f.angle["elbow_flexion_r"]) == pytest.approx(45.0, abs=1.0)
    assert np.nanmedian(f.angle["torso_tilt"]) == pytest.approx(0.0, abs=0.5)


def test_one_euro_keeps_fast_movement_and_reduces_jitter() -> None:
    t = np.arange(0, 3, 1 / FPS)
    # A fast 0.25 s arm swing (90 degrees -> ~1.2 body lengths of wrist travel).
    swing = np.where((t > 1.0) & (t < 1.25), np.sin((t - 1.0) / 0.25 * np.pi), 0.0) * 1.2
    out = one_euro(swing, t)
    assert out.max() - out.min() > 0.9 * (swing.max() - swing.min())
    rng = np.random.default_rng(0)
    still = 0.5 + rng.normal(0, 0.01, len(t))
    assert np.std(np.diff(one_euro(still, t))) < 0.6 * np.std(np.diff(still))
    # An ordinary 2 Hz dance movement keeps >= 90 % of its amplitude.
    dance = 0.5 * np.sin(2 * np.pi * 2 * t)
    out = one_euro(dance, t)[30:]
    assert out.max() - out.min() > 0.9 * 1.0


def test_spikes_removed_only_when_out_and_back() -> None:
    kp = np.zeros((10, 1, 2))
    kp[4, 0] = [100, 0]  # one-frame spike
    kp[6:, 0] = [80, 0]  # sustained fast move: must stay
    out, n = remove_spikes(kp, scale=100)
    assert n == 1 and np.isnan(out[4, 0]).all() and np.isfinite(out[6:]).all()


# ---------------------------------------------------------------- comparison
def test_identical_performances_have_no_findings() -> None:
    t = times(0, 6)
    seq = make_dancer(t, arm_l=wave(60, 40, 2.0), arm_r=wave(50, 30, 1.5), elbow_l=wave(30, 20, 1.0))
    res = run(seq, make_dancer(t, arm_l=wave(60, 40, 2.0), arm_r=wave(50, 30, 1.5), elbow_l=wave(30, 20, 1.0)))
    s = res.summary
    assert s.overall_pose_difference_deg < 2.0
    assert s.pose_match_fraction > 0.95
    assert [f for f in res.findings if not f.suppressed] == []
    assert s.frames_compared >= 85  # ~6 s at 15 Hz: nothing skipped at the ends
    assert not any("estimated from the movement" in w for w in s.warnings)  # aligned trims: no shift


def test_lower_right_arm_is_reported_with_side_time_and_measurement() -> None:
    t = times(0, 6)
    ref = make_dancer(t, arm_r=lambda t: np.where((t > 2) & (t < 4), 100.0, 30.0))
    perf = make_dancer(t, arm_r=lambda t: np.where((t > 2) & (t < 4), 70.0, 30.0))
    res = run(ref, perf)
    hits = [f for f in res.findings if f.feature == "arm_elevation_r" and not f.suppressed]
    assert hits, [f.message for f in res.findings]
    f = hits[0]
    assert "right arm remained lower" in f.message
    assert f.region == "right_arm" and f.side == "right"
    assert f.measurement.difference == pytest.approx(-30.0, abs=4.0)
    assert 1.6 <= f.ref_start_s <= 2.6 and 3.4 <= f.ref_end_s <= 4.4
    assert not any(x.feature == "arm_elevation_l" and not x.suppressed for x in res.findings)


def test_mirrored_performance_is_detected() -> None:
    t = times(0, 6)
    ref = make_dancer(t, arm_l=wave(90, 60, 2.0), arm_r=lambda t: np.full_like(t, 20.0), elbow_l=wave(40, 30, 1.3))
    perf = ref.mirrored()
    res = run(ref, perf, mirror="auto")
    assert res.summary.mirror_used is True
    assert res.summary.overall_pose_difference_deg < 3.0
    assert run(ref, perf, mirror="off").summary.overall_pose_difference_deg > 15.0


def test_mirrored_findings_name_the_performers_own_limb() -> None:
    """Learned facing the screen: the performer's RIGHT arm copies the reference's LEFT arm. A
    difference in that limb must be phrased for the performer's right arm."""
    t = times(0, 6)
    ref = make_dancer(t, arm_l=wave(90, 50, 2.0), arm_r=lambda t: np.full_like(t, 20.0))
    lower = lambda tt: wave(90, 50, 2.0)(tt) - np.where((tt > 2) & (tt < 4), 35.0, 0.0)  # noqa: E731
    seen_in_mirror = make_dancer(t, arm_l=lower, arm_r=lambda t: np.full_like(t, 20.0))
    perf = seen_in_mirror.mirrored()  # as filmed: the changed limb is the performer's right arm
    res = run(ref, perf, mirror="auto")
    assert res.summary.mirror_used is True
    hits = [f for f in res.findings if f.feature == "arm_elevation_l" and not f.suppressed]
    assert hits, [f.message for f in res.findings]
    f = hits[0]
    assert f.message.startswith("Your right arm remained lower"), f.message
    assert "reference's left arm, mirrored" in f.message
    assert f.side == "right" and f.region == "right_arm" and "right elbow" in f.practice.tip
    assert f.joints[0] == "left_shoulder"  # joints keep the reference's names (the UI swaps them for the performer)


@pytest.mark.parametrize("lead", [2.0, 4.0])
def test_trims_covering_different_music_compare_only_the_shared_part(lead: float) -> None:
    """A perfect performance whose trim starts `lead` s later in the music. With a timing baseline
    only the stretch both trims cover is compared — no invented timing or pose differences."""
    move_l, move_r = wave(60, 50, 1.6), wave(40, 30, 2.2)
    ref = make_dancer(times(0, 12), arm_l=move_l, arm_r=move_r)
    perf = make_dancer(times(lead, 12), arm_l=move_l, arm_r=move_r)  # same musical timeline, trimmed later
    res = run(ref, perf, anchors=[SyncAnchor(ref_time_s=6.0, perf_time_s=6.0)])
    s = res.summary
    assert s.timing.available and s.timing.mean_abs_timing_error_s < 0.08
    assert [f.message for f in res.findings if not f.suppressed] == []
    assert s.overall_pose_difference_deg < 3.0
    assert res.alignment.ref_times_s[0] >= lead - 0.1
    assert s.reference_duration_s == pytest.approx(12 - lead, abs=0.05)
    assert any("only the part both cover" in w for w in s.warnings)


def test_longer_performance_trim_is_restricted_to_the_reference_phrase() -> None:
    """Reference trimmed to one phrase, practice recording left long: with a timing baseline only the
    matching stretch of the performance is used (no forced alignment of the extra minutes)."""
    move_l, move_r = wave(60, 50, 1.6), wave(40, 30, 2.2)
    ref = make_dancer(times(5, 15), arm_l=move_l, arm_r=move_r)
    perf = make_dancer(times(0, 20), arm_l=move_l, arm_r=move_r)
    res = run(ref, perf, anchors=[SyncAnchor(ref_time_s=10.0, perf_time_s=10.0)])
    s = res.summary
    assert [f.message for f in res.findings if not f.suppressed] == []
    assert s.overall_pose_difference_deg < 3.0 and s.timing.mean_abs_timing_error_s < 0.08
    assert 4.4 <= res.alignment.perf_times_s[0] <= 5.6 and 14.4 <= res.alignment.perf_times_s[-1] <= 15.6
    tempo = res.alignment.local_tempo_ratio
    assert 0.85 <= tempo[0] <= 1.15 and 0.85 <= tempo[-1] <= 1.15  # no edge attenuation


@pytest.mark.parametrize("lead", [2.0, 3.0, 4.0, -3.0])
def test_without_audio_trims_on_different_moves_are_paired_by_movement(lead: float) -> None:
    """No timing baseline, perfect performance, but the performance trim starts `lead` s later (or
    earlier) in the choreography. The pairing must follow the movement — no invented differences —
    and timing stays omitted."""
    move_l, move_r, elbow = wave(60, 50, 1.6), wave(40, 30, 2.2), wave(30, 25, 2.9)
    ref = make_dancer(times(0, 12), arm_l=move_l, arm_r=move_r, elbow_l=elbow)
    shifted = lambda fn: (lambda tt: fn(tt + lead))  # noqa: E731 — perf file time 0 = choreography time `lead`
    perf = make_dancer(times(0, 12), arm_l=shifted(move_l), arm_r=shifted(move_r), elbow_l=shifted(elbow))
    res = run(ref, perf)
    s = res.summary
    assert [f.message for f in res.findings if not f.suppressed] == []
    assert s.overall_pose_difference_deg < 3.0
    assert s.timing.available is False
    assert any("estimated from the movement" in w for w in s.warnings)


@pytest.mark.parametrize("late", [2.2, 3.0])
def test_performer_far_behind_the_music_is_timed_not_mismatched(late: float) -> None:
    """Synced by the music, the learner dances the whole phrase `late` s behind — more than the
    alignment band. The moves must still be paired correctly and the lateness reported as timing."""
    arm_l, arm_r, elbow_l = wave(70, 50, 1.7), wave(50, 40, 2.3, 1.0), wave(40, 30, 1.1)

    def dancer(t, lag):
        m = lambda tt: np.maximum(tt - lag, 0.0)  # noqa: E731
        return make_dancer(t, arm_l=lambda tt: arm_l(m(tt)), arm_r=lambda tt: arm_r(m(tt)), elbow_l=lambda tt: elbow_l(m(tt)))

    res = run(dancer(times(0, 16), 0.0), dancer(times(0, 20), late), sync_offset_s=0.0)
    s = res.summary
    assert s.timing.available and s.timing.median_timing_error_s == pytest.approx(late, abs=0.1)
    assert not [f.message for f in res.findings if f.kind == "angle" and not f.suppressed]
    assert any(f.kind == "timing" and "behind" in f.message for f in res.findings)
    assert any("behind the music throughout" in w for w in s.warnings)


def test_trims_sharing_too_little_music_fail_with_hint() -> None:
    move = wave(60, 50, 1.6)
    ref = make_dancer(times(0, 5), arm_l=move)
    perf = make_dancer(times(4.5, 12), arm_l=move)
    with pytest.raises(AppError) as e:
        run(ref, perf, anchors=[SyncAnchor(ref_time_s=4.8, perf_time_s=4.8)])
    assert "share only" in e.value.message and "Trim both videos" in (e.value.hint or "")


def test_timing_values_exist_only_where_timing_is_judged() -> None:
    """Timing errors in the series and timing findings never fall inside unreliable sections."""
    t = times(0, 8)
    move = wave(60, 50, 1.6)
    ref = make_dancer(t, arm_l=move, arm_r=wave(40, 30, 2.2))
    late = lambda tt: np.where(tt < 3, tt, np.maximum(3, tt - 0.4))  # noqa: E731
    perf = make_dancer(t, arm_l=lambda tt: move(late(tt)), arm_r=lambda tt: wave(40, 30, 2.2)(late(tt)),
                       conf=0.95)  # fmt: skip
    res = run(ref, perf, sync_offset_s=0.0)
    ts = np.array(res.series.times_s)
    for sec in res.alignment.unreliable_sections:
        inside = (ts >= sec.start_s) & (ts <= sec.end_s)
        assert all(res.series.timing_error_s[i] is None for i in np.nonzero(inside)[0])
        assert not any(f.kind == "timing" and f.ref_start_s < sec.end_s and f.ref_end_s > sec.start_s for f in res.findings)


def test_timing_is_omitted_without_a_shared_reference() -> None:
    t = times(0, 6)
    seq = make_dancer(t, arm_l=wave(60, 40, 2.0))
    res = run(seq, make_dancer(t, arm_l=wave(60, 40, 2.0)))
    tim = res.summary.timing
    assert tim.available is False and tim.omitted_reason
    assert tim.mean_abs_timing_error_s is None
    assert res.alignment.expected_perf_times_s == []
    assert all(v is None for v in res.series.timing_error_s) or res.series.timing_error_s == []
    assert not any(f.kind == "timing" for f in res.findings)
    assert any("Timing feedback omitted" in w for w in res.summary.warnings)


def test_late_performance_is_not_perfect_timing_with_manual_sync() -> None:
    """The performer does the same moves 0.4 s late from t = 3 s on. With a manual sync (videos start
    together) timing is measured against the expected mapping, so lateness is reported."""
    t = times(0, 8)
    move = wave(60, 50, 1.6)
    ref = make_dancer(t, arm_l=move, arm_r=wave(40, 30, 2.2))
    late = lambda tt: np.where(tt < 3, tt, np.maximum(3, tt - 0.4))  # noqa: E731
    perf = make_dancer(t, arm_l=lambda tt: move(late(tt)), arm_r=lambda tt: wave(40, 30, 2.2)(late(tt)))
    res = run(ref, perf, sync_offset_s=0.0)
    tim = res.summary.timing
    assert tim.available and tim.offset_source == "manual"
    assert tim.mean_abs_timing_error_s > 0.15
    assert any(f.kind == "timing" and "behind" in f.message for f in res.findings)


def test_dtw_recovers_a_known_time_warp() -> None:
    rng = np.random.default_rng(1)
    n = 120
    ref = np.cumsum(rng.normal(size=(n, 3)), axis=0)
    warp = np.clip(np.round(np.arange(n) * 0.8 + 6 * np.sin(np.arange(n) / 15)), 0, 95).astype(int)
    perf = ref[np.searchsorted(warp, np.arange(96))]  # perf[j] = ref frame where warp passes j
    centre = np.arange(n) * 0.8
    lo, hi = band_limits(centre, 25, len(perf))
    rows = [np.linalg.norm(perf[lo[i] : hi[i] + 1] - ref[i], axis=1) for i in range(n)]
    res = constrained_dtw(rows, lo, len(perf), open_frames=5)
    err = [abs(int(j) - int(warp[i])) for i, j in zip(res.i, res.j, strict=True)]
    assert np.median(err) <= 1 and np.mean(err) < 1.5


def test_too_little_pose_coverage_fails_with_hint() -> None:
    t = times(0, 4)
    ref = make_dancer(t)
    perf = make_dancer(t)
    perf.detected[:] = False
    perf.detected[:5] = True
    with pytest.raises(AppError) as e:
        run(ref, perf)
    assert "performance" in e.value.message and e.value.hint


def test_occluded_limb_is_not_compared() -> None:
    """If the reference's right wrist is never visible, no right-elbow finding can be produced."""
    t = times(0, 6)
    ref = make_dancer(t, elbow_r=lambda t: np.full_like(t, 10.0))
    ref.conf2d[:, J("right_wrist")] = 0.1
    perf = make_dancer(t, elbow_r=lambda t: np.full_like(t, 80.0))
    res = run(ref, perf)
    assert not any(f.feature == "elbow_flexion_r" for f in res.findings)
    rs = {r.region: r for r in res.summary.region_scores}
    assert rs["right_arm"].mean_diff_deg is None  # no frame where the whole right arm is visible


def test_anchors_give_manual_timing_baseline() -> None:
    t = times(0, 5)
    seq = make_dancer(t, arm_l=wave(60, 40, 2.0))
    res = run(seq, make_dancer(t, arm_l=wave(60, 40, 2.0)), anchors=[SyncAnchor(ref_time_s=1.0, perf_time_s=1.0)])
    assert res.summary.timing.available and res.summary.timing.mean_abs_timing_error_s < 0.05


# ---------------------------------------------------------------- audio
def test_overlap_correlation_handles_partial_overlap() -> None:
    rng = np.random.default_rng(3)
    base = np.maximum(rng.normal(size=600), 0) ** 2  # sparse onset-like envelope
    ref = base[100:400]  # reference segment
    perf = base[110:500]  # recording starts 10 samples AFTER the reference segment start
    lags, corr = audio.overlap_correlation(ref, perf, min_overlap=150)
    assert lags[int(np.argmax(corr))] == -10
    assert corr.max() > 0.99
