"""Music alignment: source-timestamp sync of the same recording, manual beat offsets (and their
sign), and diagnostics for ambiguous repeated music."""

from __future__ import annotations

import subprocess
import wave as wavfile
from pathlib import Path

import numpy as np
import pytest

from app.analysis import audio
from app.analysis.compare import VideoContext, compare, same_source
from app.schemas.comparison import ComparisonOptions, SyncAnchor
from app.vision.pose.skeleton import J
from tests.synth_pose import make_dancer

FPS = 30.0
SHA = "ab" * 32


def times(start: float, end: float) -> np.ndarray:
    return np.arange(int(round(start * FPS)), int(round(end * FPS)) + 1) / FPS


def vctx(seq, *, sha: str | None = SHA, fps: float = FPS, frames: int = 361, duration: float = 12.0) -> VideoContext:
    return VideoContext(label="x", path=Path("/nonexistent.mp4"), fps=fps, duration=duration, has_audio=False,
                        start=seq.start_s, end=seq.end_s, sha256=sha, frame_count=frames)  # fmt: skip


def moves(shift: float = 0.0) -> dict:
    """The same choreography; `shift` s later in the recording when > 0."""
    return {"arm_l": lambda t: 60 + 50 * np.sin(2 * np.pi * (t + shift) / 1.6),
            "arm_r": lambda t: 40 + 30 * np.sin(2 * np.pi * (t + shift) / 2.2)}  # fmt: skip


@pytest.mark.parametrize(("ref_trim", "perf_trim"), [((0.0, 8.0), (2.0, 10.0)), ((3.0, 12.0), (0.0, 9.0))])
def test_same_recording_syncs_by_source_timestamps_on_the_shared_interval(ref_trim, perf_trim) -> None:
    """The same file uploaded twice and trimmed differently: no audio needed, offset exactly 0 (the
    same moment has the same working-video time), and only the stretch both trims cover is compared."""
    ref = make_dancer(times(*ref_trim), **moves())
    perf = make_dancer(times(*perf_trim), **moves())
    res = compare(ref, perf, vctx(ref), vctx(perf), ComparisonOptions(), 0.5, {"reference": "s", "performance": "s"})
    t = res.summary.timing
    assert t.available and t.offset_source == "source" and t.global_offset_s == 0.0 and t.offset_confidence == 1.0
    assert t.mean_abs_timing_error_s == 0.0  # paired by source timestamps: identity, no warping
    assert np.allclose(res.alignment.perf_times_s, res.alignment.ref_times_s, atol=1e-6)
    lo, hi = max(ref_trim[0], perf_trim[0]), min(ref_trim[1], perf_trim[1])
    assert abs(res.alignment.ref_times_s[0] - lo) <= 0.07 and abs(res.alignment.ref_times_s[-1] - hi) <= 0.07
    assert res.summary.reference_duration_s == pytest.approx(hi - lo, abs=0.1)
    assert any("same recording" in w for w in res.summary.warnings)
    assert res.summary.overall_pose_difference_deg < 2.0


def test_same_hash_on_incompatible_timelines_is_not_treated_as_the_same_source() -> None:
    seq = make_dancer(times(0, 4), **moves())
    a = vctx(seq)
    assert same_source(a, vctx(seq))
    assert not same_source(a, vctx(seq, fps=25.0))  # re-normalised differently
    assert not same_source(a, vctx(seq, frames=300))
    assert not same_source(a, vctx(seq, sha="cd" * 32))
    assert not same_source(vctx(seq, sha=None), vctx(seq, sha=None))


def test_marked_beats_set_the_offset_and_its_sign() -> None:
    """A separate take that starts 2 s later in the music: the beat at reference 5.0 s is at 3.0 s in
    the take, so perf_time = ref_time - 2.0 — the same sign the Studio's preview uses (offset =
    marked performance time - marked reference time)."""
    ref = make_dancer(times(0, 12), **moves())
    perf = make_dancer(times(0, 10), **moves(shift=2.0))
    perf_ctx = vctx(perf, sha="cd" * 32, frames=301, duration=10.0)
    res = compare(ref, perf, vctx(ref), perf_ctx, ComparisonOptions(use_audio_sync=False, anchors=[SyncAnchor(ref_time_s=5.0, perf_time_s=3.0)]),
                  0.5, {"reference": "s", "performance": "s"})  # fmt: skip
    t = res.summary.timing
    assert t.available and t.offset_source == "manual" and t.global_offset_s == pytest.approx(-2.0, abs=1e-6)
    assert t.mean_abs_timing_error_s < 0.06
    expected = np.asarray(res.alignment.expected_perf_times_s)
    assert np.allclose(expected - np.asarray(res.alignment.ref_times_s), -2.0, atol=1e-6)


def _click_track(path: Path, seconds: float, start: float, period: float = 1.37, sr: int = 11025) -> None:
    """Identical drum hits every half period plus an accent each period: music that repeats exactly."""
    t = np.arange(int(seconds * sr)) / sr
    y = np.zeros_like(t)
    rng = np.random.default_rng(7)
    burst = rng.normal(size=int(0.03 * sr)) * np.hanning(int(0.03 * sr))
    k = 0
    beat = -start % (period / 2)
    while beat < seconds - 0.05:
        i = int(beat * sr)
        accent = 1.0 if round((beat + start) / (period / 2)) % 2 == 0 else 0.5
        y[i : i + len(burst)] += accent * burst
        beat += period / 2
        k += 1
    pcm = (np.clip(y / max(1e-9, np.abs(y).max()), -1, 1) * 30000).astype("<i2")
    with wavfile.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def test_repeated_music_is_ambiguous_and_the_candidates_are_reported(tmp_path) -> None:
    """Separate takes of music that repeats every 1.37 s: offsets one repeat apart fit almost equally,
    so no offset is trusted, and the reason names the candidates so the user can mark a beat."""
    subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
    ref, perf = tmp_path / "ref.wav", tmp_path / "perf.wav"
    _click_track(ref, 12.0, start=0.0)
    _click_track(perf, 12.0, start=0.5)  # the take's audio starts 0.5 s later in the music
    a = audio.estimate_offset(ref, 1.0, 11.0, perf, 0.0, 12.0, 12.0)
    assert a is not None and not a.confident
    beat = 1.37 / 2  # the onset envelope hears every hit, so the music repeats every half period
    assert len(a.candidates) >= 2 and a.separation_s is not None
    assert abs(a.separation_s / beat - round(a.separation_s / beat)) < 0.06
    # Every candidate is the true offset (-0.5 s) plus whole repeats: audio alone cannot choose.
    for c in a.candidates:
        k = (c.offset_s + 0.5) / beat
        assert abs(k - round(k)) < 0.06 and c.correlation > 0.9 and c.overlap_s > 5
    assert "ambiguous" in (a.reason or "") and "repeat" not in (a.reason or "") and a.ambiguous


def test_a_confirmed_candidate_is_recorded_and_enables_timing() -> None:
    ref = make_dancer(times(0, 12), **moves())
    perf = make_dancer(times(0, 10), **moves(shift=2.0))
    opts = ComparisonOptions(use_audio_sync=False, anchors=[SyncAnchor(ref_time_s=2.0, perf_time_s=0.0)], sync_confirmation="candidate")
    res = compare(ref, perf, vctx(ref), vctx(perf, sha="cd" * 32, frames=301, duration=10.0), opts, 0.5, {"reference": "s", "performance": "s"})
    t = res.summary.timing
    assert t.available and t.offset_source == "manual" and t.confirmation == "candidate" and not t.needs_confirmation


def test_early_late_needs_enough_reliable_pose_even_with_a_confirmed_offset() -> None:
    ref = make_dancer(times(0, 12), **moves())
    perf = make_dancer(times(0, 10), **moves(shift=2.0))
    weak = perf.timestamps > 2.0  # the performer's torso is unreliable after the first 2 s
    for j in ("left_shoulder", "right_shoulder", "left_hip", "right_hip"):
        perf.conf2d[weak, J(j)] = 0.45
    opts = ComparisonOptions(use_audio_sync=False, anchors=[SyncAnchor(ref_time_s=2.0, perf_time_s=0.0)], sync_confirmation="beat")
    res = compare(ref, perf, vctx(ref), vctx(perf, sha="cd" * 32, frames=301, duration=10.0), opts, 0.5, {"reference": "s", "performance": "s"})
    t = res.summary.timing  # 23 % of the compared moments are reliable (< 25 %)
    assert not t.available and "early/late cannot be measured" in (t.omitted_reason or "")
