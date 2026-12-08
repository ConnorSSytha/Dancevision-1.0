"""Compare a performance with a reference (pure function, no DB): ``compare(...) -> ComparisonResult``.

Pipeline (docs/ANALYSIS_METHODS.md, 2D subset used in this release)
1. Clean both pose sequences and compute 2D features (signal.py, features2d.py), resampled to a
   15 Hz analysis grid over each trimmed segment.
2. Timing baseline: a manual sync offset / anchors, or the music (audio cross-correlation) when the
   match is confident. Without one there is NO timing feedback — the trims alone are not a
   defensible statement about when movements *should* happen.
3. Constrained DTW on body-relative limb directions pairs corresponding movements (mirror tested
   when ``mirror='auto'``). Pose differences are measured between matched movements.
4. Only frames where both poses are reliable are compared; coverage is reported per region.
"""

from __future__ import annotations

import contextlib
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.analysis import audio as audio_sync
from app.analysis.dtw import band_limits, constrained_dtw, path_to_mapping
from app.analysis.features2d import (
    ANALYSIS_RATE_HZ,
    ANGLES,
    REGION_SEGMENTS,
    SEGMENTS,
    Features,
    _interp_valid,
    analysis_grid,
    compute_features,
    resample,
    view_class,
)
from app.analysis.feedback import AlignedPair, angle_findings, rank_and_cap, timing_findings
from app.analysis.motion_events import extract_events
from app.analysis.signal import clean
from app.core.config import ANALYSIS_ENGINE_VERSION
from app.core.errors import AppError
from app.database.models import utcnow
from app.schemas.comparison import (
    AlignmentData,
    AlignmentQuality,
    AudioCandidate,
    ComparisonOptions,
    ComparisonResult,
    ComparisonSummary,
    FeaturePair,
    MotionClock,
    MotionEvents,
    RegionScore,
    SyncAnchor,
    TimeSeriesData,
    TimingSummary,
    UnreliableSection,
)
from app.vision.pose.sequence import PoseSequence

SEG_ORDER = tuple(SEGMENTS)
MATCH_DEG = 20.0
MIN_SEGMENTS = 6
MIN_COVERAGE = 0.2
MIN_OVERLAP_S = 1.0  # shortest stretch of music both trims must share when a timing baseline exists
SLOPE_LIMITS = (0.5, 2.0)
CHART_FEATURES = ("arm_elevation_l", "arm_elevation_r", "elbow_flexion_l", "elbow_flexion_r",
                  "knee_flexion_l", "knee_flexion_r", "leg_lift_l", "leg_lift_r", "torso_tilt")  # fmt: skip


@dataclass
class VideoContext:
    label: str
    path: Path
    fps: float
    duration: float
    has_audio: bool
    start: float  # analyzed segment (working-video seconds)
    end: float
    practice_playback_rate: float | None = None
    sha256: str | None = None  # of the original upload
    frame_count: int | None = None


def same_source(ref: VideoContext, perf: VideoContext) -> bool:
    """Both videos are the same recording uploaded twice: identical original SHA-256 and compatible
    working timelines (normalised CFR, frame i at i/fps, same frame rate, frame count and length).
    Then a moment has the same working-video time in both, so source timestamps sync them exactly."""
    return (
        bool(ref.sha256)
        and ref.sha256 == perf.sha256
        and abs(ref.fps - perf.fps) < 1e-6
        and ref.frame_count is not None
        and ref.frame_count == perf.frame_count
        and abs(ref.duration - perf.duration) < 1e-3
    )


@dataclass
class _Desc:
    seg: np.ndarray  # (n, 8, 2)
    vel: np.ndarray  # (n, 8, 2)
    tilt: np.ndarray  # (n,)


def _descriptors(f: Features) -> _Desc:
    seg = np.stack([f.seg[s] for s in SEG_ORDER], axis=1)
    vel = np.full_like(seg, np.nan)
    vel[1:] = seg[1:] - seg[:-1]
    return _Desc(seg=seg, vel=vel, tilt=f.angle["torso_tilt"])


def _cost_rows(R: _Desc, P: _Desc, lo: np.ndarray, hi: np.ndarray) -> list[np.ndarray]:
    rows: list[np.ndarray] = []
    for i in range(len(R.seg)):
        js = np.arange(lo[i], hi[i] + 1)
        dots = (P.seg[js] * R.seg[i][None]).sum(-1)  # (B, 8)
        v_seg = np.isfinite(dots)
        seg_cost = np.where(v_seg, 1.0 - np.clip(dots, -1, 1), 0.0).sum(1)
        dtilt = np.abs((P.tilt[js] - R.tilt[i] + 180.0) % 360.0 - 180.0)
        v_tilt = np.isfinite(dtilt)
        tilt_cost = np.where(v_tilt, np.minimum(dtilt / 90.0, 1.0), 0.0)
        dv = np.linalg.norm(P.vel[js] - R.vel[i][None], axis=-1)
        v_vel = np.isfinite(dv)
        vel_cost = np.where(v_vel, np.minimum(dv / 0.5, 2.0), 0.0).sum(1)
        n = v_seg.sum(1) + v_tilt + 0.5 * v_vel.sum(1)
        cov = (v_seg.sum(1) + v_tilt) / (len(SEG_ORDER) + 1)
        c = (seg_cost + tilt_cost + 0.5 * vel_cost) / np.maximum(n, 1e-9)
        rows.append(np.where(cov >= 0.4, c, np.nan))
    # Frames without enough valid parts neither attract nor block the path.
    finite = np.concatenate([r[np.isfinite(r)] for r in rows]) if rows else np.zeros(0)
    fallback = float(np.percentile(finite, 95)) if len(finite) else 1.0
    return [np.where(np.isfinite(r), r, fallback) for r in rows]


MOTION_SHIFT_MIN_S = 1.0
MIN_TIMING_S = 1.0  # reliable pose at the expected musical moments needed for early/late feedback
MIN_TIMING_FRACTION = 0.25  # smaller trim offsets are handled by the DTW's open begin/end
MOTION_SHIFT_GAIN = 0.75  # the shifted pairing must cost <= 75 % of the assumed alignment
MAX_MUSIC_LAG_S = 4.0  # with a musical baseline: how far off the music a performer is searched for


def _motion_shift(Rd: _Desc, perf_descs: list[_Desc], rate: float, zero: int = 0, max_lag_s: float | None = None) -> float:
    """Global lag (s) at which the limb directions of the two clips match best, relative to the
    pairing ``perf index = ref index + zero`` (the assumed alignment). Returns 0.0 unless a lag of at
    least MOTION_SHIFT_MIN_S is clearly better than the assumed alignment. ``max_lag_s`` limits the
    search (with a musical baseline, so a repetition elsewhere in a long recording is not picked)."""
    n_r = len(Rd.seg)
    best_k, best_c, zero_c = zero, np.inf, np.inf
    for Pd in perf_descs:
        n_p = len(Pd.seg)
        min_overlap = max(int(2.0 * rate), int(0.5 * min(n_r, n_p)))
        k_lo, k_hi = -(n_r - min_overlap), n_p - min_overlap
        if max_lag_s is not None:
            k_lo, k_hi = max(k_lo, zero - int(round(max_lag_s * rate))), min(k_hi, zero + int(round(max_lag_s * rate)))
        for k in range(k_lo, k_hi + 1):
            i0, i1 = max(0, -k), min(n_r, n_p - k)
            if i1 - i0 < min_overlap:
                continue
            dots = (Rd.seg[i0:i1] * Pd.seg[i0 + k : i1 + k]).sum(-1)  # (L, segments)
            ok = np.isfinite(dots)
            frames_ok = ok.sum(1) >= 4
            if frames_ok.sum() < min_overlap // 2:
                continue
            with warnings_off():
                c = float(np.nanmean(np.where(ok & frames_ok[:, None], 1.0 - np.clip(dots, -1, 1), np.nan)))
            if not np.isfinite(c):
                continue
            if k == zero:
                zero_c = min(zero_c, c)
            if c < best_c:
                best_k, best_c = k, c
    if abs(best_k - zero) < MOTION_SHIFT_MIN_S * rate or not best_c < MOTION_SHIFT_GAIN * zero_c:
        return 0.0
    return (best_k - zero) / rate


def _band_saturated(res, lo: np.ndarray, hi: np.ndarray, n_perf: int) -> np.ndarray:  # noqa: ANN001
    """Per path point: the match sits on the edge of the allowed band (not on a clip boundary), i.e.
    the true counterpart may lie outside what the alignment was allowed to consider."""
    i, j = res.i, res.j
    at_lo = (lo[i] > 0) & (j <= lo[i] + 1)
    at_hi = (hi[i] < n_perf - 1) & (j >= hi[i] - 1)
    return at_lo | at_hi


def _longest_run(mask: np.ndarray) -> int:
    return max((b - a + 1 for a, b in _runs(mask)), default=0)


@contextlib.contextmanager
def warnings_off():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        yield


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    out, i, n = [], 0, len(mask)
    while i < n:
        if not mask[i]:
            i += 1
            continue
        k = i
        while k + 1 < n and mask[k + 1]:
            k += 1
        out.append((i, k))
        i = k + 1
    return out


def _seg_angle_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    dots = np.clip((a * b).sum(-1), -1.0, 1.0)
    return np.degrees(np.arccos(dots))


def compare(
    ref_seq: PoseSequence,
    perf_seq: PoseSequence,
    ref: VideoContext,
    perf: VideoContext,
    options: ComparisonOptions,
    reliability_threshold: float,
    backends: dict[str, str],
    progress=None,  # noqa: ANN001 - optional callback(fraction, stage)
) -> ComparisonResult:
    rate = ANALYSIS_RATE_HZ
    say = progress or (lambda f, s: None)
    warnings: list[str] = []

    # ---------------------------------------------------------------- features
    say(0.05, "Computing pose features")
    ref_f = compute_features(clean(ref_seq))
    perf_variants = {"off": perf_seq}
    if options.mirror in ("on", "auto"):
        perf_variants["on"] = perf_seq.mirrored()
    if options.mirror == "on":
        perf_variants.pop("off")
    perf_fs = {k: compute_features(clean(s)) for k, s in perf_variants.items()}
    for label, f in (("reference", ref_f), ("performance", next(iter(perf_fs.values())))):
        cov = float(np.mean(f.core_ok)) if f.core_ok is not None and len(f.core_ok) else 0.0
        if cov < MIN_COVERAGE:
            raise AppError(
                f"Not enough reliable pose data in the {label} video ({cov:.0%} of frames show the dancer's torso).",
                hint="Select the dancer with a box on a clear frame inside the trim, or trim to a part where the dancer is "
                "fully visible, then compare again.",
            )

    ref_start = max(ref.start, options.section_start_s if options.section_start_s is not None else ref.start)
    ref_end = min(ref.end, options.section_end_s if options.section_end_s is not None else ref.end)
    if ref_end - ref_start < 0.5:
        raise AppError("The selected section is shorter than 0.5 s.", hint="Choose a longer section.")
    # ---------------------------------------------------------------- timing baseline
    say(0.2, "Synchronizing")
    rho = options.expected_tempo_ratio or (1.0 / perf.practice_playback_rate if perf.practice_playback_rate else 1.0)
    offset: float | None = None  # perf_time = ref_time + offset (at rho = 1)
    source = "trim"
    offset_conf: float | None = None
    omitted_reason: str | None = None
    audio = None  # audio diagnostics (candidates), when the audio was examined
    if options.sync_offset_s is not None:
        offset, source = perf.start + options.sync_offset_s - ref.start, "manual"
    elif options.anchors:
        offset = float(np.median([a.perf_time_s - a.ref_time_s for a in options.anchors]))
        source = "manual"
    elif same_source(ref, perf):
        # The same recording uploaded twice: the same moment has the same working-video time.
        offset, source, offset_conf = 0.0, "source", 1.0
    elif options.use_audio_sync and ref.has_audio and perf.has_audio:
        audio = audio_sync.estimate_offset(ref.path, ref_start, ref_end, perf.path, perf.start, perf.end, perf.duration)
        if audio is not None and audio.confident:
            offset, source, offset_conf = audio.offset_s, "audio", audio.correlation
        else:
            omitted_reason = (audio.reason if audio is not None else "The audio could not be decoded.") or "No reliable audio match."
    else:
        omitted_reason = (
            "Audio sync is turned off."
            if not options.use_audio_sync
            else "At least one of the videos has no audio track, so there is no shared musical timeline."
        )
    baseline = offset is not None
    anchor = ref_start  # the expected mapping is anchored at the start of the requested section

    # Without a timing baseline the trims are assumed to start on the same move — unless the movement
    # itself clearly says otherwise (e.g. one trim starts a few counts later): then the pairing is
    # shifted by that motion-estimated offset. This only places the alignment; timing stays omitted.
    shift = 0.0
    if not baseline:
        full_ref = _descriptors(resample(ref_f, analysis_grid(ref_start, ref_end, rate)))
        full_perf = [_descriptors(resample(f, analysis_grid(perf.start, perf.end, rate))) for f in perf_fs.values()]
        shift = _motion_shift(full_ref, full_perf, rate)

    def expected(t):  # noqa: ANN001,ANN202 — float or array
        if baseline:
            return anchor + offset + (t - anchor) * rho  # type: ignore[operator]
        return perf.start + shift + (t - anchor) * rho  # trims start together (or motion-shifted); band only

    # With a timing baseline (or a clear motion offset) both trims sit on one timeline. Moments that
    # only one trim covers have no counterpart, so only the stretch both cover is aligned and measured.
    def overlap(extra: float) -> tuple[float, float, float, float]:
        """Reference stretch [c0, c1] whose counterpart (expected time + extra) lies in the performance
        trim, and that counterpart [p0, p1]."""
        e0 = float(expected(anchor)) + extra
        a = max(ref_start, anchor + (perf.start - e0) / rho)
        b = min(ref_end, anchor + (perf.end - e0) / rho)
        return a, b, e0 + (a - anchor) * rho, e0 + (b - anchor) * rho

    perf_start, perf_end = perf.start, perf.end
    event_reference_range = (ref_start, ref_end)
    event_performance_range = (perf_start, perf_end)
    event_clock = None
    lag = 0.0  # performer consistently behind (+) / ahead of (-) the music, estimated from the movement
    if baseline or shift != 0.0:
        c0, c1, p0, p1 = overlap(0.0)
        if c1 - c0 < MIN_OVERLAP_S:
            where = (
                f"the audio places the performance {abs(float(offset)):.1f} s {'later' if offset > 0 else 'earlier'} in its "  # type: ignore[operator]
                "file than the reference"
                if baseline
                else "they seem to start on different moves"
            )
            raise AppError(
                f"The two trims share only {max(0.0, c1 - c0):.1f} s of the {'music' if baseline else 'choreography'}, "
                "too little to compare.",
                hint=f"Trim both videos to the same part of the choreography ({where}).",
            )
        if baseline:
            # An alignment can jump to another repetition of the choreography. Preserve the
            # music overlap before the movement offset changes the alignment's search interval.
            event_reference_range = (c0, c1)
            event_performance_range = (max(perf.start, p0), min(perf.end, p1))
            event_clock = MotionClock(ref_start_s=c0, ref_end_s=c1,
                                      expected_perf_start_s=event_performance_range[0],
                                      expected_perf_end_s=event_performance_range[1])
        if baseline and abs(rho - 1.0) < 1e-6 and source != "source":
            # A performer who is late (or early) by more than the alignment band throughout would be
            # paired with the wrong moves. If the movement clearly matches further off the music,
            # align there; timing is still measured against the music, so it reports the lateness.
            ref_desc = _descriptors(resample(ref_f, analysis_grid(c0, c1, rate)))
            full = analysis_grid(perf.start, perf.end, rate)
            perf_desc = [_descriptors(resample(f, full)) for f in perf_fs.values()]
            lag = _motion_shift(ref_desc, perf_desc, rate, zero=int(round((p0 - perf.start) * rate)),
                                max_lag_s=MAX_MUSIC_LAG_S)  # fmt: skip
            if lag:
                l0, l1, lp0, lp1 = overlap(lag)
                if l1 - l0 >= MIN_OVERLAP_S:
                    c0, c1, p0, p1 = l0, l1, lp0, lp1
                    warnings.append(
                        f"Your movements were about {abs(lag):.1f} s {'behind' if lag > 0 else 'ahead of'} the music "
                        "throughout, so they were matched that far apart; the timing result reports this."
                    )
                else:
                    lag = 0.0
        # The performance grid is exactly the expected stretch (an early or late performer is still
        # matched: the DTW opens its begin/end within 1 s). Extra frames would be pulled into the path.
        perf_start, perf_end = max(perf.start, p0), min(perf.end, p1)
        p0, p1 = perf_start, perf_end
        tol = 0.5 / rate
        if not baseline:
            warnings.append(
                f"The performance trim seems to start {abs(shift):.1f} s {'later' if shift < 0 else 'earlier'} in the "
                "choreography than the reference trim (estimated from the movement, as there is no shared audio), so "
                f"the videos were paired from there: reference {c0:.2f}–{c1:.2f} s, performance {p0:.2f}–{p1:.2f} s."
            )
        elif source == "source":
            warnings.append(
                "Both videos are the same recording (identical original file), so they were synchronised by their "
                "source timestamps"
                + (
                    f"; the trims differ, so only the part both cover was compared: {c0:.2f}–{c1:.2f} s."
                    if c0 > ref_start + tol or c1 < ref_end - tol or p0 > perf.start + tol or p1 < perf.end - tol
                    else "."
                )
            )
        elif c0 > ref_start + tol or c1 < ref_end - tol or p0 > perf.start + tol or p1 < perf.end - tol:
            warnings.append(
                "The trims cover different parts of the music, so only the part both cover was compared: "
                f"reference {c0:.2f}–{c1:.2f} s, performance {p0:.2f}–{p1:.2f} s."
            )
        ref_start, ref_end = c0, c1
    ref_grid = analysis_grid(ref_start, ref_end, rate)
    perf_grid = analysis_grid(perf_start, perf_end, rate)
    R = resample(ref_f, ref_grid)

    dur = ref_end - ref_start
    band_s = options.max_warp_s or (max(1.5, 0.12 * dur) if baseline else max(2.5, 0.25 * dur))
    centre = (expected(ref_grid) + lag - perf_start) * rate
    open_frames = int(round(1.0 * rate))

    # ---------------------------------------------------------------- alignment (+ mirror)
    say(0.35, "Aligning movements")
    Rd = _descriptors(R)
    perf_grids = {key: resample(f, perf_grid) for key, f in perf_fs.items()}
    n_perf = len(perf_grid)

    def align(band: float):  # noqa: ANN202
        lo_, hi_ = band_limits(centre, int(round(band * rate)), n_perf)
        paths = {
            key: constrained_dtw(_cost_rows(Rd, _descriptors(Pk), lo_, hi_), lo_, n_perf, open_frames)
            for key, Pk in perf_grids.items()
        }
        if options.mirror == "auto" and len(paths) == 2:
            c_off, c_on = paths["off"].mean_cost, paths["on"].mean_cost
            use_mirror = bool(c_on < 0.9 * c_off)
            why = f"Alignment cost {c_on:.3f} mirrored vs {c_off:.3f} as filmed; " + (
                "the mirrored version matches clearly better." if use_mirror else "no clear benefit from mirroring."
            )
        else:
            use_mirror = options.mirror == "on"
            why = "Mirroring set manually." if options.mirror != "auto" else None
        return lo_, hi_, paths["on" if use_mirror else "off"], use_mirror, why

    lo, hi, res, mirror_used, evidence = align(band_s)
    # A path that rides the edge of the band for a second or more (e.g. a performer far behind the
    # music) was not allowed to reach its true counterpart: widen the band once and align again.
    max_band_s = max(band_s, min(0.5 * dur, 8.0))
    if not options.max_warp_s and band_s < max_band_s and _longest_run(_band_saturated(res, lo, hi, n_perf)) >= rate:
        band_s = min(max_band_s, 2.0 * band_s)
        lo, hi, res, mirror_used, evidence = align(band_s)
    P = perf_grids["on" if mirror_used else "off"]
    if mirror_used:
        warnings.append("The performance was compared mirrored (left ↔ right), e.g. because it was learned facing the reference video.")

    ref_idx, perf_times, local_cost = path_to_mapping(res, ref_grid, perf_grid)
    if source == "source":
        # The same recording: frames are paired by their source timestamps (identity over the shared
        # trim interval) instead of by movement, so two pose analyses of one recording never warp.
        cost_dtw = np.interp(ref_grid, ref_grid[ref_idx], local_cost) if len(ref_idx) else np.zeros(len(ref_grid))
        ref_idx = np.arange(len(ref_grid))
        perf_times = np.clip(ref_grid + float(offset), perf_grid[0], perf_grid[-1])  # type: ignore[arg-type]
        local_cost = cost_dtw
    times = ref_grid[ref_idx]
    N = len(times)

    # ---------------------------------------------------------------- aligned features
    say(0.6, "Measuring differences")
    gap = 1.6 / rate

    def at_perf(arr: np.ndarray) -> np.ndarray:
        return _interp_valid(perf_grid, arr, perf_times, gap)

    seg_r = {s: R.seg[s][ref_idx] for s in SEG_ORDER}
    seg_p = {}
    for s in SEG_ORDER:
        v = at_perf(P.seg[s])
        n = np.linalg.norm(v, axis=-1, keepdims=True)
        seg_p[s] = v / np.where(n > 1e-9, n, np.nan)
    seg_diff = {s: _seg_angle_diff(seg_r[s], seg_p[s]) for s in SEG_ORDER}  # NaN where either invalid
    stack = np.stack([seg_diff[s] for s in SEG_ORDER], axis=1)
    n_valid = np.isfinite(stack).sum(1)
    rel_ref = R.reliability[ref_idx] if R.reliability is not None else np.zeros(N)
    rel_perf = np.nan_to_num(at_perf(P.reliability)) if P.reliability is not None else np.zeros(N)
    frame_rel = np.minimum(rel_ref, rel_perf)
    reliable = (n_valid >= MIN_SEGMENTS) & (frame_rel >= 0.5)

    region_diff: dict[str, np.ndarray] = {}
    for region, segs in REGION_SEGMENTS.items():
        arr = np.stack([seg_diff[s] for s in segs], axis=1)
        with warnings_off():
            region_diff[region] = np.where(np.isfinite(arr).all(axis=1), np.nanmean(arr, axis=1), np.nan)
    tilt_r = R.angle["torso_tilt"][ref_idx]
    tilt_p = at_perf(P.angle["torso_tilt"])
    region_diff["torso"] = np.abs((tilt_p - tilt_r + 180.0) % 360.0 - 180.0)

    # ---------------------------------------------------------------- unreliable sections
    # NB: a high local DTW cost is NOT treated as unreliable alignment — it is mostly the very pose
    # difference we want to report. Alignment is unreliable where a pose is missing, the warp is
    # saturated, or the path sits on the edge of the allowed band. Differences are not measured there.
    sections: list[UnreliableSection] = []
    min_run = int(round(0.3 * rate))
    for a, b in _runs(frame_rel < 0.3):
        if b - a + 1 >= min_run:
            sections.append(UnreliableSection(start_s=round(float(times[a]), 3), end_s=round(float(times[b]), 3),
                                              reason="The dancer's pose is missing or unreliable in at least one video."))  # fmt: skip
    slope = np.gradient(perf_times, times) if N > 2 else np.ones(N)
    win = max(1, int(round(0.5 * rate)))
    if 2 * win < N:  # moving average, renormalised at the edges (no zero padding)
        kernel = np.ones(2 * win + 1)
        tempo = np.convolve(slope, kernel, mode="same") / np.convolve(np.ones(N), kernel, mode="same")
    else:
        tempo = slope
    for a, b in _runs((tempo <= SLOPE_LIMITS[0] + 0.02) | (tempo >= SLOPE_LIMITS[1] - 0.02)):
        if b - a + 1 >= int(rate):
            sections.append(UnreliableSection(start_s=round(float(times[a]), 3), end_s=round(float(times[b]), 3),
                                              reason="The speed difference here is at the limit of what can be aligned."))  # fmt: skip
    # Matches on the edge of the allowed band: the true counterpart may lie beyond it.
    sat_path = _band_saturated(res, lo, hi, n_perf).astype(float)
    sat = np.interp(ref_idx, res.i, sat_path) > 0.5
    for a, b in _runs(sat):
        if b - a + 1 >= int(round(0.5 * rate)):
            sections.append(UnreliableSection(start_s=round(float(times[a]), 3), end_s=round(float(times[b]), 3),
                                              reason="The matching movement may lie further away in time than the "
                                              "alignment allows (e.g. far behind or ahead of the music)."))  # fmt: skip
    sections.sort(key=lambda s: s.start_s)
    unreliable_mask = np.zeros(N, bool)
    for s in sections:
        unreliable_mask |= (times >= s.start_s - 1e-9) & (times <= s.end_s + 1e-9)

    comparable = reliable & ~unreliable_mask  # frames whose differences are supported by the data

    with warnings_off():  # all-NaN rows (no comparable segment) are expected and stay NaN
        frame_mean = np.nanmean(stack, axis=1)
        frame_max = np.nanmax(stack, axis=1)
    overall = float(np.mean(frame_mean[comparable])) if comparable.any() else None
    match = float(np.mean(frame_max[comparable] <= MATCH_DEG)) if comparable.any() else None
    reliable_fraction = float(comparable.mean()) if N else 0.0

    region_scores = []
    for region, d in region_diff.items():
        ok = np.isfinite(d) & (frame_rel >= 0.5) & ~unreliable_mask
        region_scores.append(
            RegionScore(
                region=region,  # type: ignore[arg-type]
                mean_diff_deg=round(float(np.mean(d[ok])), 2) if ok.sum() >= 3 else None,
                p90_diff_deg=round(float(np.percentile(d[ok], 90)), 2) if ok.sum() >= 3 else None,
                reliable_fraction=round(float(ok.mean()) if N else 0.0, 3),
                n_frames=int(ok.sum()),
            )
        )

    # ---------------------------------------------------------------- timing
    expected_perf = expected(times) if baseline else None
    diag: dict = {"confirmation": options.sync_confirmation if source == "manual" else None}
    if audio is not None:
        diag.update({
            "audio_correlation": audio.correlation,
            "audio_peak_ratio": audio.peak_ratio,
            "audio_candidates": [AudioCandidate(offset_s=c.offset_s, correlation=c.correlation, overlap_s=c.overlap_s) for c in audio.candidates],
            "needs_confirmation": bool(audio.ambiguous) and not baseline,
        })  # fmt: skip
    timing = TimingSummary(available=False, omitted_reason=None, offset_source=source, expected_tempo_ratio=rho, **diag)  # type: ignore[arg-type]
    timing_err = None
    timing_ok = np.zeros(N, bool)  # frames whose timing can be judged
    if baseline:
        timing_err = perf_times - expected_perf  # type: ignore[operator]
        in_perf = (expected_perf >= perf.start - 0.5 / rate) & (expected_perf <= perf.end + 0.5 / rate)  # type: ignore[operator]
        timing_ok = reliable & ~unreliable_mask & in_perf
        ok = timing_ok
        # Early/late is judged only with enough reliable pose at the expected musical moments.
        min_frames = max(5, int(round(MIN_TIMING_S * rate)))
        if ok.sum() >= min_frames and ok.mean() >= MIN_TIMING_FRACTION:
            e = timing_err[ok]
            fit = np.polyfit(times[ok], perf_times[ok], 1)
            timing = TimingSummary(
                available=True,
                global_offset_s=round(float(offset), 4),  # type: ignore[arg-type]
                offset_source=source,  # type: ignore[arg-type]
                offset_confidence=offset_conf,
                expected_tempo_ratio=round(rho, 4),
                observed_tempo_ratio=round(float(fit[0]), 4),
                mean_abs_timing_error_s=round(float(np.mean(np.abs(e))), 4),
                median_timing_error_s=round(float(np.median(e)), 4),
                p90_abs_timing_error_s=round(float(np.percentile(np.abs(e), 90)), 4),
                within_100ms_fraction=round(float(np.mean(np.abs(e) <= 0.1)), 4),
                **diag,
            )
        else:
            omitted_reason = (
                f"The music offset is known ({source}), but only {int(ok.sum())} of {len(ok)} compared moments "
                f"({ok.mean():.0%}) have a reliable pose in both videos at the expected musical time (at least "
                f"{min_frames} and {MIN_TIMING_FRACTION:.0%} are needed), so early/late cannot be measured."
            )
    if not timing.available:
        timing.omitted_reason = omitted_reason or "No shared timing reference."
        warnings.append(
            f"Timing feedback omitted: {timing.omitted_reason} Pose differences are still measured between matching "
            "movements, which are paired by motion."
        )

    # ---------------------------------------------------------------- camera views
    ref_ratio = float(np.nanmedian(R.view_ratio)) if R.view_ratio is not None and np.isfinite(R.view_ratio).any() else None
    perf_ratio = float(np.nanmedian(P.view_ratio)) if P.view_ratio is not None and np.isfinite(P.view_ratio).any() else None
    views = {"reference": view_class(ref_ratio), "performance": view_class(perf_ratio)}
    view_factor, view_reason = 1.0, None
    if ref_ratio is not None and perf_ratio is not None and (
        views["reference"] != views["performance"] or abs(ref_ratio - perf_ratio) > 0.25
    ):
        view_factor = 0.7
        view_reason = (
            f"The videos appear to be filmed from different angles (estimated {views['reference'].replace('_', '-')} vs "
            f"{views['performance'].replace('_', '-')}); 2D angles are less comparable."
        )
        warnings.append(view_reason)

    # ---------------------------------------------------------------- findings
    say(0.8, "Generating feedback")
    pair = AlignedPair(
        times=times,
        perf_times=perf_times,
        ref={k: R.angle[k][ref_idx] for k in R.angle},
        perf={k: at_perf(P.angle[k]) for k in P.angle},
        ref_conf={k: R.angle_conf[k][ref_idx] for k in R.angle_conf},
        perf_conf={k: np.nan_to_num(at_perf(P.angle_conf[k])) for k in P.angle_conf},
        unreliable=unreliable_mask,
    )
    findings = angle_findings(pair, rate, view_factor, view_reason, reliability_threshold, (ref_start, ref_end),
                              mirrored=bool(mirror_used))  # fmt: skip
    if timing.available and timing_err is not None:
        # Timing is judged only where the alignment is reliable and the expected moment exists in the
        # performance video (never across unreliable sections or outside the compared stretch).
        findings += timing_findings(times, perf_times, np.where(timing_ok, timing_err, np.nan), frame_rel, rate,
                                    reliability_threshold, (ref_start, ref_end))  # fmt: skip
    findings = rank_and_cap(findings)
    n_supp = sum(f.suppressed for f in findings)

    if reliable_fraction < 0.5:
        warnings.append(
            f"Only {reliable_fraction:.0%} of the aligned movement had a reliable pose in both videos; "
            "results cover only those parts (see the gaps on the timeline)."
        )
    warnings.append("Measurements are 2D angles in the image plane; depth (forward/back) movement is not assessed in this release.")

    def ser(a: np.ndarray, digits: int = 2) -> list[float | None]:
        return [None if not np.isfinite(v) else round(float(v), digits) for v in a]

    feature_pairs = {}
    for adef in ANGLES:
        if adef.key in CHART_FEATURES:
            k = adef.key
            valid = (
                np.isfinite(pair.ref[k]) & np.isfinite(pair.perf[k])
                & (np.minimum(pair.ref_conf[k], pair.perf_conf[k]) >= 0.5)
                & (frame_rel >= 0.5) & ~unreliable_mask
            )  # fmt: skip
            mirrored_side = mirror_used and adef.side in ("left", "right")
            feature_pairs[adef.key] = FeaturePair(
                label=f"{adef.label} — yours: {'right' if adef.side == 'left' else 'left'} side, mirrored"
                if mirrored_side
                else adef.label,
                unit="deg",
                region=adef.region,  # type: ignore[arg-type]
                ref=ser(pair.ref[adef.key], 1),
                perf=ser(pair.perf[adef.key], 1),
                estimated_depth=False,
                valid=[bool(v) for v in valid],
            )

    summary = ComparisonSummary(
        frames_compared=int(N),
        reference_duration_s=round(ref_end - ref_start, 3),
        performance_duration_s=round(perf_end - perf_start, 3),
        overall_pose_difference_deg=None if overall is None else round(overall, 2),
        pose_match_fraction=None if match is None else round(match, 4),
        pose_match_threshold_deg=MATCH_DEG,
        region_scores=region_scores,
        timing=timing,
        alignment=AlignmentQuality(
            method="constrained DTW on 2D body-relative limb directions (15 Hz)",
            band_s=round(band_s, 2),
            slope_limits=list(SLOPE_LIMITS),
            mean_cost=round(res.mean_cost, 4),
            unreliable_fraction=round(float(unreliable_mask.mean()) if N else 0.0, 4),
        ),
        reliable_fraction=round(reliable_fraction, 4),
        mirror_used=bool(mirror_used),
        mirror_evidence=evidence,
        camera_views=views,  # type: ignore[arg-type]
        n_findings=len(findings) - n_supp,
        n_suppressed=n_supp,
        backends=backends,
        warnings=warnings,
    )
    # Event detection uses each clip's unwarped samples; neither resampling onto the
    # alignment grid nor estimated poses inside a tracking gap can create an event.
    ref_events, ref_paths, ref_event_coverage = extract_events(ref_seq, *event_reference_range)
    perf_events, perf_paths, perf_event_coverage = extract_events(perf_seq, *event_performance_range)
    motion_events = MotionEvents(
        version=2, reference=ref_events, performance=perf_events, pairs=[],
        reference_paths=ref_paths, performance_paths=perf_paths, reference_coverage=ref_event_coverage,
        performance_coverage=perf_event_coverage,
        timing_clock=event_clock,
        comparable_views=view_reason is None and ref_ratio is not None and perf_ratio is not None,
        floor_travel_unavailable_reason="no_calibrated_floor_track",
    )
    say(0.95, "Saving result")
    return ComparisonResult(
        summary=summary,
        alignment=AlignmentData(
            ref_times_s=[round(float(t), 4) for t in times],
            perf_times_s=[round(float(t), 4) for t in perf_times],
            expected_perf_times_s=[round(float(t), 4) for t in expected_perf] if expected_perf is not None else [],
            local_tempo_ratio=[round(float(v), 3) for v in tempo],
            cost=[round(float(v), 4) for v in local_cost],
            unreliable_sections=sections,
            anchors=[SyncAnchor(ref_time_s=a.ref_time_s, perf_time_s=a.perf_time_s) for a in options.anchors],
            global_offset_s=round(float(offset), 4) if baseline else 0.0,  # type: ignore[arg-type]
        ),
        findings=findings,
        series=TimeSeriesData(
            times_s=[round(float(t), 4) for t in times],
            region_diff_deg={k: ser(np.where((frame_rel >= 0.5) & ~unreliable_mask, v, np.nan)) for k, v in region_diff.items()},
            timing_error_s=ser(np.where(timing_ok, timing_err, np.nan), 3) if timing.available and timing_err is not None else [],
            reliability=[round(float(v), 3) for v in frame_rel],
            features=feature_pairs,
        ),
        motion_events=motion_events,
        engine_version=ANALYSIS_ENGINE_VERSION,
        generated_at=utcnow(),
    )
