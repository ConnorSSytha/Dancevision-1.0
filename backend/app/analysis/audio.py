"""Audio-based synchronization between two recordings of the same music.

The onset-strength envelope (log-magnitude spectral flux) of the reference segment is located in
the performance audio by normalized cross-correlation. The result is used as the timing baseline
only when the match is unambiguous (high correlation, clearly better than the next-best lag);
otherwise there is no defensible timing reference and timing feedback is omitted.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from app.core.config import get_settings

SR = 11025
N_FFT = 1024
HOP = 256
ENV_RATE = SR / HOP  # ~43 Hz
MIN_PEAK_CORR = 0.4
MIN_PEAK_RATIO = 1.3  # best peak vs best peak further than 0.25 s away


@dataclass
class AudioCandidate:
    """A local maximum of the onset correlation: perf_time = ref_time + offset_s."""

    offset_s: float
    correlation: float
    overlap_s: float


@dataclass
class AudioOffset:
    """perf_time = ref_time + offset_s (absolute working-video seconds)."""

    offset_s: float
    correlation: float
    peak_ratio: float
    confident: bool
    reason: str | None = None
    # True when a strong match exists but other offsets fit almost as well (needs confirmation).
    ambiguous: bool = False
    # Diagnostics: strongest distinct candidates (best first), distance between the best two, and
    # the audio duration the best match overlaps.
    candidates: list[AudioCandidate] = field(default_factory=list)
    separation_s: float | None = None
    overlap_s: float | None = None


def load_audio(path: Path, start_s: float, end_s: float, sr: int = SR) -> np.ndarray | None:
    dur = max(0.0, end_s - start_s)
    if dur <= 0:
        return None
    cmd = [
        get_settings().ffmpeg_binary, "-nostdin", "-hide_banner", "-loglevel", "error",
        "-ss", f"{max(0.0, start_s):.4f}", "-t", f"{dur:.4f}", "-i", str(path),
        "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "pipe:1",
    ]  # fmt: skip
    try:
        res = subprocess.run(cmd, capture_output=True, timeout=120, check=False, start_new_session=True)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if res.returncode != 0 or not res.stdout:
        return None
    return np.frombuffer(res.stdout, dtype=np.float32).astype(np.float64)


def audio_preview_peaks(path: Path, start_s: float, end_s: float) -> list[float]:
    """Bounded waveform preview for sync audition, in linear full-scale amplitude."""
    y = load_audio(path, start_s, min(end_s, start_s + 6.0), sr=4000)
    return waveform_peaks(y, bins=72) if y is not None else []


def waveform_peaks(y: np.ndarray, bins: int) -> list[float]:
    """Peak amplitude in equally spaced bins across decoded audio."""
    if not len(y):
        return []
    finite = np.where(np.isfinite(y), np.abs(y), 0.0)
    return [round(float(np.clip(np.max(bin_), 0, 1)), 4) for bin_ in np.array_split(finite, min(bins, len(y)))]


def onset_envelope(y: np.ndarray) -> np.ndarray:
    if len(y) < N_FFT:
        return np.zeros(0)
    n_frames = 1 + (len(y) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n_frames)[:, None]
    frames = y[idx] * np.hanning(N_FFT)[None, :]
    mag = np.abs(np.fft.rfft(frames, axis=1))
    logmag = np.log1p(100.0 * mag)
    flux = np.maximum(np.diff(logmag, axis=0), 0.0).sum(axis=1)
    flux = np.concatenate([[0.0], flux])
    # Remove slow trends (local mean over ~1 s) so only onsets remain.
    k = int(ENV_RATE)
    if len(flux) > k:
        trend = np.convolve(flux, np.ones(k) / k, mode="same")
        flux = np.maximum(flux - trend, 0.0)
    return flux


def overlap_correlation(a: np.ndarray, b: np.ndarray, min_overlap: int) -> tuple[np.ndarray, np.ndarray]:
    """Pearson correlation of ``a`` against ``b`` for every lag L (a[i] <-> b[i + L]) whose overlap
    is at least ``min_overlap`` samples — partial overlaps at either end are allowed, so the
    reference may start before or end after the performance recording."""
    na, nb = len(a), len(b)
    nfft = 1 << (na + nb - 1).bit_length()
    raw = np.fft.irfft(np.fft.rfft(b, nfft) * np.conj(np.fft.rfft(a, nfft)), nfft)
    lags = np.arange(-(na - 1), nb)
    sums = np.concatenate([raw[nfft - (na - 1) :], raw[:nb]]) if na > 1 else raw[:nb]
    ca, ca2 = np.concatenate([[0.0], np.cumsum(a)]), np.concatenate([[0.0], np.cumsum(a * a)])
    cb, cb2 = np.concatenate([[0.0], np.cumsum(b)]), np.concatenate([[0.0], np.cumsum(b * b)])
    a0 = np.maximum(0, -lags)
    a1 = np.minimum(na, nb - lags)
    n = a1 - a0
    keep = n >= min_overlap
    lags, sums, a0, a1, n = lags[keep], sums[keep], a0[keep], a1[keep], n[keep]
    if len(lags) == 0:
        return lags, np.zeros(0)
    b0, b1 = a0 + lags, a1 + lags
    sa, sa2 = ca[a1] - ca[a0], ca2[a1] - ca2[a0]
    sb, sb2 = cb[b1] - cb[b0], cb2[b1] - cb2[b0]
    cov = sums - sa * sb / n
    va = np.maximum(sa2 - sa * sa / n, 1e-12)
    vb = np.maximum(sb2 - sb * sb / n, 1e-12)
    return lags, cov / np.sqrt(va * vb)


def estimate_offset(
    ref_path: Path,
    ref_start: float,
    ref_end: float,
    perf_path: Path,
    perf_start: float,
    perf_end: float,
    perf_duration: float,
    search_s: float = 10.0,
) -> AudioOffset | None:
    """Locate the reference segment's audio inside the performance audio (± search_s around the
    performance segment). Returns None when either file has no decodable audio."""
    y_ref = load_audio(ref_path, ref_start, ref_end)
    p0 = max(0.0, perf_start - search_s)
    p1 = min(perf_duration, perf_end + search_s)
    y_perf = load_audio(perf_path, p0, p1)
    if y_ref is None or y_perf is None:
        return None
    e_ref, e_perf = onset_envelope(y_ref), onset_envelope(y_perf)
    # A performance shorter than the reference is located inside it (partial overlap): only clips
    # with less than 1.5 s of audio are too short.
    if len(e_ref) < ENV_RATE * 1.5 or len(e_perf) < ENV_RATE * 1.5:
        return AudioOffset(0.0, 0.0, 0.0, False, "The audio is too short to synchronize (less than 1.5 s).")
    if e_ref.std() < 1e-9 or e_perf.std() < 1e-9:
        return AudioOffset(0.0, 0.0, 0.0, False, "One of the recordings has no audible rhythm.")
    lags, corr = overlap_correlation(e_ref, e_perf, min_overlap=max(int(1.5 * ENV_RATE), min(len(e_ref), len(e_perf)) // 2))
    if len(corr) == 0:
        return AudioOffset(0.0, 0.0, 0.0, False, "The two recordings overlap too little to synchronize.")
    k = int(np.argmax(corr))
    peak = float(corr[k])
    excl = int(0.25 * ENV_RATE)
    mask = np.abs(lags - lags[k]) > excl
    second = float(corr[mask].max()) if mask.any() else 0.0
    ratio = peak / second if second > 1e-9 else float("inf")
    perf_time_of_ref_start = p0 + lags[k] / ENV_RATE
    offset = perf_time_of_ref_start - ref_start
    na, nb = len(e_ref), len(e_perf)

    def cand(i: int) -> AudioCandidate:
        lag = int(lags[i])
        n = min(na, nb - lag) - max(0, -lag)
        return AudioCandidate(round(float(p0 + lag / ENV_RATE - ref_start), 4), round(float(corr[i]), 3), round(n / ENV_RATE, 2))

    # Distinct local maxima (>= 0.25 s apart), strongest first.
    peaks = [i for i in range(1, len(corr) - 1) if corr[i] >= corr[i - 1] and corr[i] >= corr[i + 1]]
    peaks.sort(key=lambda i: corr[i], reverse=True)
    chosen: list[int] = []
    for i in [k, *peaks]:
        if all(abs(int(lags[i]) - int(lags[j])) > excl for j in chosen):
            chosen.append(i)
        if len(chosen) == 4:
            break
    candidates = [cand(i) for i in chosen]
    separation = abs(candidates[1].offset_s - candidates[0].offset_s) if len(candidates) > 1 else None
    confident = peak >= MIN_PEAK_CORR and ratio >= MIN_PEAK_RATIO
    reason = None
    if not confident:
        if peak < MIN_PEAK_CORR:
            reason = (
                f"The music could not be matched reliably (correlation {peak:.2f}, peak ratio {ratio:.2f}): even the best "
                f"offset correlates weakly (needs {MIN_PEAK_CORR:.2f}) — the recordings may not share the same music."
            )
        else:
            other = candidates[1] if len(candidates) > 1 else None
            alt = f" and {other.offset_s:+.2f} s (correlation {other.correlation:.2f})" if other else ""
            reason = (
                f"The music match is ambiguous (correlation {peak:.2f}, peak ratio {ratio:.2f}; a confident match needs "
                f"{MIN_PEAK_RATIO:.2f}): offsets {candidates[0].offset_s:+.2f} s (correlation {peak:.2f}){alt} fit almost "
                "equally. Confirm the music sync — listen to the candidates or mark the same beat in both videos."
            )
    return AudioOffset(
        round(float(offset), 4), round(peak, 3), round(float(min(ratio, 99.0)), 2), confident, reason,
        ambiguous=not confident and peak >= MIN_PEAK_CORR and len(candidates) > 1,
        candidates=candidates,
        separation_s=round(separation, 3) if separation is not None else None,
        overlap_s=candidates[0].overlap_s if candidates else None,
    )  # fmt: skip
