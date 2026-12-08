"""Beat positions of the reference music, for 8-count sections.

Onset envelope (audio.onset_envelope) -> tempo from its autocorrelation (60-180 BPM, weighted toward
~110 BPM) -> beat times by dynamic programming (Ellis 2007): each beat is placed on a strong onset
about one beat period after the previous one, so the beats follow gradual tempo changes instead of a
rigid grid. The result is offered as a suggestion only when it is clearly rhythmic: a pronounced
tempo peak, beats that land on onsets, and steady spacing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from app.analysis.audio import ENV_RATE, N_FFT, SR, load_audio, onset_envelope, waveform_peaks
from app.core.config import get_settings
from app.schemas.comparison import PracticeData

DEFAULT_BEAT_S = 0.5
MIN_BPM, MAX_BPM, PRIOR_BPM = 60.0, 180.0, 110.0
TIGHTNESS = 100.0  # how strongly beat spacing is held to the tempo period (Ellis 2007)
MIN_TEMPO_PEAK = 0.25  # normalised autocorrelation at the tempo lag
MIN_ONSET_RATIO = 1.3  # mean onset strength on beats / overall mean
MAX_INTERVAL_CV = 0.2


@dataclass
class BeatTrack:
    available: bool
    reliable: bool
    tempo_bpm: float | None = None
    beats_s: list[float] = field(default_factory=list)
    confidence: float | None = None
    reason: str | None = None
    waveform: list[float] = field(default_factory=list)
    waveform_end_s: float | None = None


def _tempo_period(env: np.ndarray) -> tuple[float, float]:
    """(period in envelope frames, normalised autocorrelation peak)."""
    e = env - env.mean()
    n = len(e)
    ac = np.correlate(e, e, mode="full")[n - 1 :]
    if ac[0] <= 1e-12:
        return 0.0, 0.0
    ac = ac / ac[0]
    lo = int(np.floor(ENV_RATE * 60.0 / MAX_BPM))
    hi = min(n - 1, int(np.ceil(ENV_RATE * 60.0 / MIN_BPM)))
    if hi <= lo + 2:
        return 0.0, 0.0
    lags = np.arange(lo, hi + 1)
    bpm = 60.0 * ENV_RATE / lags
    prior = np.exp(-0.5 * (np.log2(bpm / PRIOR_BPM) / 0.9) ** 2)
    k = int(np.argmax(ac[lags] * prior))
    # Parabolic refinement of the peak lag.
    i = lags[k]
    if 0 < k < len(lags) - 1:
        y0, y1, y2 = ac[i - 1], ac[i], ac[i + 1]
        d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) if abs(y0 - 2 * y1 + y2) > 1e-12 else 0.0
        return float(i + np.clip(d, -0.5, 0.5)), float(ac[i])
    return float(i), float(ac[i])


def _dp_beats(env: np.ndarray, period: float) -> list[int]:
    n = len(env)
    norm = env / (env.std() + 1e-12)
    score = norm.copy()
    back = np.full(n, -1, int)
    p = period
    for t in range(n):
        lo, hi = int(t - 2 * p), int(t - p / 2)
        if hi < 0:
            continue
        lo = max(0, lo)
        taus = np.arange(lo, hi + 1)
        if not len(taus):
            continue
        cand = score[taus] - TIGHTNESS * np.log((t - taus) / p) ** 2
        j = int(np.argmax(cand))
        score[t] = norm[t] + cand[j]
        back[t] = taus[j]
    # Start the backtrace at the best-scoring frame within the last period.
    tail = np.arange(max(0, n - int(np.ceil(p))), n)
    t = int(tail[np.argmax(score[tail])]) if len(tail) else n - 1
    beats = []
    while t >= 0:
        beats.append(t)
        t = back[t]
    return beats[::-1]


def track_beats(path: Path, start_s: float, end_s: float, *, include_waveform: bool = False) -> BeatTrack:
    y = load_audio(path, start_s, end_s)
    if y is None:
        return BeatTrack(False, False, reason="The reference video has no decodable audio.")
    track = _find_beats(onset_envelope(y), start_s)
    if include_waveform:
        track.waveform = waveform_peaks(y, bins=480)
        track.waveform_end_s = min(end_s, start_s + len(y) / SR)
    return track


def _find_beats(env: np.ndarray, start_s: float) -> BeatTrack:
    if len(env) < ENV_RATE * 4:
        return BeatTrack(False, False, reason="Less than 4 s of reference audio — mark Count 1 and a second beat yourself.")
    period, peak = _tempo_period(env)
    if period <= 0:
        return BeatTrack(False, False, reason="No rhythm was found in the reference audio — mark the beats yourself.")
    frames = _dp_beats(env, period)
    # Envelope frame k describes the analysis window centred N_FFT/2 samples after k * HOP.
    centre = N_FFT / (2.0 * SR)
    beats = [round(start_s + f / ENV_RATE + centre, 3) for f in frames]
    if len(beats) < 4:
        return BeatTrack(True, False, reason="Too few beats were found — mark the beats yourself.")
    ibi = np.diff(beats)
    cv = float(ibi.std() / ibi.mean()) if ibi.mean() > 0 else 1.0
    on = float(np.mean(env[frames]) / (env.mean() + 1e-12))
    tempo = 60.0 / float(np.median(ibi))
    reliable = peak >= MIN_TEMPO_PEAK and on >= MIN_ONSET_RATIO and cv <= MAX_INTERVAL_CV
    confidence = round(float(min(1.0, peak / 0.5) * min(1.0, on / 2.0) * max(0.0, 1 - cv / 0.4)), 2)
    reason = None
    if not reliable:
        why = []
        if peak < MIN_TEMPO_PEAK:
            why.append(f"no clear tempo (peak {peak:.2f})")
        if on < MIN_ONSET_RATIO:
            why.append("beats do not land on clear onsets")
        if cv > MAX_INTERVAL_CV:
            why.append(f"uneven spacing (variation {cv:.0%})")
        reason = "The suggested beats are not reliable (" + ", ".join(why) + ") — mark Count 1 and a second beat yourself."
    return BeatTrack(True, reliable, round(tempo, 1), beats, confidence, reason)


# ------------------------------------------------------------------------------ 8-counts (port of frontend/src/lib/counts.ts)
def _median_interval(beats: list[float] | None) -> float | None:
    if not beats or len(beats) < 3:
        return None
    d = sorted(b - a for a, b in zip(beats[:-1], beats[1:], strict=True))
    return d[len(d) // 2]


def _nearest_index(beats: list[float], t: float) -> int:
    best = 0
    for i in range(1, len(beats)):
        if abs(beats[i] - t) < abs(beats[best] - t):
            best = i
    return best


def beat_grid(p: PracticeData, audio: list[float] | None, frm: float, to: float) -> dict[str, Any]:
    """The same beats the Studio's 8-count lane shows (``beatGrid`` in counts.ts)."""
    approx = _median_interval(audio) or DEFAULT_BEAT_S
    use_audio = p.beat_source == "audio" and audio is not None and len(audio) >= 4
    count1 = p.count1_s
    if count1 is None:
        count1 = next((b for b in audio if b >= frm - 1e-6), None) if use_audio and audio else None
    if count1 is None:
        return {"count1": None, "beats": [], "period": approx, "source": "audio" if use_audio else "default"}
    if use_audio and audio:
        i = _nearest_index(audio, count1)
        beats = [b for b in audio[i:] if b <= to + 1e-6]
        last = beats[-1] if beats else audio[i]
        while last + approx <= to + 1e-6:
            last += approx
            beats.append(last)
        return {"count1": audio[i], "beats": beats, "period": approx, "source": "audio"}
    mk = p.spacing_marker_s
    if mk is not None and mk > count1:
        n = p.spacing_beats or max(1, round((mk - count1) / max(0.05, approx)))
        period = (mk - count1) / n
    else:
        period = approx
    beats, k = [], 0
    while count1 + k * period <= to + 1e-6:
        beats.append(count1 + k * period)
        k += 1
    return {"count1": count1, "beats": beats, "period": period, "source": "manual" if mk is not None else "default"}


def load_practice(project_id: str, comparison_id: str) -> PracticeData:
    path = get_settings().comparison_dir(project_id, comparison_id) / "practice.json"
    return PracticeData.model_validate_json(path.read_text()) if path.is_file() else PracticeData()
