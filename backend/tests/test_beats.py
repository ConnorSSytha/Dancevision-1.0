"""Beat suggestions for 8-count sections."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from app.analysis.beats import track_beats

SR = 11025


def _write(path: Path, y: np.ndarray) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((y / max(1e-9, np.abs(y).max()) * 30000).astype("<i2").tobytes())


def test_clear_beat_is_suggested_on_the_hits(tmp_path) -> None:
    t = np.arange(int(12 * SR)) / SR
    y = np.zeros_like(t)
    burst = np.random.default_rng(1).normal(size=int(0.02 * SR)) * np.hanning(int(0.02 * SR))
    hits = np.arange(0.25, 11.9, 0.5)  # 120 BPM, accent every 4th beat
    for k, b in enumerate(hits):
        i = int(b * SR)
        y[i : i + len(burst)] += (1.0 if k % 4 == 0 else 0.6) * burst
    _write(tmp_path / "click.wav", y)
    r = track_beats(tmp_path / "click.wav", 0.0, 12.0)
    assert r.available and r.reliable and abs(r.tempo_bpm - 120) / 120 < 0.03
    errs = [min(abs(b - h) for h in hits) for b in r.beats_s]
    assert len(r.beats_s) >= 20 and float(np.median(errs)) < 0.04


def test_noise_is_not_offered_as_beats(tmp_path) -> None:
    _write(tmp_path / "noise.wav", np.random.default_rng(2).normal(size=int(10 * SR)))
    r = track_beats(tmp_path / "noise.wav", 0.0, 10.0)
    assert not r.reliable and r.reason
