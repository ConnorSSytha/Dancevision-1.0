"""Frame planning and FFmpeg-based frame decoding of *working* videos.

Working videos are constant-frame-rate with the first frame at t = 0 (guaranteed by ingest; see
docs/DATA_FORMATS.md), so frame ``i`` is presented at ``i / fps``. All timestamps produced here
are on that timeline.
"""

from __future__ import annotations

import math
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.core.config import get_settings
from app.core.errors import MediaError


@dataclass(frozen=True)
class FrameSpec:
    index: int
    time_s: float


def plan_frames(
    fps: float,
    frame_count: int,
    start_s: float = 0.0,
    end_s: float | None = None,
    sample_fps: float | None = None,
) -> list[FrameSpec]:
    """Frames to analyze within [start_s, end_s] (inclusive), optionally sub-sampled.

    With ``sample_fps`` < fps, picks the frame nearest to each ideal sample time
    ``start_s + k / sample_fps`` (no duplicates)."""
    if fps <= 0 or frame_count <= 0:
        return []
    last = frame_count - 1
    end_s = last / fps if end_s is None else end_s
    i0 = max(0, math.ceil(start_s * fps - 1e-6))
    i1 = min(last, math.floor(end_s * fps + 1e-6))
    if i1 < i0:
        return []
    if not sample_fps or sample_fps >= fps:
        idx = list(range(i0, i1 + 1))
    else:
        n = int(math.floor((i1 - i0) / fps * sample_fps)) + 1
        idx = sorted({min(i1, i0 + round(k * fps / sample_fps)) for k in range(n)})
    return [FrameSpec(i, i / fps) for i in idx]


def frame_index_at(time_s: float, fps: float) -> int:
    """Index of the frame displayed at ``time_s`` on a CFR timeline starting at 0."""
    return max(0, int(math.floor(time_s * fps + 1e-6)))


def scaled_size(width: int, height: int, max_side: int | None) -> tuple[int, int, float]:
    """Even-dimension size with max(w, h) <= max_side. Returns (w, h, scale)."""
    if not max_side or max(width, height) <= max_side:
        w, h = width, height
    else:
        s = max_side / max(width, height)
        w, h = int(round(width * s)), int(round(height * s))
    w -= w % 2
    h -= h % 2
    return w, h, w / width


class FrameReader:
    """Decode selected frames of a working video as RGB uint8 arrays via an ffmpeg pipe."""

    def __init__(
        self, video_path: Path, width: int, height: int, fps: float, max_side: int | None = None
    ) -> None:
        self.path = Path(video_path)
        if not self.path.is_file():
            raise MediaError(f"Video file not found: {self.path}")
        self.width, self.height, self.fps = width, height, fps
        self.out_w, self.out_h, self.scale = scaled_size(width, height, max_side)
        self.short_read: tuple[int, int, str] | None = None

    def _ffmpeg(self, start_s: float, n_frames: int) -> subprocess.Popen[bytes]:
        settings = get_settings()
        # Seek half a frame early: accurate seeking then lands exactly on the wanted frame.
        seek = max(0.0, start_s - 0.5 / self.fps)
        cmd = [
            settings.ffmpeg_binary,
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{seek:.6f}",
            "-i",
            str(self.path),
            "-map",
            "0:v:0",
            "-frames:v",
            str(n_frames),
            "-vf",
            f"scale={self.out_w}:{self.out_h}:flags=area",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]
        try:
            # Own session: a Ctrl-C aimed at the app must not kill the decoder mid-analysis; jobs stop
            # it through cancellation (and it exits on a broken pipe if the app dies).
            return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
        except FileNotFoundError as e:
            raise MediaError(
                "FFmpeg was not found.", hint="Install FFmpeg (e.g. `brew install ffmpeg`)."
            ) from e

    def iter_frames(self, frames: list[FrameSpec]) -> Iterator[tuple[FrameSpec, np.ndarray]]:
        """Yield (spec, rgb) for each requested frame, in order. Decodes the contiguous span
        between the first and last requested frame once and skips unrequested frames.

        Keypoints detected on the yielded (possibly downscaled) image must be divided by
        ``self.scale`` to get working-video pixel coordinates."""
        if not frames:
            return
        first, last = frames[0].index, frames[-1].index
        span = last - first + 1
        wanted = {f.index: f for f in frames}
        frame_bytes = self.out_w * self.out_h * 3
        proc = self._ffmpeg(first / self.fps, span)
        assert proc.stdout is not None
        got = 0
        try:
            for offset in range(span):
                buf = proc.stdout.read(frame_bytes)
                if len(buf) < frame_bytes:
                    break
                got += 1
                spec = wanted.get(first + offset)
                if spec is not None:
                    arr = np.frombuffer(buf, np.uint8).reshape(self.out_h, self.out_w, 3)
                    yield spec, arr
        finally:
            proc.stdout.close()
            proc.kill()
            stderr = proc.stderr.read().decode(errors="replace") if proc.stderr else ""
            proc.wait()
        if got < span:
            # Not raised inside the generator's finally to keep the iteration contract simple:
            # callers compare the number of yielded frames with len(frames) and report it.
            self.short_read = (got, span, stderr.strip()[-500:])
        else:
            self.short_read = None

    def read_frame(self, time_s: float) -> np.ndarray:
        """Decode the single frame displayed at ``time_s`` (frame i is shown on
        [i/fps, (i+1)/fps), matching the browser and ``plan_frames``)."""
        index = frame_index_at(time_s, self.fps)
        out = list(self.iter_frames([FrameSpec(index, index / self.fps)]))
        if not out:
            raise MediaError(f"Could not decode a frame at {time_s:.3f}s from {self.path.name}.")
        return out[0][1].copy()
