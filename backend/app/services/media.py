"""FFmpeg/ffprobe helpers: probing, working-video transcoding, verification, thumbnails, frames.

The working video contract (docs/DATA_FORMATS.md): H.264 yuv420p, constant frame rate, first
video frame presented at t = 0, upright (rotation applied to pixels), even dimensions, longest
side <= 1920, keyframe at least every second, AAC audio when present, faststart.
"""

from __future__ import annotations

import json
import logging
import math
import subprocess
import threading
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.core.config import get_settings
from app.core.errors import JobCancelledError, MediaError
from app.services.frames import FrameReader

log = logging.getLogger("dancevision.media")

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"}
STANDARD_RATES = (
    Fraction(24000, 1001),
    Fraction(24),
    Fraction(25),
    Fraction(30000, 1001),
    Fraction(30),
    Fraction(48),
    Fraction(50),
    Fraction(60000, 1001),
    Fraction(60),
)
MAX_WORKING_FPS = Fraction(60)
MAX_WORKING_SIDE = 1920

UNREADABLE_HINT = (
    "The file may be damaged or use an unsupported codec. Re-export it as MP4 (H.264) and upload "
    "it again."
)


@dataclass
class ProbeResult:
    format_name: str
    duration_s: float
    size_bytes: int
    start_time_s: float
    video_codec: str
    pix_fmt: str | None
    coded_width: int
    coded_height: int
    width: int  # display width (after rotation)
    height: int  # display height (after rotation)
    rotation: int  # degrees, as reported by the display matrix / rotate tag
    avg_frame_rate: str | None
    r_frame_rate: str | None
    nb_frames: int | None
    video_start_s: float
    has_audio: bool
    audio_codec: str | None = None
    audio_start_s: float | None = None
    audio_sample_rate: int | None = None
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    def summary(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("raw", None)
        return d


# ============================================================================== process utils
def _bin(name: str) -> str:
    s = get_settings()
    return s.ffmpeg_binary if name == "ffmpeg" else s.ffprobe_binary


def _run(cmd: list[str], timeout: float = 120.0) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False, start_new_session=True)
    except FileNotFoundError as e:
        raise MediaError(
            f"{cmd[0]} was not found.", hint="Install FFmpeg (macOS: brew install ffmpeg)."
        ) from e
    except subprocess.TimeoutExpired as e:
        raise MediaError(f"{Path(cmd[0]).name} timed out.", hint="The file may be damaged.") from e


def _parse_rate(rate: str | None) -> Fraction | None:
    if not rate or rate in ("0/0", "0"):
        return None
    try:
        f = Fraction(rate)
    except (ValueError, ZeroDivisionError):
        return None
    return f if f > 0 else None


def _float(v: Any, default: float = 0.0) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


# ============================================================================== probe
def probe(path: Path) -> ProbeResult:
    """Inspect a media file. Raises MediaError (with a hint) for unreadable / video-less files."""
    path = Path(path)
    if not path.is_file():
        raise MediaError(f"File not found: {path.name}", hint="Upload the video again.")
    res = _run(
        [_bin("ffprobe"), "-v", "error", "-print_format", "json", "-show_format", "-show_streams",
         str(path)]  # fmt: skip
    )
    if res.returncode != 0:
        raise MediaError(
            "This file could not be read as a video.",
            hint=UNREADABLE_HINT,
            details={"ffprobe": res.stderr.strip()[-500:]},
        )
    data = json.loads(res.stdout or "{}")
    streams = data.get("streams", [])
    fmt = data.get("format", {})
    video = next(
        (
            s
            for s in streams
            if s.get("codec_type") == "video"
            and not (s.get("disposition") or {}).get("attached_pic")
        ),
        None,
    )
    if video is None:
        raise MediaError(
            "This file contains no video stream.",
            hint="Upload a video file (MP4, MOV, WEBM, MKV or AVI), not an audio file or image.",
        )
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)

    rotation = 0
    for sd in video.get("side_data_list", []) or []:
        if "rotation" in sd:
            rotation = int(round(_float(sd.get("rotation"))))
    if rotation == 0 and "rotate" in (video.get("tags") or {}):
        rotation = int(round(_float(video["tags"]["rotate"])))
    cw, ch = int(video.get("width") or 0), int(video.get("height") or 0)
    if cw <= 0 or ch <= 0:
        raise MediaError("The video has no readable frame size.", hint=UNREADABLE_HINT)
    # Non-square pixels (anamorphic SD/DV, some camcorders): the picture is shown wider or narrower
    # than its coded size. The working copy uses square pixels at the display shape.
    sar = _parse_rate(str(video.get("sample_aspect_ratio") or "").replace(":", "/"))
    dw = int(round(cw * sar)) if sar is not None and sar != 1 and Fraction(1, 4) <= sar <= Fraction(4) else cw
    w, h = (ch, dw) if abs(rotation) % 180 == 90 else (dw, ch)
    nb = video.get("nb_frames")
    nb_frames = int(nb) if nb not in (None, "N/A") and str(nb).isdigit() else None
    duration = _float(fmt.get("duration")) or _float(video.get("duration"))
    if duration <= 0:
        # Streamed / live-recorded WebM and MKV (e.g. MediaRecorder output) carry no duration in the
        # container: measure it from the video packets (demux only, no decoding).
        scan = _scan_video_packets(path)
        if scan is not None:
            n_packets, first_pts, end_pts = scan
            duration = max(0.0, end_pts - first_pts)
            nb_frames = nb_frames or n_packets
    return ProbeResult(
        format_name=str(fmt.get("format_name", "")),
        duration_s=duration,
        size_bytes=int(_float(fmt.get("size"))),
        start_time_s=_float(fmt.get("start_time")),
        video_codec=str(video.get("codec_name", "")),
        pix_fmt=video.get("pix_fmt"),
        coded_width=cw,
        coded_height=ch,
        width=w,
        height=h,
        rotation=rotation,
        avg_frame_rate=video.get("avg_frame_rate"),
        r_frame_rate=video.get("r_frame_rate"),
        nb_frames=nb_frames,
        video_start_s=_float(video.get("start_time")),
        has_audio=audio is not None,
        audio_codec=audio.get("codec_name") if audio else None,
        audio_start_s=_float(audio.get("start_time")) if audio else None,
        audio_sample_rate=int(_float(audio.get("sample_rate"))) if audio else None,
        raw=data,
    )


def _scan_video_packets(path: Path) -> tuple[int, float, float] | None:
    """(packet count, first pts, end of last packet) of the first video stream, or None."""
    res = _run(
        [_bin("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_entries",
         "packet=pts_time,duration_time", "-of", "csv=p=0", str(path)],
        timeout=300,
    )  # fmt: skip
    if res.returncode != 0:
        return None
    n, first, end = 0, math.inf, -math.inf
    for line in res.stdout.splitlines():
        parts = line.strip().split(",")
        pts = _float(parts[0], default=math.nan) if parts and parts[0] else math.nan
        if not math.isfinite(pts):
            continue
        dur = _float(parts[1], default=0.0) if len(parts) > 1 else 0.0
        n += 1
        first, end = min(first, pts), max(end, pts + dur)
    return (n, first, end) if n and math.isfinite(first) and end > first else None


def count_video_frames(path: Path) -> int | None:
    """Exact number of video packets (= frames for our working files)."""
    res = _run(
        [_bin("ffprobe"), "-v", "error", "-select_streams", "v:0", "-count_packets",
         "-show_entries", "stream=nb_read_packets", "-of", "json", str(path)],
        timeout=300,
    )  # fmt: skip
    if res.returncode != 0:
        return None
    try:
        return int(json.loads(res.stdout)["streams"][0]["nb_read_packets"])
    except (KeyError, IndexError, ValueError, TypeError):
        return None


def first_frame_pts(path: Path) -> float | None:
    res = _run(
        [_bin("ffprobe"), "-v", "error", "-select_streams", "v:0", "-read_intervals", "%+#1",
         "-show_entries", "frame=pts_time,best_effort_timestamp_time", "-of", "json", str(path)]
    )  # fmt: skip
    if res.returncode != 0:
        return None
    try:
        fr = json.loads(res.stdout)["frames"][0]
        return _float(fr.get("pts_time", fr.get("best_effort_timestamp_time")), default=float("nan"))
    except (KeyError, IndexError, ValueError):
        return None


# ============================================================================== fps
def choose_working_fps(p: ProbeResult) -> Fraction:
    """Constant frame rate for the working copy.

    Prefers the average frame rate (true rate of VFR phone/browser recordings), falls back to
    frame count / duration, then r_frame_rate. Snaps to the nearest standard rate within 2.5 %, caps at 60."""
    candidates: list[Fraction] = []
    avg = _parse_rate(p.avg_frame_rate)
    if avg is not None and Fraction(1) <= avg <= Fraction(240):
        candidates.append(avg)
    if p.nb_frames and p.duration_s > 0:
        candidates.append(Fraction(p.nb_frames) / Fraction(p.duration_s).limit_denominator(100000))
    r = _parse_rate(p.r_frame_rate)
    if r is not None and Fraction(1) <= r <= Fraction(240):
        candidates.append(r)
    fps = candidates[0] if candidates else Fraction(30)
    # Snap to the NEAREST standard rate within 2.5 % (standard rates are >= 4 % apart, so this is
    # unambiguous; VFR phone/browser recordings average e.g. 30.3 fps).
    nearest = min(STANDARD_RATES, key=lambda std: abs(float(fps) - float(std)) / float(std))
    if abs(float(fps) - float(nearest)) / float(nearest) <= 0.025:
        fps = nearest
    else:
        fps = Fraction(round(float(fps) * 1000), 1000)
    if fps > MAX_WORKING_FPS:
        fps = MAX_WORKING_FPS
    return max(fps, Fraction(1))


def working_size(p: ProbeResult, max_side: int = MAX_WORKING_SIDE) -> tuple[int, int]:
    w, h = p.width, p.height
    if max(w, h) > max_side:
        s = max_side / max(w, h)
        w, h = int(round(w * s)), int(round(h * s))
    return w - w % 2, h - h % 2


# ============================================================================== transcode
ProgressCb = Callable[[float, str], None]


def build_transcode_command(
    src: Path, dst: Path, p: ProbeResult, fps: Fraction, max_side: int = MAX_WORKING_SIDE
) -> list[str]:
    w, h = working_size(p, max_side)
    gop = max(1, int(round(float(fps))))
    vf = f"setpts=PTS-STARTPTS,scale={w}:{h}:flags=bicubic,setsar=1"
    cmd = [
        _bin("ffmpeg"), "-hide_banner", "-nostdin", "-y", "-loglevel", "error",
        "-i", str(src),
        "-map", "0:v:0",
        "-vf", vf,
        "-fps_mode", "cfr", "-r", f"{fps.numerator}/{fps.denominator}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
        "-g", str(gop), "-keyint_min", str(gop), "-sc_threshold", "0",
    ]  # fmt: skip
    if p.has_audio:
        # Keep A/V sync while making the first *video* frame t = 0: ffmpeg shifts both streams by
        # the file start time, so compensate the audio for the video's own offset.
        v0 = p.video_start_s
        a0 = p.audio_start_s if p.audio_start_s is not None else v0
        delta = a0 - v0
        if delta > 0.001:  # audio starts after the first frame -> prepend silence
            af = f"asetpts=PTS-STARTPTS,adelay=delays={int(round(delta * 1000))}:all=1"
        elif delta < -0.001:  # audio starts earlier -> drop audio before the first frame
            v_rel = v0 - min(v0, a0)
            af = f"atrim=start={v_rel:.6f},asetpts=PTS-STARTPTS"
        else:
            af = "asetpts=PTS-STARTPTS"
        cmd += ["-map", "0:a:0", "-af", af, "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-ac", "2"]
    else:
        cmd += ["-an"]
    cmd += [
        "-map_metadata", "-1", "-movflags", "+faststart",
        "-progress", "pipe:1", "-nostats",
        str(dst),
    ]  # fmt: skip
    return cmd


def transcode_to_working(
    src: Path,
    dst: Path,
    p: ProbeResult,
    fps: Fraction,
    progress: ProgressCb | None = None,
    check_cancelled: Callable[[], None] | None = None,
    max_side: int = MAX_WORKING_SIDE,
) -> None:
    """Transcode ``src`` to the working format at ``dst`` (atomically: writes ``dst.part.mp4``
    first). Raises MediaError on failure and JobCancelledError on cancellation; in both cases the
    partial output is removed."""
    dst = Path(dst)
    tmp = dst.with_name(dst.stem + ".part.mp4")
    tmp.unlink(missing_ok=True)
    cmd = build_transcode_command(src, tmp, p, fps, max_side)
    log.info("transcoding %s -> %s at %s fps", src.name, dst.name, fps)
    try:
        # Own session (see FrameReader._ffmpeg): shutdown cancels the job, which kills ffmpeg itself.
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    except FileNotFoundError as e:
        raise MediaError("FFmpeg was not found.", hint="Install FFmpeg (brew install ffmpeg).") from e

    stderr_tail: list[str] = []

    def _drain() -> None:
        assert proc.stderr is not None
        for line in proc.stderr:
            stderr_tail.append(line)
            del stderr_tail[:-40]

    t = threading.Thread(target=_drain, daemon=True)
    t.start()
    total = max(p.duration_s, 1e-3)
    cancelled = False
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            if check_cancelled is not None:
                try:
                    check_cancelled()
                except JobCancelledError:
                    cancelled = True
                    proc.kill()
                    break
            key, _, val = line.strip().partition("=")
            if key in ("out_time_us", "out_time_ms") and val.isdigit() and progress:
                progress(min(int(val) / 1e6 / total, 1.0), "Converting video")
        proc.wait()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        t.join(timeout=2)
    if cancelled:
        tmp.unlink(missing_ok=True)
        raise JobCancelledError()
    if proc.returncode != 0 or not tmp.is_file() or tmp.stat().st_size == 0:
        tmp.unlink(missing_ok=True)
        tail = "".join(stderr_tail).strip()[-800:]
        log.error("ffmpeg failed (%s): %s", proc.returncode, tail)
        raise MediaError(
            "Converting the video failed.",
            hint=UNREADABLE_HINT,
            details={"ffmpeg": tail},
        )
    tmp.replace(dst)


def verify_working(path: Path, expected_fps: Fraction) -> dict[str, Any]:
    """Check the working-file guarantees; returns its metadata. Raises MediaError on violation."""
    p = probe(path)
    rate = _parse_rate(p.avg_frame_rate) or _parse_rate(p.r_frame_rate)
    frames = count_video_frames(path)
    pts0 = first_frame_pts(path)
    problems = []
    if p.video_codec != "h264":
        problems.append(f"codec {p.video_codec}")
    if rate is None or abs(float(rate) - float(expected_fps)) > 0.01:
        problems.append(f"frame rate {p.avg_frame_rate} (expected {expected_fps})")
    if pts0 is None or not math.isfinite(pts0) or abs(pts0) > 0.5 / float(expected_fps):
        problems.append(f"first frame at {pts0}s")
    if p.rotation:
        problems.append(f"rotation tag {p.rotation}")
    if p.width % 2 or p.height % 2:
        problems.append("odd dimensions")
    if not frames:
        problems.append("no frames")
    if problems:
        raise MediaError(
            "The converted video failed verification: " + ", ".join(problems) + ".",
            hint="Retry processing. If it keeps failing, re-export the video as MP4 (H.264).",
        )
    fps = float(expected_fps)
    return {
        "fps": fps,
        "fps_rational": f"{expected_fps.numerator}/{expected_fps.denominator}",
        "frame_count": frames,
        "duration_s": round(frames / fps, 6),
        "container_duration_s": p.duration_s,
        "width": p.width,
        "height": p.height,
        "has_audio": p.has_audio,
        "codec": p.video_codec,
        "first_frame_pts": pts0,
        "size_bytes": path.stat().st_size,
    }


# ============================================================================== stills
def make_thumbnail(working: Path, dst: Path, time_s: float, width: int = 480) -> None:
    res = _run(
        [_bin("ffmpeg"), "-hide_banner", "-nostdin", "-y", "-loglevel", "error",
         "-ss", f"{max(0.0, time_s):.3f}", "-i", str(working), "-frames:v", "1",
         "-vf", f"scale={width}:-2", "-q:v", "4", str(dst)]
    )  # fmt: skip
    if res.returncode != 0 or not dst.is_file():
        raise MediaError("Could not create a thumbnail.", hint="Retry processing the video.")


def frame_jpeg(
    working: Path, width: int, height: int, fps: float, time_s: float, max_side: int = 1280
) -> bytes:
    """JPEG of the frame displayed at ``time_s`` (frame-accurate, same indexing as analysis)."""
    reader = FrameReader(working, width, height, fps, max_side=max_side)
    rgb = reader.read_frame(time_s)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise MediaError("Could not encode the frame as JPEG.")
    return np.asarray(buf).tobytes()
