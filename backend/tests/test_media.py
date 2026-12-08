"""Media layer: probing, fps choice, working-file guarantees, A/V start offsets, rotation."""

from __future__ import annotations

import subprocess
from fractions import Fraction
from pathlib import Path

import pytest

from app.core.errors import MediaError
from app.services import media


def ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


def _transcode(src: Path, tmp_path: Path) -> tuple[media.ProbeResult, dict]:
    p = media.probe(src)
    fps = media.choose_working_fps(p)
    dst = tmp_path / "working.mp4"
    media.transcode_to_working(src, dst, p, fps)
    return p, media.verify_working(dst, fps)


def test_probe_and_transcode_synthetic(synthetic_video, tmp_path) -> None:
    p, info = _transcode(synthetic_video, tmp_path)
    assert p.width == 320 and p.height == 240 and p.has_audio
    assert info["fps"] == 30.0
    assert info["frame_count"] == 90
    assert abs(info["duration_s"] - 3.0) < 1e-6
    assert info["has_audio"] and info["codec"] == "h264"
    assert abs(info["first_frame_pts"]) < 1e-3
    assert not (tmp_path / "working.part.mp4").exists()


def test_choose_fps_snaps_and_caps() -> None:
    def pr(avg: str, r: str = "0/0", nb: int | None = None, dur: float = 10.0) -> media.ProbeResult:
        return media.ProbeResult(
            format_name="x", duration_s=dur, size_bytes=1, start_time_s=0, video_codec="h264",
            pix_fmt=None, coded_width=2, coded_height=2, width=2, height=2, rotation=0,
            avg_frame_rate=avg, r_frame_rate=r, nb_frames=nb, video_start_s=0, has_audio=False,
        )  # fmt: skip

    assert media.choose_working_fps(pr("30000/1001")) == Fraction(30000, 1001)
    assert media.choose_working_fps(pr("2997/100")) == Fraction(30000, 1001)  # within 1 %
    assert media.choose_working_fps(pr("120/1")) == Fraction(60)  # capped
    # Browser recordings often report a 1 kHz time base as r_frame_rate and no avg rate.
    assert media.choose_working_fps(pr("0/0", "1000/1", nb=300, dur=10.0)) == Fraction(30)


def test_variable_frame_rate_source_becomes_cfr(tmp_path) -> None:
    src = tmp_path / "vfr.mkv"
    # Jittered presentation timestamps (as phones/browsers produce), ~30 fps on average.
    ffmpeg("-f", "lavfi", "-i", "testsrc2=size=320x240:rate=30:duration=4",
           "-vf", "setpts='PTS+0.012*sin(N)/TB'", "-fps_mode", "vfr", "-c:v", "libx264", str(src))  # fmt: skip
    _p, info = _transcode(src, tmp_path)
    assert info["fps"] in (30.0, 30000 / 1001)
    assert abs(info["duration_s"] - 4.0) < 0.15
    assert abs(info["first_frame_pts"]) < 1e-3


def test_rotated_phone_video_is_made_upright(tmp_path) -> None:
    src = tmp_path / "rotated.mp4"
    ffmpeg("-f", "lavfi", "-i", "testsrc2=size=320x240:rate=30:duration=1", "-c:v", "libx264", str(tmp_path / "plain.mp4"))
    # Tag a 90° display rotation without touching pixels (what phones write).
    ffmpeg("-display_rotation", "90", "-i", str(tmp_path / "plain.mp4"), "-c", "copy", str(src))
    p = media.probe(src)
    assert abs(p.rotation) == 90 and (p.width, p.height) == (240, 320)
    _p, info = _transcode(src, tmp_path)
    assert (info["width"], info["height"]) == (240, 320)  # pixels rotated, no tag left


@pytest.mark.parametrize("late", ["video", "audio"])
def test_av_start_offsets_keep_first_frame_at_zero(tmp_path, late: str) -> None:
    """Sources where one stream starts 0.5 s after the other keep A/V sync and start video at 0."""
    v = tmp_path / "v.mp4"
    a = tmp_path / "a.m4a"
    ffmpeg("-f", "lavfi", "-i", "testsrc2=size=320x240:rate=30:duration=3", "-c:v", "libx264", str(v))
    ffmpeg("-f", "lavfi", "-i", "sine=frequency=440:duration=3", "-c:a", "aac", str(a))
    src = tmp_path / f"{late}_late.mp4"
    if late == "video":
        ffmpeg("-itsoffset", "0.5", "-i", str(v), "-i", str(a), "-map", "0:v", "-map", "1:a", "-c", "copy", str(src))
    else:
        ffmpeg("-i", str(v), "-itsoffset", "0.5", "-i", str(a), "-map", "0:v", "-map", "1:a", "-c", "copy", str(src))
    p = media.probe(src)
    assert p.has_audio
    _p, info = _transcode(src, tmp_path)
    assert abs(info["first_frame_pts"]) < 1e-3
    out = media.probe(tmp_path / "working.mp4")
    # The audio keeps its offset relative to the first video frame.
    expected_audio_start = 0.5 if late == "audio" else 0.0
    rel = (out.audio_start_s or 0.0) - out.video_start_s
    audio_lead = _leading_silence(tmp_path / "working.mp4")
    assert abs(max(rel, audio_lead) - expected_audio_start) < 0.06, (rel, audio_lead)


def _leading_silence(path: Path) -> float:
    """Seconds of near-silence at the start of the audio track (adelay pads with silence)."""
    res = subprocess.run(
        ["ffmpeg", "-v", "info", "-i", str(path), "-af", "silencedetect=n=-50dB:d=0.05", "-f", "null", "-"],
        capture_output=True, text=True,
    )  # fmt: skip
    for line in res.stderr.splitlines():
        if "silence_end" in line and "silence_start: 0" in res.stderr:
            return float(line.split("silence_end:")[1].split("|")[0])
    return 0.0


def test_corrupt_and_audio_only_files_are_rejected_with_hints(tmp_path) -> None:
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"\x00\x01not a video" * 100)
    with pytest.raises(MediaError) as e:
        media.probe(bad)
    assert e.value.hint
    audio_only = tmp_path / "audio.m4a"
    ffmpeg("-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-c:a", "aac", str(audio_only))
    with pytest.raises(MediaError, match="no video stream"):
        media.probe(audio_only)


def test_downscale_to_1920_even_dims(tmp_path) -> None:
    src = tmp_path / "big.mp4"
    ffmpeg("-f", "lavfi", "-i", "testsrc2=size=2562x1442:rate=25:duration=1", "-c:v", "libx264", str(src))
    _p, info = _transcode(src, tmp_path)
    assert info["width"] == 1920 and info["height"] % 2 == 0 and abs(info["height"] - 1081) <= 1


def test_streamed_webm_without_container_duration_is_accepted(tmp_path) -> None:
    """MediaRecorder-style WebM written as a stream has no duration in its header."""
    src = tmp_path / "streamed.webm"
    with open(src, "wb") as out:
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=30:duration=2",
                        "-c:v", "libvpx", "-deadline", "realtime", "-b:v", "500k", "-f", "webm", "pipe:1"],
                       stdout=out, check=True)  # fmt: skip
    raw = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(src)],
                         capture_output=True, text=True, check=True).stdout.strip()  # fmt: skip
    assert raw in ("N/A", ""), f"fixture unexpectedly has a duration: {raw}"
    p = media.probe(src)
    assert p.duration_s == pytest.approx(2.0, abs=0.1)
    _p, info = _transcode(src, tmp_path)
    assert info["frame_count"] == pytest.approx(60, abs=1)


def test_anamorphic_source_keeps_its_display_shape(tmp_path) -> None:
    src = tmp_path / "anamorphic.mp4"
    ffmpeg("-f", "lavfi", "-i", "testsrc2=size=480x360:rate=30:duration=1", "-vf", "setsar=4/3", "-c:v", "libx264", str(src))
    p = media.probe(src)
    assert (p.width, p.height) == (640, 360)  # 480 x 4/3: displayed 16:9
    _p, info = _transcode(src, tmp_path)
    assert (info["width"], info["height"]) == (640, 360)
