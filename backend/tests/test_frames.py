"""Frame planning and frame-accurate FFmpeg decoding."""

from __future__ import annotations

import numpy as np

from app.services.frames import FrameReader, plan_frames, scaled_size


def _rgb_from_luma(y: int) -> float:
    """counter_video stores luma Y in limited (TV) range; decoding to RGB maps 16..235 -> 0..255."""
    return float(np.clip((y - 16) * 255.0 / 219.0, 0, 255))


def test_plan_frames_full_and_range() -> None:
    frames = plan_frames(30.0, 90)
    assert len(frames) == 90 and frames[0].index == 0 and frames[-1].index == 89
    sub = plan_frames(30.0, 90, start_s=1.0, end_s=2.0)
    assert sub[0].index == 30 and sub[-1].index == 60
    assert abs(sub[0].time_s - 1.0) < 1e-9


def test_plan_frames_subsampled_unique_and_in_range() -> None:
    frames = plan_frames(29.97, 300, start_s=0.5, end_s=8.0, sample_fps=10)
    idx = [f.index for f in frames]
    assert idx == sorted(set(idx))
    assert all(0.5 - 1e-6 <= f.time_s <= 8.0 + 1e-6 for f in frames)
    gaps = np.diff([f.time_s for f in frames])
    assert np.all(np.abs(gaps - 0.1) < 1 / 29.97 + 1e-6)


def test_plan_frames_out_of_range_is_empty() -> None:
    assert plan_frames(30.0, 30, start_s=5.0, end_s=6.0) == []


def test_scaled_size_even_and_bounded() -> None:
    w, h, s = scaled_size(1920, 1080, 1280)
    assert (w, h) == (1280, 720) and abs(s - 2 / 3) < 1e-6
    w, h, s = scaled_size(1081, 1921, None)
    assert w % 2 == 0 and h % 2 == 0


def test_frame_reader_is_frame_accurate(counter_video) -> None:
    reader = FrameReader(counter_video, 64, 64, 30.0)
    wanted = plan_frames(30.0, 60, start_s=0.5, end_s=1.2)
    got = list(reader.iter_frames(wanted))
    assert len(got) == len(wanted)
    assert reader.short_read is None
    for spec, img in got:
        expected = _rgb_from_luma((spec.index * 4) % 256)
        assert abs(float(img.mean()) - expected) <= 2.0, (spec.index, img.mean(), expected)


def test_frame_reader_single_frame_and_scaling(counter_video) -> None:
    reader = FrameReader(counter_video, 64, 64, 30.0, max_side=32)
    img = reader.read_frame(1.0)  # frame 30
    assert img.shape == (32, 32, 3)
    assert abs(float(img.mean()) - _rgb_from_luma((30 * 4) % 256)) <= 2.0
