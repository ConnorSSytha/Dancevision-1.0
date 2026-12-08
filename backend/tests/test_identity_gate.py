"""Identity gate (SAM 3 tracker mode) and its jump check (default SAM 2.1 mode) on synthetic
two-dancer scenes — no model inference.

Dancer A (the selection) wears a red top and navy trousers; B wears green and white. The scenes cover
an exit and re-entry, a re-entry by the other dancer, a crossing where the mask swaps dancers without
a loss, the backward walk from a selection in the middle of the clip, and a mask jump."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from app.services.frames import FrameSpec
from app.vision import analysis_service, thorough
from app.vision.identity_gate import (
    DEFAULT_GATE,
    DEFAULT_JUMP_CHECK,
    gate_blocks,
    hold_verified_boxes,
    mask_look,
    sample_looks,
    verify_identity,
)
from app.vision.pose.mediapipe_backend import MPPose
from app.vision.sam2_guide import MASK_DOWNSCALE, GuideResult, MaskSample, flag_changes, guide_boxes

FPS, T, STRIDE = 30.0, 61, 6
H = W = 400
FRAMES = [FrameSpec(i, i / FPS) for i in range(T)]
LOOKS = {"A": ((200, 40, 40), (30, 30, 120)), "B": ((40, 180, 60), (230, 230, 230))}


def scene(who: str | None, x: int = 140) -> np.ndarray:
    rgb = np.full((H, W, 3), 120, np.uint8)
    if who is not None:
        top, bottom = LOOKS[who]
        rgb[60:210, x : x + 120] = top
        rgb[210:360, x : x + 120] = bottom
    return rgb


def sample(x: int = 140, flag: str | None = None) -> MaskSample:
    full = np.zeros((H, W), bool)
    full[60:360, x : x + 120] = True
    ys, xs = np.nonzero(full)
    return MaskSample(
        box=np.array([x, 60, x + 120, 360], np.float32), area=float(len(xs)),
        centroid=np.array([xs.mean(), ys.mean()], np.float32), score=4.0,
        mask=full[::MASK_DOWNSCALE, ::MASK_DOWNSCALE].copy(), flag=flag,
    )  # fmt: skip


class Reader:
    def __init__(self, people: dict[int, str | None], xs: dict[int, int]) -> None:
        self.people, self.xs = people, xs

    def iter_frames(self, specs):
        for spec in specs:
            yield spec, scene(self.people.get(spec.index), self.xs.get(spec.index, 140))


def track(people: dict[int, str | None], *, flags: dict[int, str] | None = None,
          xs: dict[int, int] | None = None) -> tuple[GuideResult, Reader]:  # fmt: skip
    """A guide sampled every STRIDE frames; people[k] is who is inside the mask (None = SAM lost),
    xs[k] where (left edge) the mask and that person are; flags[k] a flag the tracker itself set."""
    xs = xs or {}
    res = GuideResult(stride=STRIDE)
    for k in range(0, T, STRIDE):
        res.samples[k] = None if people[k] is None else sample(x=xs.get(k, 140), flag=(flags or {}).get(k))
    full = {i: people[(i // STRIDE) * STRIDE] for i in range(T)}
    full_x = {i: xs.get((i // STRIDE) * STRIDE, 140) for i in range(T)}
    return res, Reader(full, full_x)


def run(people: dict[int, str | None], i0: int = 0, **kw):
    res, reader = track(people, **kw)
    report = verify_identity(res, FRAMES, i0, sample_looks(reader, FRAMES, res))
    boxes = guide_boxes(res, T, 2 * STRIDE)
    blocked = gate_blocks(res, boxes, report)
    hold_verified_boxes(res, boxes, blocked, report)  # as track_thorough does
    return res, report, blocked


def people_of(**spans: str | None) -> dict[int, str | None]:
    """people_of(A="0-12", ...) style helper: ranges of sample frames (inclusive) per person."""
    out: dict[int, str | None] = {}
    for who, ranges in spans.items():
        for part in str(ranges).split(","):
            a, b = (int(v) for v in part.split("-"))
            for k in range(a, b + 1, STRIDE):
                out[k] = None if who == "lost" else who
    assert sorted(out) == list(range(0, T, STRIDE))
    return out


def t(k: int) -> float:
    return round(k / FPS, 3)


def test_a_steady_dancer_is_verified_everywhere() -> None:
    res, report, blocked = run(people_of(A="0-60"))
    assert report.anchor_ok and report.verified == set(res.samples) and not report.unverified
    assert not report.breaks and not report.anchor_requests and not blocked.any()
    assert report.summary(0)["look_distance_median"] < DEFAULT_GATE["verify_distance"]


def test_exit_and_reentry_waits_for_verification_and_measures_the_delay() -> None:
    res, report, blocked = run(people_of(A="0-12,30-60", lost="18-24"))
    assert report.lost == {18, 24} and not report.unverified
    assert report.breaks[0]["kind"] == "lost" and report.breaks[0]["time_s"] == t(18)
    (re,) = report.reacquisitions
    assert re["direction"] == "forward" and re["break_s"] == t(18)
    assert re["reappeared_s"] == t(30) and re["verified_s"] == t(30) and re["confirmed_s"] == t(36)
    assert re["delay_s"] == 0.0 and re["gap_s"] == pytest.approx(0.4)
    # Frames between the last verified sample and the first verified one after the return are gaps,
    # except those less than half a sample interval from a verified sample (13-14, 28-29).
    assert (blocked[15:28] == 1).all() and not blocked[:15].any() and not blocked[28:].any()
    assert report.held_frames == 4
    assert not report.anchor_requests


def test_another_dancer_returning_is_never_verified_and_asks_for_a_new_anchor() -> None:
    res, report, blocked = run(people_of(A="0-12", lost="18-24", B="30-60"))
    assert report.unverified == set(range(30, 61, STRIDE)) and not report.reacquisitions
    assert all(res.samples[k].flag == "identity" for k in report.unverified)  # type: ignore[union-attr]
    assert any(f["kind"] == "identity" for f in res.flags)
    (req,) = report.anchor_requests
    assert req["start_s"] == t(18) and req["reason"].startswith("tracking could not resume")
    assert not blocked[13:15].any() and (blocked[15:25] == 1).all() and (blocked[25:] == 2).all()


def test_a_crossing_that_swaps_the_mask_breaks_on_the_look_and_recovers() -> None:
    res, report, blocked = run(people_of(A="0-24,42-60", B="30-36"))
    (brk,) = report.breaks
    assert brk["kind"] == "look" and brk["time_s"] == t(30) and brk["look_distance"] > DEFAULT_GATE["switch_distance"]
    (re,) = report.reacquisitions
    assert re["break_kind"] == "look" and re["verified_s"] == t(42) and re["delay_s"] == pytest.approx(0.4)
    assert report.unverified == {30, 36} and not report.anchor_requests  # 0.4 s: an ordinary gap
    assert (blocked[27:40] == 2).all() and not blocked[:27].any() and not blocked[40:].any()


def test_the_backward_walk_starts_at_the_selection_and_flags_the_clip_start() -> None:
    res, report, _blocked = run(people_of(B="0-12", A="18-60"), i0=30)
    assert {18, 24, 30, 36, 60} <= report.verified
    assert report.unverified == {0, 6, 12}
    assert report.breaks[0]["direction"] == "backward" and report.breaks[0]["time_s"] == t(12)
    (req,) = report.anchor_requests  # never verified before the clip start: ask for a new anchor
    assert req["start_s"] == t(0)


def test_a_mask_jump_stops_verification_until_a_stable_run_is_confirmed() -> None:
    # The dancer's mask jumps 160 px at 1.0 s and stays there: the jump sample never counts; the next
    # two samples (stable, right look) verify the new position.
    xs = {k: (140 if k < 30 else 260) for k in range(0, T, STRIDE)}
    res, report, _blocked = run(people_of(A="0-60"), xs=xs)
    (brk,) = report.breaks
    assert brk["kind"] == "position" and brk["time_s"] == t(30)
    assert report.unverified == {30} and res.samples[30].flag == "position"  # type: ignore[union-attr]
    assert {36, 42, 60} <= report.verified and report.reacquisitions[0]["verified_s"] == t(36)


def test_the_trackers_cascading_jump_flags_do_not_hold_the_dancer_forever() -> None:
    """flag_changes compares with the last trusted sample, so after one jump every later sample stays
    flagged (seen on the labeled Hiplet clip: 20 flags in a row from 2.1 s). The gate re-judges jumps
    against the last verified sample instead and resumes once the new position is stable."""
    xs = {k: (140 if k < 30 else 260) for k in range(0, T, STRIDE)}
    cascade = {k: "position" for k in range(30, T, STRIDE)}  # what flag_changes left after the jump
    res, report, blocked = run(people_of(A="0-60"), xs=xs, flags=cascade)
    assert report.tracker_flags_replaced == len(cascade)
    assert report.unverified == {30} and {36, 42, 48, 54, 60} <= report.verified
    assert not any(f["kind"] == "position" and f["time_s"] > t(30) for f in res.flags)
    assert (blocked[27:34] == 2).all() and not blocked[:27].any() and not blocked[34:].any()


def test_a_long_unverified_stretch_in_the_middle_asks_for_a_new_anchor() -> None:
    _res, report, _blocked = run(people_of(A="0-12,54-60", B="18-48"))
    (req,) = report.anchor_requests
    assert req["start_s"] == t(18) and req["end_s"] >= t(48) and "check whether your dancer is visible" in req["reason"]
    assert report.reacquisitions[0]["verified_s"] == t(54)


def test_without_an_anchor_look_the_gate_keeps_the_trackers_judgement() -> None:
    res, reader = track(people_of(A="0-60"))
    looks = sample_looks(reader, FRAMES, res)
    looks[0] = None  # e.g. a tiny mask on the selection frame
    report = verify_identity(res, FRAMES, 0, looks)
    assert not report.anchor_ok and report.reason and report.verified == set(res.samples)
    assert not report.unverified and not any(s.flag for s in res.samples.values() if s is not None)


def test_mask_look_needs_enough_pixels() -> None:
    mask = np.zeros((H // MASK_DOWNSCALE, W // MASK_DOWNSCALE), bool)
    mask[10:14, 10:14] = True
    assert mask_look(scene("A"), mask) is None
    mask[15:90, 35:65] = True
    look = mask_look(scene("A"), mask)
    assert look is not None and abs(float(look.sum()) - 1.0) < 1e-5


# ----------------------------------------------------------------------------- jump check (default SAM 2.1)
def jumps(people: dict[int, str | None], *, xs: dict[int, int] | None = None, cascade: bool = True):
    """The default mode's jump check on a guide whose flags come from the tracker's own flag_changes."""
    res, reader = track(people, xs=xs)
    if cascade:
        flag_changes(res, FRAMES, "SAM 2")
    report = verify_identity(res, FRAMES, 0, sample_looks(reader, FRAMES, res), DEFAULT_JUMP_CHECK)
    return res, report


MOVE = {k: (140 if k < 30 else 260) for k in range(0, T, STRIDE)}  # the dancer moves 120 px at 1.0 s


def test_jump_check_re_trusts_a_dancer_who_moved_after_a_stable_run_that_looks_right() -> None:
    res, report = jumps(people_of(A="0-60"), xs=MOVE)
    assert report.tracker_flags_replaced == 6  # flag_changes flagged 30..60 against the stale sample at 24
    assert report.unverified == {30} and res.samples[30].flag == "position"  # type: ignore[union-attr]
    assert {36, 42, 48, 54, 60} <= report.verified and report.reacquisitions[0]["verified_s"] == t(36)
    summary = report.summary(0)
    assert summary["mode"] == "jumps" and summary["blocked_frames"] == 0 and not summary["anchor_requests"]
    assert "switch_distance" not in summary["settings"]


def test_jump_check_keeps_a_jumped_mask_untrusted_when_it_looks_like_someone_else() -> None:
    res, report = jumps(people_of(A="0-24", B="30-60"), xs=MOVE)
    assert report.unverified == set(range(30, 61, STRIDE)) and not report.reacquisitions
    assert all(res.samples[k].flag is not None for k in report.unverified)  # type: ignore[union-attr]
    assert not report.anchor_requests  # the jump check holds nothing as a gap, so it asks for no box


def test_jump_check_has_no_look_only_breaks_and_accepts_the_first_mask_after_a_loss() -> None:
    """The earlier default behaviour outside jumps: a look change at the same place and the mask that
    follows a loss are accepted as they are (identity after a loss is the SAM 3 mode's gate)."""
    _res, swap = jumps(people_of(A="0-24,42-60", B="30-36"))
    assert not swap.breaks and not swap.unverified
    _res, back = jumps(people_of(A="0-12", lost="18-24", B="30-60"))
    assert back.lost == {18, 24} and not back.unverified and not back.breaks


def test_default_thorough_config_runs_the_jump_check(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(analysis_service, "sam2_status", lambda: (True, None))
    rec = analysis_service.thorough_recovery(True)
    assert rec["guide"] == "sam2" and rec["jump_check"] == DEFAULT_JUMP_CHECK and "identity_gate" not in rec
    assert "jump_check" not in analysis_service.thorough_recovery(False)  # no box, no SAM: nothing to check


def _crop_pose(pic: np.ndarray) -> list[MPPose]:
    """A stand-in for MediaPipe: one pose filling the coloured (non-grey) region of the crop."""
    ys, xs = np.nonzero((pic != 120).any(axis=-1))
    if len(xs) < 50:
        return []
    x1, y1, x2, y2 = xs.min(), ys.min(), xs.max(), ys.max()
    w, h = x2 - x1, y2 - y1
    img = np.tile(np.array([x1 + w / 2, y1 + 0.3 * h, 0, 0.95, 0.95], np.float32), (33, 1))
    img[[11, 12, 23, 24], :2] = [[x1 + 0.3 * w, y1 + 0.2 * h], [x1 + 0.7 * w, y1 + 0.2 * h],
                                 [x1 + 0.35 * w, y1 + 0.5 * h], [x1 + 0.65 * w, y1 + 0.5 * h]]  # fmt: skip
    img[[25, 26, 27, 28], :2] = [[x1 + 0.35 * w, y1 + 0.75 * h], [x1 + 0.65 * w, y1 + 0.75 * h],
                                 [x1 + 0.35 * w, y1 + 0.97 * h], [x1 + 0.65 * w, y1 + 0.97 * h]]  # fmt: skip
    return [MPPose(image=img, world=img.copy())]


@pytest.mark.parametrize("with_check", [False, True], ids=["before", "default"])
def test_default_mode_keeps_mask_guidance_after_the_dancer_moves(monkeypatch: pytest.MonkeyPatch, with_check: bool) -> None:
    """End to end through track_thorough with a SAM 2.1 guide whose own flags cascaded after a real
    move: before the jump check the mask stopped guiding from 0.83 s; now it guides again from 1.2 s."""
    res, reader = track(people_of(A="0-60"), xs=MOVE)
    flag_changes(res, FRAMES, "SAM 2")
    monkeypatch.setattr(thorough, "follow_dancer", lambda *_a, **_k: res)
    monkeypatch.setattr(analysis_service, "sam2_status", lambda: (True, None))
    cfg = analysis_service.thorough_recovery(True)
    if not with_check:
        cfg.pop("jump_check")  # the configuration before 2026-12-01

    class Backend:
        def run_with_oom_fallback(self, func, **_):
            return func()

        def detect(self, pic, num_poses, *, variant=None):
            assert variant == "heavy"
            return _crop_pose(pic)

        def has_variant(self, variant):
            return True

    ctx = SimpleNamespace(check_cancelled=lambda: None, progress=lambda *_: None, warn=lambda *_: None)
    result = thorough.track_thorough(ctx, Backend(), reader, FRAMES, {"time_s": 0.0, "box": [140, 60, 260, 360]},
                                     W, H, "heavy", cfg, lambda *_a, **_k: None, T)  # fmt: skip
    s = result.summary
    assert s["guide_used"] == "sam2" and s["identity_gate"] is None
    if with_check:
        assert s["jump_check"]["reacquisitions"][0]["verified_s"] == t(36)
        assert s["guided_frames"] >= 25 + 25  # 0-24 and 36-60
    else:
        assert s["jump_check"] is None and s["guided_frames"] <= 25  # only before the move
