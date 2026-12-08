"""Observed source events, independent timing and form, and versioned saved results."""
from __future__ import annotations

import numpy as np
import pytest

from app.analysis.motion_event_rotation import measure_event_rotations, pair_event_rotations
from app.analysis.motion_events import extract_events, label_and_pair
from app.schemas.comparison import ComparisonResult, PracticeData
from app.vision.motion3d import F_IDENTITY
from app.vision.pose.sequence import FRAME_AMBIGUOUS, PoseSequence
from app.vision.pose.skeleton import J
from tests.synth_pose import make_dancer
from tests.test_analysis_engine import run, times
from tests.test_precision3d import build, make, turn_torso_left

MANUAL = PracticeData(beat_source="manual", count1_s=0, spacing_marker_s=0.5, spacing_beats=1)
ARM = "peak_elbow_extension"
FOOT = "possible_foot_plant"
LOW = "landing_low_point"


def _land_and_reach(
    *, shift: float = 0, depth: float = 0.25, bend: float = 20, repeats: tuple[float, ...] = (0, 4),
) -> PoseSequence:
    t = times(0, 7)
    clock = t - shift
    def elbow(ts: np.ndarray) -> np.ndarray:
        return 65 - (65 - bend) * sum(np.exp(-((ts - shift - phrase - 2.3) / 0.22) ** 2)
                                     for phrase in repeats)

    seq = make_dancer(t, elbow_r=elbow)
    foot = np.full_like(t, 602)
    # A descending left foot comes to a stop, then the pelvis dips as the knee bends.
    for phrase in repeats:
        contact = phrase + 1.0
        foot += 30 * np.clip(np.minimum(clock - contact + 0.2, contact + 0.7 - clock) * 5, 0, 1)
        dip_at = clock - contact - 0.17
        dip = depth * np.maximum(0, 1 - np.abs(dip_at) / 0.17)
        for side in ("left", "right"):
            for part in ("hip", "shoulder", "elbow", "wrist"):
                seq.kp2d[:, J(f"{side}_{part}"), 1] += 100 * dip
        seq.kp2d[:, J("left_knee"), 0] += 180 * dip
    for joint in ("left_heel", "left_toe"):
        seq.kp2d[:, J(joint), 1] = foot
    return seq


def _event(events, kind: str):
    return next(e for e in events if e.kind == kind)


@pytest.mark.parametrize(("shift", "depth", "bend"), [(-0.2, 0.16, 30), (0.2, 0.36, 10)])
def test_repeated_phrases_keep_timing_separate_from_the_form_at_each_event(shift, depth, bend) -> None:
    ref, take = _land_and_reach(), _land_and_reach(shift=shift, depth=depth, bend=bend)
    result = run(ref, take.mirrored(), sync_offset_s=0, mirror="on")
    events = label_and_pair(result, MANUAL)
    assert events is not None and events.version == 2 and not events.coaching_validated
    assert len(events.reference) == len(events.performance) == len(events.pairs) == 6
    assert len({p.performance_index for p in events.pairs}) == 6
    for pair in events.pairs:
        a, b = events.reference[pair.reference_index], events.performance[pair.performance_index]
        assert a.kind == b.kind and a.side != b.side and a.label.phrase == b.label.phrase
        assert pair.timing_delta_s == pytest.approx(shift, abs=0.001)
        if a.kind == LOW:
            assert a.value == pytest.approx(0.25, abs=0.01)
            assert pair.value_delta == pytest.approx(depth - 0.25, abs=0.01)
            assert np.sign(pair.differences["pelvis_height_above_foot"].delta) == -np.sign(depth - 0.25)
            assert pair.differences["straightening_time"].delta == pytest.approx(shift, abs=0.001)
            assert a.measurements["straightening_time"].support.samples >= 3
        if a.kind == ARM:
            assert pair.value_delta == pytest.approx(20 - bend, abs=0.001)
            assert np.sign(pair.differences["reach"].delta) == np.sign(20 - bend)
            assert a.measurements["hold_duration"].value > 0
        assert a.time_s == pytest.approx(ref.timestamps[a.frame])
        assert a.support.first_frame <= a.frame <= a.support.last_frame
        assert a.model_version == "synthetic"


def test_same_clip_paths_and_count_relabeling() -> None:
    seq = _land_and_reach()
    result = run(seq, seq, sync_offset_s=0, mirror="off")
    counts = label_and_pair(result, MANUAL)
    assert counts.reference_coverage["right_arm"].measurable_samples == seq.n_frames
    assert {p.timing_delta_s for p in counts.pairs} == {0}
    assert len(counts.path_pairs) == 2
    assert all(p.length.delta == p.net_displacement.delta == p.shape_error.value == 0 for p in counts.path_pairs)
    assert counts.reference_paths[0].points
    moved = label_and_pair(result, MANUAL.model_copy(update={"count1_s": 0.5, "spacing_marker_s": 1.0}))
    arm_before, arm_after = [_event(out.reference, ARM) for out in (counts, moved)]
    assert arm_after.label.count == arm_before.label.count - 1
    assert arm_after.measurements == arm_before.measurements
    assert arm_after.support == arm_before.support
    assert not label_and_pair(result, PracticeData()).pairs
    result.alignment.beats_ref_s = [i / 2 for i in range(15)]
    audio = label_and_pair(result, PracticeData())
    assert audio.phrase_source == "audio"
    assert audio.pairs == counts.pairs


def test_path_changes_between_equal_extensions() -> None:
    ref, perf = _land_and_reach(), _land_and_reach(shift=0.2)
    # Move the upper and lower arm together in the middle of the path. Elbow flexion at the
    # observed events stays the same while the midpoint travels away and back.
    t = perf.timestamps
    rotation = np.radians(85) * np.maximum(0, 1 - abs(t - 4.5) / 0.7)
    shoulder = perf.kp2d[:, J("right_shoulder")]
    joints = [J("right_elbow"), J("right_wrist")]
    d = perf.kp2d[:, joints] - shoulder[:, None]
    c, s = np.cos(rotation)[:, None], np.sin(rotation)[:, None]
    perf.kp2d[:, joints] = shoulder[:, None] + np.stack((d[..., 0] * c - d[..., 1] * s,
                                                       d[..., 0] * s + d[..., 1] * c), axis=-1)
    events = label_and_pair(run(ref, perf, sync_offset_s=0.1, mirror="off"), MANUAL)
    arm_pairs = [p for p in events.pairs if events.reference[p.reference_index].kind == ARM]
    assert [p.timing_delta_s for p in arm_pairs] == pytest.approx([0.1, 0.1], abs=0.001)
    assert [p.differences["reach"].delta for p in arm_pairs] == [0, 0]
    path_pair = next(p for p in events.path_pairs if events.reference_paths[p.reference_index].joint == "wrist")
    assert path_pair.length.delta > 1 and path_pair.shape_error.value > 0.2
    assert path_pair.net_displacement.delta == pytest.approx(0, abs=0.001)


def test_ambiguous_audio_does_not_remove_independently_measured_form() -> None:
    seq = _land_and_reach()
    result = run(seq, seq, mirror="off")
    result.summary.timing.needs_confirmation = True
    events = label_and_pair(result, MANUAL)
    assert events.pairs
    assert all(p.timing_delta_s is None and p.timing_unavailable_reason == "ambiguous_music_sync" for p in events.pairs)
    arm = next(p for p in events.pairs if events.reference[p.reference_index].kind == ARM)
    assert arm.differences["elbow_angle"].delta == 0


def test_ambiguous_and_cross_phrase_matches_are_left_unpaired() -> None:
    seq = _land_and_reach()
    result = run(seq, seq, sync_offset_s=0, mirror="off")
    event = _event(result.motion_events.reference, ARM)
    result.motion_events.reference = [event]
    result.motion_events.performance = [event.model_copy(update={"time_s": event.time_s + d}) for d in (-0.07, 0.07)]
    result.motion_events.reference_paths = []
    result.motion_events.performance_paths = []
    events = label_and_pair(result, MANUAL)
    assert events.pairs == [] and events.reference[0].match_status == "ambiguous"

    result.motion_events.reference = [event.model_copy(update={"time_s": 3.9})]
    result.motion_events.performance = [event.model_copy(update={"time_s": 4.1})]
    events = label_and_pair(result, MANUAL)
    assert not events.pairs
    assert events.reference[0].label.phrase == 1 and events.performance[0].label.phrase == 2


def test_different_camera_angles_keep_timing_and_withhold_2d_form() -> None:
    seq = _land_and_reach()
    result = run(seq, seq, sync_offset_s=0, mirror="off")
    # A foreshortened shoulder span at the take's own event also blocks geometry when global views agree.
    _event(result.motion_events.performance, ARM).view_ratio = 0.15
    events = label_and_pair(result, MANUAL)
    pair = next(p for p in events.pairs if events.reference[p.reference_index].kind == ARM)
    assert pair.timing_delta_s == 0
    assert pair.differences["reach"].delta is None
    assert pair.differences["reach"].unavailable_reason == "incomparable_views"
    assert pair.differences["hold_duration"].delta == 0


def test_occlusion_tracking_ambiguity_and_clipping_break_support() -> None:
    seq = _land_and_reach()
    first_contact = np.argmin(abs(seq.timestamps - 1.0))
    first_low = np.argmin(abs(seq.timestamps - 1.17))
    seq.conf2d[first_contact, J("left_heel")] = 0.1
    seq.frame_status[first_low] = FRAME_AMBIGUOUS
    middle = np.argmin(abs(seq.timestamps - 3.3))
    seq.kp2d[middle, J("right_wrist"), 0] = 0
    events, paths, coverage = extract_events(seq, 0, 7)
    assert [(e.kind, round(e.time_s, 2)) for e in events if e.kind in (FOOT, LOW)] == [(FOOT, 5), (LOW, 5.17)]
    assert not paths[0].points and paths[0].length.unavailable_reason == "clipped_joints"
    assert coverage["left_foot"].unavailable_samples["uncertain_dancer_identity"] == 1
    assert coverage["right_arm"].unavailable_samples["clipped_joints"] == 1


def test_low_point_unavailable_when_hips_are_clipped_at_contact() -> None:
    seq = _land_and_reach()
    seq.kp2d[30, J("left_hip"), 1] = 0
    events, _, _ = extract_events(seq, 0, 3)
    plant = _event(events, FOOT)
    assert plant.measurements["pelvis_drop"].unavailable_reason == "clipped_joints"
    assert all(e.kind != LOW for e in events)


def test_does_not_time_an_extended_flat_peak() -> None:
    t = times(0, 3)
    seq = make_dancer(t, elbow_r=lambda ts: 20 + np.clip((abs(ts - 1.5) - 0.16) * 300, 0, 45))
    result = run(seq, seq, sync_offset_s=0, mirror="off")
    events = label_and_pair(result, MANUAL)
    assert events.reference[0].validity == "indeterminate_time"
    assert events.pairs[0].timing_unavailable_reason == "indeterminate_peak"
    assert events.pairs[0].timing_delta_s is None
    assert events.pairs[0].differences["hold_duration"].delta == 0


def test_rotation_uses_own_event_frame_and_numeric_3d_evidence() -> None:
    ref, take = _land_and_reach(repeats=(0,)), _land_and_reach(shift=-0.2, repeats=(0,))
    result = run(ref, take, sync_offset_s=0, mirror="off")
    r = build(make(7.1))
    p = build(make(7.1, change=turn_torso_left))
    saved = measure_event_rotations(result, r, p, {"torso_turn"})
    events = label_and_pair(result, MANUAL)
    output = pair_event_rotations(saved, events)
    arm = next(pair for pair in output.pairs if events.reference[pair.reference_index].kind == ARM)
    assert arm.torso_turn.delta == pytest.approx(35, abs=0.2)
    assert arm.pelvis_turn.delta is None and arm.pelvis_turn.unavailable_reason == "unreliable_depth"
    assert output.performance[arm.performance_index].torso_turn.support.first_frame == 63
    p.flags[63] |= F_IDENTITY
    blocked = measure_event_rotations(result, r, p, {"torso_turn"})
    assert blocked.performance[arm.performance_index].torso_turn.unavailable_reason == "uncertain_dancer_identity"


def test_saved_v1_and_no_event_block_remain_readable() -> None:
    seq = _land_and_reach()
    result = run(seq, seq, sync_offset_s=0, mirror="off")
    old = result.model_dump(exclude={"motion_events"})
    assert ComparisonResult.model_validate(old).motion_events is None
    old["motion_events"] = {"reference": [{"kind": ARM, "side": "right", "time_s": 1, "value": 160, "unit": "deg"}],
                            "performance": [], "pairs": []}
    restored = ComparisonResult.model_validate(old)
    assert restored.motion_events.version == 1
    assert label_and_pair(restored, MANUAL) == restored.motion_events
    assert restored.motion_events.reference[0].value == 160
