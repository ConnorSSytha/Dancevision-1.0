"""Canonical skeleton mapping and PoseSequence container."""

from __future__ import annotations

import numpy as np
import pytest

from app.vision.pose.sequence import PoseSequence
from app.vision.pose.skeleton import (
    CANONICAL_JOINTS,
    HALPE_26,
    MEDIAPIPE_33,
    MHR_70,
    MIRROR_PERMUTATION,
    NUM_JOINTS,
    J,
    map_to_canonical,
)


def test_mediapipe_mapping_preserves_named_points() -> None:
    xy = np.arange(33 * 2, dtype=np.float32).reshape(33, 2)
    conf = np.linspace(0.1, 0.9, 33).astype(np.float32)
    kp, c, provided = map_to_canonical(xy, conf, "mediapipe_33")
    assert provided.all()
    assert np.allclose(kp[J("left_wrist")], xy[MEDIAPIPE_33.index("left_wrist")])
    assert np.allclose(kp[J("right_toe")], xy[MEDIAPIPE_33.index("right_foot_index")])
    assert c[J("left_heel")] == pytest.approx(conf[MEDIAPIPE_33.index("left_heel")])


def test_coco_mapping_marks_feet_not_provided() -> None:
    xy = np.ones((4, 17, 2), np.float32)
    kp, c, provided = map_to_canonical(xy, None, "coco_17")
    assert provided[: 17].all() and not provided[17:].any()
    assert np.isnan(kp[:, J("left_heel")]).all()
    assert (c[:, J("left_toe")] == 0).all()


def test_halpe_and_mhr_mappings() -> None:
    xy = np.random.default_rng(0).random((26, 2)).astype(np.float32)
    kp, _, provided = map_to_canonical(xy, None, "halpe_26")
    assert provided.all()
    assert np.allclose(kp[J("left_toe")], xy[HALPE_26.index("left_big_toe")])
    xyz = np.random.default_rng(1).random((70, 3)).astype(np.float32)
    kp3, _, provided3 = map_to_canonical(xyz, None, "mhr_70")
    assert provided3.all()
    assert np.allclose(kp3[J("right_wrist")], xyz[MHR_70.index("right-wrist")])


def test_wrong_keypoint_count_raises() -> None:
    with pytest.raises(ValueError):
        map_to_canonical(np.zeros((17, 2)), None, "mediapipe_33")


def test_mirror_permutation_is_involution_and_swaps_sides() -> None:
    assert (MIRROR_PERMUTATION[MIRROR_PERMUTATION] == np.arange(NUM_JOINTS)).all()
    assert CANONICAL_JOINTS[MIRROR_PERMUTATION[J("left_elbow")]] == "right_elbow"
    assert MIRROR_PERMUTATION[J("nose")] == J("nose")


def _seq(t: int = 10, with_3d: bool = True) -> PoseSequence:
    rng = np.random.default_rng(42)
    ts = np.arange(t) / 30.0 + 1.0
    return PoseSequence(
        timestamps=ts,
        frame_indices=np.arange(t) + 30,
        image_size=(640, 480),
        kp2d=rng.random((t, NUM_JOINTS, 2)).astype(np.float32) * 400,
        conf2d=rng.random((t, NUM_JOINTS)).astype(np.float32),
        detected=np.ones(t, bool),
        bbox=np.tile(np.array([10, 20, 300, 400], np.float32), (t, 1)),
        provided=np.ones(NUM_JOINTS, bool),
        source_2d="mediapipe",
        kp3d=rng.normal(size=(t, NUM_JOINTS, 3)).astype(np.float32) if with_3d else None,
        source_3d="mediapipe_world" if with_3d else None,
        raw={"mediapipe_image": rng.random((t, 33, 5)).astype(np.float32)},
        meta={"model": "pose_landmarker_full", "device": "cpu"},
    )


def test_save_load_roundtrip(tmp_path) -> None:
    seq = _seq()
    seq.save(tmp_path / "pose.npz")
    back = PoseSequence.load(tmp_path / "pose.npz")
    assert np.allclose(back.timestamps, seq.timestamps)
    assert np.allclose(back.kp2d, seq.kp2d, equal_nan=True)
    assert np.allclose(back.kp3d, seq.kp3d, equal_nan=True)
    assert back.raw["mediapipe_image"].shape == (10, 33, 5)
    assert back.meta == seq.meta
    assert back.image_size == (640, 480)
    assert back.source_3d == "mediapipe_world"


def test_mirrored_twice_is_identity_and_flips_x() -> None:
    seq = _seq()
    mir = seq.mirrored()
    w = seq.image_size[0]
    assert np.allclose(mir.kp2d[:, J("left_wrist"), 0], w - seq.kp2d[:, J("right_wrist"), 0])
    assert np.allclose(mir.kp3d[:, J("left_wrist"), 0], -seq.kp3d[:, J("right_wrist"), 0])
    assert mir.meta["mirrored"] is True
    back = mir.mirrored()
    assert np.allclose(back.kp2d, seq.kp2d)
    assert np.allclose(back.kp3d, seq.kp3d)
    assert np.allclose(back.bbox, seq.bbox)


def test_slice_time_keeps_raw_aligned() -> None:
    seq = _seq(30)
    part = seq.slice_time(1.1, 1.5)
    assert part.n_frames == len(part.raw["mediapipe_image"])
    assert part.start_s >= 1.1 - 1e-6 and part.end_s <= 1.5 + 1e-6


def test_shape_validation() -> None:
    with pytest.raises(ValueError):
        PoseSequence(
            timestamps=np.arange(3) / 30,
            frame_indices=np.arange(3),
            image_size=(10, 10),
            kp2d=np.zeros((3, NUM_JOINTS - 1, 2)),
            conf2d=np.zeros((3, NUM_JOINTS)),
            detected=np.ones(3, bool),
            bbox=np.zeros((3, 4)),
            provided=np.ones(NUM_JOINTS, bool),
            source_2d="x",
        )
    with pytest.raises(ValueError):
        PoseSequence(
            timestamps=np.array([0.0, 0.0, 0.1]),
            frame_indices=np.arange(3),
            image_size=(10, 10),
            kp2d=np.zeros((3, NUM_JOINTS, 2)),
            conf2d=np.zeros((3, NUM_JOINTS)),
            detected=np.ones(3, bool),
            bbox=np.zeros((3, 4)),
            provided=np.ones(NUM_JOINTS, bool),
            source_2d="x",
        )
