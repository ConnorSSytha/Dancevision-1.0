"""Precision 3D: building the 3D motion and comparing it on the music clock (synthetic skeletons
with a known change at a known count)."""

from __future__ import annotations

import numpy as np

from app.analysis.compare3d import compare3d, mirror_motion
from app.vision.motion3d import F_IDENTITY, Motion3D, build_motion3d, motion3d_status
from app.vision.pose.sequence import FRAME_AMBIGUOUS, PoseSequence
from app.vision.pose.skeleton import NUM_JOINTS, J

FPS = 30.0
BEATS = [i * 0.5 for i in range(0, 17)]  # 8-count 1 = 0.0-4.0 s, count 5 = 2.0-2.5 s


def standing() -> np.ndarray:
    """Canonical 3D skeleton facing the camera (+Z), metres, hip-midpoint origin."""
    p = np.zeros((NUM_JOINTS, 3))
    for side, s in (("left", 1.0), ("right", -1.0)):  # the dancer's left is image right (+X) when facing the camera
        p[J(f"{side}_shoulder")] = [0.18 * s, 0.50, 0.0]
        p[J(f"{side}_elbow")] = [0.22 * s, 0.22, 0.0]
        p[J(f"{side}_wrist")] = [0.24 * s, -0.04, 0.0]
        p[J(f"{side}_hip")] = [0.10 * s, 0.0, 0.0]
        p[J(f"{side}_knee")] = [0.10 * s, -0.45, 0.0]
        p[J(f"{side}_ankle")] = [0.10 * s, -0.90, 0.0]
        p[J(f"{side}_heel")] = [0.10 * s, -0.95, -0.04]
        p[J(f"{side}_toe")] = [0.10 * s, -0.95, 0.12]
        p[J(f"{side}_eye")] = [0.03 * s, 0.75, 0.08]
        p[J(f"{side}_ear")] = [0.07 * s, 0.72, 0.0]
    p[J("nose")] = [0.0, 0.70, 0.10]
    return p


def make(seconds: float = 6.0, change=None) -> PoseSequence:  # noqa: ANN001
    t = np.arange(int(seconds * FPS)) / FPS
    kp3d = np.repeat(standing()[None], len(t), axis=0)
    for k, tk in enumerate(t):
        kp3d[k] += 0.01 * np.sin(2 * np.pi * tk / 1.7)  # a little movement
        if change is not None and 2.0 <= tk < 2.5:
            change(kp3d[k])
    T = len(t)
    return PoseSequence(
        timestamps=t, frame_indices=np.arange(T), image_size=(1280, 720),
        kp2d=np.zeros((T, NUM_JOINTS, 2), np.float32), conf2d=np.ones((T, NUM_JOINTS), np.float32),
        detected=np.ones(T, bool), bbox=np.tile([500.0, 100.0, 700.0, 700.0], (T, 1)), provided=np.ones(NUM_JOINTS, bool),
        source_2d="synthetic", kp3d=kp3d.astype(np.float32), conf3d=np.ones((T, NUM_JOINTS), np.float32),
        provided_3d=np.ones(NUM_JOINTS, bool), source_3d="synthetic", frame_status=np.zeros(T, np.uint8),
    )  # fmt: skip


def deeper_landing(p: np.ndarray) -> None:
    for side in ("left", "right"):  # knees forward and up: the pelvis sits lower over the feet
        p[J(f"{side}_knee")] += [0.0, 0.10, 0.25]
        p[J(f"{side}_ankle")] += [0.0, 0.22, 0.0]
        p[J(f"{side}_heel")] += [0.0, 0.22, 0.0]
        p[J(f"{side}_toe")] += [0.0, 0.22, 0.0]


def reach_right_forward(p: np.ndarray) -> None:
    p[J("right_elbow")] = p[J("right_shoulder")] + [0.0, 0.0, 0.28]
    p[J("right_wrist")] = p[J("right_shoulder")] + [0.0, 0.0, 0.54]


def turn_torso_left(p: np.ndarray) -> None:
    a = np.radians(35)  # the dancer's left shoulder goes back (away from the camera)
    rot = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    for n in ("left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist"):
        p[J(n)] = rot @ p[J(n)]


def build(seq: PoseSequence, flip_change=None, flip_window=(0.0, 99.0)) -> Motion3D:  # noqa: ANN001
    """With a flip-test estimate: identical to the original (a mirror-consistent model) unless
    ``flip_change`` alters it inside ``flip_window`` (a model that disagrees with itself there)."""
    fk = seq.kp3d.copy()
    if flip_change is not None:
        for k, tk in enumerate(seq.timestamps):
            if flip_window[0] <= tk < flip_window[1]:
                flip_change(fk[k])
    return build_motion3d(seq, flip=(fk, seq.conf3d.copy()))


def run(perf_change, views=("side", "side"), mirror=False, perf_flip=None, flip_window=(0.0, 99.0)):  # noqa: ANN001,ANN202
    ref = build(make())
    perf = build(make(change=perf_change), flip_change=perf_flip, flip_window=flip_window)
    grid = list(np.arange(0.0, 5.9, 1 / 15))
    return compare3d(ref, perf, grid, grid, {"reference": views[0], "performance": views[1]}, mirror, BEATS)


def rotate_shoulders(deg: float):  # noqa: ANN201
    def f(p: np.ndarray) -> None:
        a = np.radians(deg)
        rot = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        for n in ("left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist"):
            p[J(n)] = rot @ p[J(n)]

    return f


def test_same_clip_control_has_no_correction() -> None:
    r = run(None)
    assert r["correction"] is None and r["no_correction_reason"]
    assert all(m["mean_abs_diff"] is not None and m["mean_abs_diff"] < 1e-6 for m in r["metrics"] if m["reliability"] != "hidden")


def test_deeper_landing_is_found_at_the_right_count_with_the_direction() -> None:
    c = run(deeper_landing, views=("frontal", "frontal"))["correction"]
    assert c and c["where"] == "8-count 1, count 5" and c["metric"] in ("landing_depth", "knee_bend_left", "knee_bend_right")
    landing = [x for x in run(deeper_landing, views=("frontal", "frontal"))["corrections"] if x["metric"] == "landing_depth"][0]
    assert landing["direction"] == "less" and "higher" in landing["action"] and landing["reliability"] == "numeric"


def test_forward_reach_change_names_the_arm_and_direction() -> None:
    side_view = run(reach_right_forward, views=("side", "three_quarter"))
    reach = [x for x in side_view["corrections"] if x["metric"] == "reach_forward_right"][0]
    assert reach["count"] == 5 and reach["side"] == "right" and "further forward" not in reach["action"]
    assert reach["direction"] == "more" and reach["reliability"] == "numeric" and reach["difference"] > 0.15
    frontal = run(reach_right_forward, views=("frontal", "frontal"))
    rf = [x for x in frontal["corrections"] if x["metric"] == "reach_forward_right"][0]
    assert rf["reliability"] == "direction" and rf["difference"] is None  # depth seen from the front: no numbers


def test_torso_turn_change_gives_count_part_and_turn_direction() -> None:
    r = run(turn_torso_left)
    turn = [x for x in r["corrections"] if x["metric"] == "torso_turn"][0]
    assert turn["count"] == 5 and turn["body_part"] == "upper body"
    assert turn["direction"] == "more" and "to your right" in turn["action"]  # yours turned further left than the reference


def test_mirrored_comparison_phrases_sides_for_the_performer() -> None:
    r = run(reach_right_forward, mirror=True)
    reach = [x for x in r["corrections"] if x["metric"].startswith("reach_forward")][0]
    assert reach["side"] == "right"  # the performer's own right arm, matched with the reference's left


def test_identity_flags_and_mirror_helpers() -> None:
    seq = make()
    seq.frame_status[10:14] = FRAME_AMBIGUOUS
    m = build_motion3d(seq)
    assert (m.flags[10:14] & F_IDENTITY).all() and not m.valid[10:14].any()
    mm = mirror_motion(m)
    assert np.allclose(mm.joints[0, J("left_shoulder"), 0], -m.joints[0, J("right_shoulder"), 0])
    assert abs(m.segments["leg"] - 0.9) < 0.02 and abs(m.segments["arm"] - (np.hypot(0.04, 0.28) + np.hypot(0.02, 0.26))) < 0.02


def test_motion_file_round_trip(tmp_path) -> None:
    m = build_motion3d(make())
    m.save(tmp_path / "motion3d.npz")
    back = Motion3D.load(tmp_path / "motion3d.npz")
    assert np.allclose(np.nan_to_num(back.joints), np.nan_to_num(m.joints)) and back.segments == m.segments


def test_backend_status_names_the_missing_body_models_and_engine(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    """On an empty data folder (nothing downloaded) every missing piece is named."""
    from app.core.config import reset_settings_cache

    monkeypatch.setenv("DANCEVISION_DATA_DIR", str(tmp_path))
    reset_settings_cache()
    try:
        st = {b["id"]: b for b in motion3d_status()}
    finally:
        monkeypatch.undo()
        reset_settings_cache()
    assert set(st) == {"gvhmr", "wham", "mediapipe_heavy_world"}
    for k in ("gvhmr", "wham"):
        assert not st[k]["available"]
        assert any("SMPL" in x for x in st[k]["missing"]) and "smpl" in st[k]["blocker"].lower()
    assert any("isolated GVHMR environment" in x for x in st["gvhmr"]["missing"])
    assert any("vitpose" in x for x in st["gvhmr"]["missing"])


def test_beat_grid_matches_the_studio_count_layout() -> None:
    """Same cases as frontend/src/lib/counts.test.ts: the 3D job labels counts exactly as the Studio does."""
    from app.analysis.precision3d import beat_grid
    from app.schemas.comparison import PracticeData

    audio = [1 + i * 0.5 for i in range(16)] + [9 + i * 0.4 for i in range(16)]
    g = beat_grid(PracticeData(count1_s=1.02, beat_source="audio"), audio, 0, 15.4)
    assert g["count1"] == 1 and abs(g["beats"][8] - 5.0) < 1e-9 and abs(g["beats"][17] - g["beats"][16] - 0.4) < 1e-9
    g = beat_grid(PracticeData(count1_s=2, spacing_marker_s=6.2, beat_source="manual"), None, 0, 20)
    assert g["source"] == "manual" and abs(g["period"] - 0.525) < 1e-9 and abs(g["beats"][8] - (2 + 8 * 0.525)) < 1e-9
    g = beat_grid(PracticeData(count1_s=2.4, spacing_marker_s=6.4, spacing_beats=8, beat_source="manual"), [1, 1.53, 2.06, 2.59], 0, 20)
    assert abs(g["period"] - 0.5) < 1e-9
    assert beat_grid(PracticeData(beat_source="manual"), None, 0, 10)["beats"] == []
    g = beat_grid(PracticeData(), [0.3 + i * 0.5 for i in range(12)], 1.0, 5.0)  # no Count 1 yet: first beat in range
    assert g["count1"] == 1.3 and g["source"] == "audio"


def test_conservative_view_needs_both_estimates_to_agree() -> None:
    from app.analysis.precision3d import _view

    assert _view("side", "three_quarter") == "three_quarter" and _view("side", "side") == "side"
    assert _view("side", "frontal") == "frontal" and _view("three_quarter", "unknown") == "unknown"
    assert _view(None, None) == "unknown" and _view("back", "side") == "back"


def test_flip_test_disagreement_at_a_count_blocks_a_correction_there() -> None:
    """The model turns the torso 40 degrees on the original image but not on the mirrored one at count
    5: the averaged estimate differs from the reference by ~20 degrees, but the model's own
    disagreement there is larger, so no correction is made (the mirrored-copy control failure)."""
    r = run(rotate_shoulders(-40), perf_flip=rotate_shoulders(40), flip_window=(2.0, 2.5))
    assert not [x for x in r["corrections"] if x["metric"] == "torso_turn"], r["corrections"]


def _flip_varying(seq: PoseSequence, amplitude_deg: float) -> Motion3D:
    """A model whose mirrored-image estimate turns the shoulders back and forth (time-varying
    disagreement, which no per-clip baseline can remove)."""
    fk = seq.kp3d.copy()
    for k, tk in enumerate(seq.timestamps):
        rotate_shoulders(amplitude_deg * np.sin(2 * np.pi * tk / 1.0))(fk[k])
    return build_motion3d(seq, flip=(fk, seq.conf3d.copy()))


def test_clip_wide_flip_disagreement_hides_the_metric() -> None:
    ref = build(make())
    perf = _flip_varying(make(), 25)
    grid = list(np.arange(0.0, 5.9, 1 / 15))
    r = compare3d(ref, perf, grid, grid, {"reference": "side", "performance": "side"}, False, BEATS)
    turn = {m["key"]: m for m in r["metrics"]}["torso_turn"]
    assert turn["reliability"] == "hidden" and "mirrored" in turn["why"] and turn["uncertainty"] > 15
    assert r["correction"] is None


def test_a_constant_model_bias_between_estimates_cancels() -> None:
    """One estimate puts a constant 25 degree twist in the shoulders (as MediaPipe did on real clips):
    turns are measured from each estimate's own typical direction, so the bias does not count."""
    r = run(None, perf_flip=rotate_shoulders(25))
    turn = {m["key"]: m for m in r["metrics"]}["torso_turn"]
    assert turn["uncertainty"] is not None and turn["uncertainty"] < 1.0 and r["correction"] is None


def test_without_flip_evidence_only_directions_and_large_differences() -> None:
    ref, perf = build_motion3d(make()), build_motion3d(make(change=deeper_landing))
    grid = list(np.arange(0.0, 5.9, 1 / 15))
    r = compare3d(ref, perf, grid, grid, {"reference": "side", "performance": "side"}, False, BEATS)
    assert all(m["reliability"] != "numeric" for m in r["metrics"])


def test_mirroring_recomputes_the_body_frame() -> None:
    seq = make(change=rotate_shoulders(-30))
    m = build(seq)
    mm = mirror_motion(m)
    k = 65  # t = 2.17 s, inside the turn
    assert np.allclose(mm.torso_yaw[k], -m.torso_yaw[k], atol=1e-3)
    fwd = mm.torso_rot[k][:, 2]
    assert np.allclose(fwd, [-m.torso_rot[k][0, 2], m.torso_rot[k][1, 2], m.torso_rot[k][2, 2]], atol=1e-5)


def test_world_floor_trajectory_round_trips_mirrors_and_gives_travel(tmp_path) -> None:
    m = build(make())
    T = len(m.timestamps)
    m.floor_xz_m = np.stack([np.linspace(0, 0.6, T), np.linspace(0, 0.8, T)], axis=1).astype(np.float32)  # 1.0 m from the start
    m.save(tmp_path / "w.npz")
    back = Motion3D.load(tmp_path / "w.npz")
    assert np.allclose(back.floor_xz_m, m.floor_xz_m)
    assert np.allclose(mirror_motion(m).floor_xz_m[:, 0], -m.floor_xz_m[:, 0])
    grid = list(np.arange(0.0, 5.9, 1 / 15))
    r = compare3d(back, back, grid, grid, {"reference": "side", "performance": "side"}, False, BEATS)
    assert abs(r["floor"]["reference_travel_m"] - 1.0) < 0.02 and "world trajectory" in r["floor"]["note"]


def test_engine_result_files_keep_the_mediapipe_name() -> None:
    from app.analysis.precision3d import ENGINES, result_file

    assert result_file("mediapipe") == "precision3d.json" and result_file("gvhmr") == "precision3d_gvhmr.json"
    assert set(ENGINES) == {"mediapipe", "gvhmr"}
