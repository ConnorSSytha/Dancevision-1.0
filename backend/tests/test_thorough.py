"""Thorough Analysis: configuration/cache key, tracker options, and real inference (every frame,
recovery, identity) on the Hiplet clip."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app.core.config import POSE_PIPELINE_VERSION
from app.schemas.analysis import AnalysisCreate
from app.schemas.settings import UserPreferences
from app.vision import analysis_service
from app.vision.analysis_service import cache_key, effective_config
from app.vision.pose.mediapipe_backend import MediaPipePoseBackend, MPPose
from app.vision.pose.tracking import SingleDancerTracker
from app.vision.sam2_guide import GuideResult, MaskSample, guide_boxes
from app.vision.thorough import DEFAULT_RECOVERY
from tests.conftest import require_model, require_sample, wait_for_job
from tests.test_videos_api import _ready_video

DANCER_2 = [867.0, 559.0, 966.0, 822.0]
DANCER_3 = [1066.0, 525.0, 1216.0, 820.0]


def _video(fps: float = 30.0, frames: int = 300, selection: dict | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        sha256="ab" * 32, fps=fps, frame_count=frames, width=576, height=1024, duration_s=frames / fps,
        trim_start_s=None, trim_end_s=None, dancer_selection=selection,
    )  # fmt: skip


def _legacy_key(video: SimpleNamespace, cfg: dict) -> str:
    """The cache key exactly as computed before Thorough Analysis existed."""
    sel = cfg.get("dancer_selection")
    key = {
        "video_sha256": video.sha256,
        "working": [video.fps, video.frame_count, video.width, video.height],
        "segment": [round(v, 4) for v in cfg["segment"]],
        "backend": cfg["backend"],
        "variant": cfg["variant"],
        "recon3d": cfg["recon3d"],
        "processing_fps": cfg["processing_fps"],
        "selection": None if not sel else {"t": round(float(sel["time_s"]), 3), "box": [round(float(v), 1) for v in (sel.get("box") or [])]},
        "pipeline": POSE_PIPELINE_VERSION,
    }
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()


def test_standard_config_and_cache_key_are_unchanged() -> None:
    video = _video(selection={"time_s": 1.0, "method": "box", "box": [1, 2, 3, 4]})
    for body in (AnalysisCreate(), AnalysisCreate(mode="standard")):
        cfg = effective_config(video, body, UserPreferences())  # type: ignore[arg-type]
        assert "mode" not in cfg and "recovery" not in cfg
        assert cache_key(video, cfg) == _legacy_key(video, cfg)  # type: ignore[arg-type]


def test_thorough_config_processes_every_frame_and_extends_the_key() -> None:
    video = _video(fps=60.0, frames=600)
    std = effective_config(video, AnalysisCreate(), UserPreferences())  # type: ignore[arg-type]
    thr = effective_config(video, AnalysisCreate(mode="thorough"), UserPreferences())  # type: ignore[arg-type]
    assert std["processing_fps"] == 30.0  # standard samples a 60 fps video at 30 fps
    assert thr["processing_fps"] is None and thr["mode"] == "thorough"
    assert std["variant"] == "full" and thr["variant"] == "heavy"
    rec = thr["recovery"]
    assert {k: v for k, v in rec.items() if k not in ("guide", "guide_reason")} == {k: v for k, v in DEFAULT_RECOVERY.items() if k != "guide"}
    # No dancer box here, so SAM 2 cannot follow the dancer: the method and the reason are recorded.
    assert rec["guide"] == "tracker" and rec["guide_reason"]
    assert cache_key(video, thr) != cache_key(video, std)  # type: ignore[arg-type]
    changed = dict(thr, recovery=dict(thr["recovery"], running_mode="VIDEO"))
    assert cache_key(video, changed) != cache_key(video, thr)  # type: ignore[arg-type]


def test_thorough_default_ignores_standard_preference_and_keys_the_effective_model() -> None:
    video = _video()
    prefs = UserPreferences(mediapipe_variant="lite")
    default = effective_config(video, AnalysisCreate(mode="thorough"), prefs)  # type: ignore[arg-type]
    full = effective_config(video, AnalysisCreate(mode="thorough", variant="full"), prefs)  # type: ignore[arg-type]
    explicit_heavy = effective_config(video, AnalysisCreate(mode="thorough", variant="heavy"), prefs)  # type: ignore[arg-type]
    assert default["variant"] == "heavy" and full["variant"] == "full"
    assert cache_key(video, default) == cache_key(video, explicit_heavy)  # type: ignore[arg-type]
    assert cache_key(video, default) != cache_key(video, full)  # type: ignore[arg-type]


def test_missing_heavy_reports_the_standard_option_before_queueing(client, synthetic_video, monkeypatch) -> None:
    project = client.post("/api/projects", json={"name": "Missing Heavy"}).json()
    pid = project["id"]
    ref = _ready_video(client, pid, synthetic_video)
    perf = _ready_video(client, pid, synthetic_video, role="performance")
    monkeypatch.setattr(MediaPipePoseBackend, "check_installed", lambda self: (True, None))
    monkeypatch.setattr(MediaPipePoseBackend, "check_weights", lambda self, variant: (False, "Heavy weights missing."))
    response = client.post(f"/api/projects/{pid}/comparisons", json={
        "reference_video_id": ref["id"], "performance_video_id": perf["id"], "analysis": {"mode": "thorough"},
    })
    assert response.status_code == 503
    error = response.json()["error"]
    assert error["code"] == "model_unavailable"
    assert error["details"]["fallback_mode"] == "standard"
    assert "Heavy weights missing" in error["hint"] and "Standard Analysis" in error["hint"]
    assert not client.get(f"/api/videos/{ref['id']}/analyses").json()
    assert not client.get(f"/api/videos/{perf['id']}/analyses").json()


def test_media_pipe_can_pin_the_requested_model_when_another_variant_is_loaded(monkeypatch) -> None:
    backend = MediaPipePoseBackend()
    monkeypatch.setattr(backend, "_path", lambda variant: Path(variant))
    monkeypatch.setattr(backend, "check_installed", lambda: (True, None))
    monkeypatch.setattr(backend, "check_weights", lambda variant: (True, None))
    runs = []

    def landmarker(path, num_poses):
        def detect(_image):
            runs.append(path.name)
            return SimpleNamespace(pose_landmarks=[])
        return SimpleNamespace(detect=detect, close=lambda: None)

    monkeypatch.setattr(backend, "_create", landmarker)
    backend.ensure_loaded("full", "cpu")
    image = np.zeros((16, 16, 3), np.uint8)
    backend.detect(image, variant="heavy")
    backend.detect(image)
    backend.detect_with("heavy", image)
    backend.detect(image, variant="heavy")
    backend.unload()
    assert runs == ["heavy", "full", "heavy", "heavy"]


@pytest.mark.parametrize("flag", [None, "position", "size"])
def test_sam2_guide_keeps_lost_and_flagged_samples_as_gaps(flag: str | None) -> None:
    def sample(x: float, flag: str | None = None) -> MaskSample:
        box = np.array([x, 0, x + 10, 20], dtype=np.float32)
        return MaskSample(box, 200.0, np.array([x + 5, 10]), 1.0, np.ones((5, 5), dtype=bool), flag=flag)

    result = GuideResult(stride=2, samples={0: sample(0), 2: sample(2, flag) if flag else None,
                                           4: sample(4), 6: sample(6)})
    boxes = guide_boxes(result, T=7, max_gap=2 * result.stride)
    np.testing.assert_array_equal(boxes[0], [0, 0, 10, 20])
    assert boxes[1:4] == [None, None, None]
    np.testing.assert_array_equal(boxes[5], [5, 0, 15, 20])


def test_sam2_guide_version_only_invalidates_guided_results(monkeypatch: pytest.MonkeyPatch) -> None:
    video = _video(selection={"time_s": 1.0, "method": "box", "box": [1, 2, 3, 4]})
    monkeypatch.setattr(analysis_service, "sam2_status", lambda: (True, None))
    guided = effective_config(video, AnalysisCreate(mode="thorough"), UserPreferences())  # type: ignore[arg-type]
    tracked = dict(guided, recovery=dict(guided["recovery"], guide="tracker"))
    before = cache_key(video, guided), cache_key(video, tracked)  # type: ignore[arg-type]
    monkeypatch.setattr(analysis_service, "SAM2_GUIDE_VERSION", analysis_service.SAM2_GUIDE_VERSION + 1)
    assert cache_key(video, guided) != before[0]  # type: ignore[arg-type]
    assert cache_key(video, tracked) == before[1]  # type: ignore[arg-type]


def test_joint_recovery_cache_distinguishes_the_legacy_guided_analysis(monkeypatch: pytest.MonkeyPatch) -> None:
    video = _video(selection={"time_s": 1.0, "method": "box", "box": [1, 2, 3, 4]})
    monkeypatch.setattr(analysis_service, "sam2_status", lambda: (True, None))
    guided = effective_config(video, AnalysisCreate(mode="thorough"), UserPreferences())  # type: ignore[arg-type]
    legacy = {**guided, "recovery": dict(guided["recovery"])}
    assert legacy["recovery"].pop("joint_recovery_version") == 1
    assert cache_key(video, guided) != cache_key(video, legacy)  # type: ignore[arg-type]


def _pose(legs_visibility: float) -> MPPose:
    img = np.zeros((33, 5), np.float32)
    img[:, 3] = 0.95
    # Head/torso around y 100..300, legs down to y 600; x 100..200.
    img[:, 0] = np.linspace(100, 200, 33)
    img[:, 1] = np.linspace(100, 300, 33)
    img[25:33, 1] = np.linspace(400, 600, 8)
    img[25:33, 3] = legs_visibility
    return MPPose(image=img, world=None)


def test_thorough_track_box_keeps_hidden_legs_and_the_keep_region_has_room_for_them() -> None:
    hidden = _pose(legs_visibility=0.1)
    std = SingleDancerTracker(frame_w=576, frame_h=1024)
    thr = SingleDancerTracker(frame_w=576, frame_h=1024, box_min_visibility=0.0, keep_margin_y=0.3)
    std.update([hidden])
    thr.update([hidden])
    assert std.box is not None and thr.box is not None
    assert std.box[3] < 350  # standard: the box collapses to the visible upper body
    assert thr.box[3] > 590  # thorough: the whole skeleton, hidden legs included
    assert thr.keep_region()[3] >= thr.box[3]


def test_look_bank_recognises_a_stored_look() -> None:
    a = np.zeros(64, np.float32)
    a[0] = 1.0
    b = np.zeros(64, np.float32)
    b[10] = 1.0
    tr = SingleDancerTracker(frame_w=10, frame_h=10, appearance=a, bank_size=4)
    assert tr.look_distance(b) > 0.9  # a different look ...
    tr.appearance_bank.append(b)
    assert tr.look_distance(b) < 1e-6  # ... is recognised once it is in the bank


# ------------------------------------------------------------------------------- real inference
@pytest.fixture(scope="module")
def hiplet_clip(sample_videos, tmp_path_factory) -> Path:
    require_model()
    src = require_sample(sample_videos, "hiplet")
    out = tmp_path_factory.mktemp("clip") / "hiplet_0_6.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-t", "6.5", "-c:v", "libx264", "-preset",
                    "veryfast", "-crf", "20", "-c:a", "aac", str(out)], check=True)  # fmt: skip
    return out


def _ready(client, path: Path) -> dict:
    p = client.post("/api/projects", json={"name": "thorough"}).json()
    with open(path, "rb") as f:
        v = client.post(f"/api/projects/{p['id']}/videos", files={"file": (path.name, f)}, data={"role": "reference"}).json()
    assert wait_for_job(client, v["ingest_job_id"], 120)["status"] == "completed"
    return client.get(f"/api/videos/{v['id']}").json()


def _analyze(client, video: dict, box: list[float] | None, mode: str, start: float, end: float) -> dict:
    body: dict = {"trim_start_s": start, "trim_end_s": end}
    if box:
        body["dancer_selection"] = {"time_s": 1.0, "method": "box", "box": box}
    assert client.patch(f"/api/videos/{video['id']}", json=body).status_code == 200
    r = client.post(f"/api/videos/{video['id']}/analyses", json={"mode": mode})
    assert r.status_code == 201, r.text
    job = wait_for_job(client, r.json()["job_id"], 600)
    assert job["status"] == "completed", job
    return client.get(f"/api/analyses/{r.json()['id']}").json()


def _iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix
    return ix / u if u > 0 else 0.0


@pytest.mark.slow
@pytest.mark.models
def test_thorough_keeps_identity_through_a_crossing_and_reports_recovery(client, hiplet_clip) -> None:
    """Dancer 3 crosses in front of dancer 2 from ~3.3 s. Thorough tracks of both must never be on
    the same person, the recovery stage must report what it did, and coverage must not drop."""
    video = _ready(client, hiplet_clip)
    require_model("mediapipe_pose_heavy")
    std2 = _analyze(client, video, DANCER_2, "standard", 0.5, 5.5)
    a2 = _analyze(client, video, DANCER_2, "thorough", 0.5, 5.5)
    a3 = _analyze(client, video, DANCER_3, "thorough", 0.5, 5.5)
    assert a2["config"]["mode"] == "thorough" and a2["config"]["recovery"]["version"] >= 1
    rec = a2["quality"]["recovery"]
    assert rec and rec["frames_analyzed"] == a2["frames_processed"] and rec["frames_retried"] <= rec["weak_frames"]
    p2 = client.get(f"/api/analyses/{a2['id']}/poses").json()
    p3 = client.get(f"/api/analyses/{a3['id']}/poses").json()
    both = [(b2, b3) for b2, b3 in zip(p2["bbox"], p3["bbox"], strict=True) if b2 and b3]
    assert len(both) > 40
    worst = max(_iou(b2, b3) for b2, b3 in both)
    assert worst < 0.5, f"identity swap: the two thorough tracks overlapped with IoU {worst:.2f}"
    # Behind a crossing dancer, Thorough re-acquires only when the torso continues the dancer's track,
    # so it may keep a few more frames unresolved than the standard mode — never a swap.
    assert a2["quality"]["detection_rate"] >= std2["quality"]["detection_rate"] - 0.05
    # Recovered frames are flagged in the artefact (raw 'recovered'), never interpolated.
    from app.vision.pose.sequence import PoseSequence

    seq = PoseSequence.load(_pose_path(a2))
    assert "recovered" in seq.raw and seq.raw["recovered"].shape == (seq.n_frames,)


def _pose_path(analysis: dict) -> Path:
    from app.core.config import get_settings

    return get_settings().analysis_dir(analysis["project_id"], analysis["id"]) / "pose.npz"


@pytest.mark.slow
@pytest.mark.models
def test_thorough_analyses_every_frame_above_30_fps(client, hiplet_clip, tmp_path) -> None:
    require_model("mediapipe_pose_heavy")
    clip60 = tmp_path / "hiplet_60fps.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "0.5", "-i", str(hiplet_clip), "-t", "2.0", "-vf", "fps=60",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-an", str(clip60)], check=True)  # fmt: skip
    video = _ready(client, clip60)
    assert abs(video["fps"] - 60) < 0.5
    std = _analyze(client, video, None, "standard", 0.0, 1.0)
    thr = _analyze(client, video, None, "thorough", 0.0, 1.0)
    assert std["config"]["processing_fps"] == 30.0 and thr["config"]["processing_fps"] is None
    assert thr["frames_processed"] >= 2 * std["frames_processed"] - 2  # every 60 fps frame


@pytest.mark.slow
@pytest.mark.models
def test_thorough_comparison_uses_heavy_at_both_native_rates(client, hiplet_clip, tmp_path) -> None:
    require_model("mediapipe_pose_heavy")
    pid = client.post("/api/projects", json={"name": "Thorough native rates"}).json()["id"]
    videos = []
    for rate, role in ((60, "reference"), (24, "performance")):
        clip = tmp_path / f"{role}.mp4"
        subprocess.run([
            "ffmpeg", "-v", "error", "-ss", "0.55", "-i", str(hiplet_clip), "-t", "1.5",
            "-vf", f"crop=420:480:1120:420,fps={rate}", "-c:v", "libx264", "-preset", "veryfast",
            "-an", str(clip),
        ], check=True)
        videos.append(_ready_video(client, pid, clip, role=role))
    response = client.post(f"/api/projects/{pid}/comparisons", json={
        "reference_video_id": videos[0]["id"], "performance_video_id": videos[1]["id"],
        "analysis": {"mode": "thorough", "processing_fps": 12}, "options": {"sync_offset_s": 0, "mirror": "off"},
    })
    assert response.status_code == 201, response.text
    job = wait_for_job(client, response.json()["job_id"], 600)
    assert job["status"] == "completed", job
    comparison = client.get(f"/api/comparisons/{response.json()['id']}").json()
    for video, side, rate in zip(videos, ("reference", "performance"), (60, 24), strict=True):
        assert video["fps"] == rate
        aid = comparison[f"{side}_analysis_id"]
        analysis = client.get(f"/api/analyses/{aid}").json()
        assert analysis["model_name"] == "MediaPipe pose_landmarker_heavy" and analysis["device"] == "cpu"
        assert analysis["config"]["processing_fps"] is None
        assert analysis["quality"]["recovery"]["heavy_retries"] == 0
        poses = client.get(f"/api/analyses/{aid}/poses").json()
        assert poses["frame_indices"] == list(range(video["frame_count"]))


@pytest.mark.models
def test_video_mode_sessions_require_increasing_timestamps() -> None:
    require_model()
    from app.vision.pose.mediapipe_backend import MediaPipePoseBackend
    from app.vision.registry import get_registry

    backend = get_registry().get("mediapipe_pose")
    assert isinstance(backend, MediaPipePoseBackend)
    backend.ensure_loaded("full", "cpu")
    session = backend.video_session(1)
    try:
        img = np.full((256, 256, 3), 127, np.uint8)
        assert session.detect(img, 0) == []
        assert session.detect(img, 33) == []
        with pytest.raises(ValueError, match="increasing"):
            session.detect(img, 33)
    finally:
        session.close()
