"""SAM 3 tracker integration without SAM 3 inference (it needs Linux + an NVIDIA GPU and the gated
checkpoint): availability reporting, the worker's use of the upstream tracker API (with a stand-in
predictor), the app-side subprocess runner (with a fake worker), the SAM 3 -> SAM 2.1 fallback with
MediaPipe Heavy, and the request configuration / cache key. Fixture-based: no real SAM 3 output."""

from __future__ import annotations

import importlib.util
import json
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app.core.errors import AppError, JobCancelledError, ValidationError
from app.schemas.analysis import AnalysisCreate, RecoverySummary
from app.schemas.settings import UserPreferences
from app.services.frames import FrameSpec
from app.vision import analysis_service, sam3_engine, thorough
from app.vision.analysis_service import cache_key, effective_config, fell_back_from_sam3
from app.vision.identity_gate import GATE_VERSION
from app.vision.pose.mediapipe_backend import MPPose
from app.vision.pose.sequence import FRAME_AMBIGUOUS, FRAME_TRACKED
from app.vision.sam2_guide import MASK_DOWNSCALE, GuideResult, MaskSample

WORKER = Path(__file__).resolve().parents[1] / "engines" / "sam3" / "worker.py"


def _worker_module():
    spec = importlib.util.spec_from_file_location("sam3_worker_under_test", WORKER)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ----------------------------------------------------------------------------- availability
@pytest.fixture
def sam3_dirs(data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """SAM 3 paths inside the test folder only: data_dir/models links to the real model folder, which
    a test must never write into."""
    root = tmp_path / "engine"
    paths = {**sam3_engine.sam3_paths(), "root": root, "python": root / ".venv" / "bin" / "python",
             "checkout": root / "sam3", "runtime": root / "runtime.json", "checkpoint": tmp_path / "ckpt" / "sam3.pt"}  # fmt: skip
    monkeypatch.setattr(sam3_engine, "sam3_paths", lambda: dict(paths))
    return paths


def test_status_on_this_computer_names_every_missing_piece(sam3_dirs) -> None:
    st = sam3_engine.sam3_status()
    assert st["available"] is False and st["checks"]["environment"] is False and st["checks"]["checkpoint"] is False
    assert any("make sam3-setup" in m for m in st["missing"]) and any("facebook/sam3" in m for m in st["missing"])
    if sys.platform == "darwin":
        assert "CUDA" in st["missing"][0] and "this Mac" in st["missing"][0]
    assert "SAM 2.1 stays the default" in st["hint"] and st["pin"]["commit"] == sam3_engine.SAM3_COMMIT


def test_status_is_available_only_with_a_probed_cuda_runtime_and_a_verified_checkpoint(sam3_dirs, monkeypatch) -> None:
    p = sam3_dirs
    p["python"].parent.mkdir(parents=True)
    p["python"].write_text("#!/bin/sh\n")
    p["checkpoint"].parent.mkdir(parents=True)
    p["checkpoint"].write_bytes(b"0123456789")
    monkeypatch.setattr(sam3_engine, "SAM3_CHECKPOINT_BYTES", 10)
    st = p["checkpoint"].stat()
    runtime = {"commit": sam3_engine.SAM3_COMMIT, "cuda_available": True, "gpu": "NVIDIA L4",
               "checkpoint": {"sha256": sam3_engine.SAM3_CHECKPOINT_SHA256, "size": st.st_size, "mtime": st.st_mtime}}  # fmt: skip
    p["runtime"].write_text(json.dumps(runtime))
    assert sam3_engine.sam3_status()["available"] is True
    p["runtime"].write_text(json.dumps({**runtime, "cuda_available": False}))
    assert "CUDA GPU visible" in sam3_engine.sam3_status()["reason"]
    p["runtime"].write_text(json.dumps({**runtime, "commit": "0" * 40}))
    assert "pinned commit" in sam3_engine.sam3_status()["reason"]
    p["runtime"].write_text(json.dumps({**runtime, "checkpoint": {**runtime["checkpoint"], "sha256": "f" * 64}}))
    assert "verified checkpoint" in sam3_engine.sam3_status()["reason"]


def test_system_page_reports_both_trackers(client, sam3_dirs) -> None:
    backends = {b["id"]: b for b in client.get("/api/system/status").json()["backends"]}
    sam3 = backends["sam3"]
    assert sam3["kind"] == "segmentation" and sam3["available"] is False
    assert "make sam3-setup" in sam3["unavailable_reason"] and sam3["candidate_devices"] == ["cuda"]
    assert backends["sam2"]["name"].startswith("Meta SAM 2.1")


# ----------------------------------------------------------------------------- worker (upstream API)
class FakeTracker:
    """Stand-in with the upstream Sam3TrackerPredictor signatures (sam3_tracking_predictor.py at the
    pinned commit): numpy instead of CUDA tensors, a fixed square mask, a lost frame."""

    def __init__(self, n: int, lost: int) -> None:
        self.n, self.lost, self.calls = n, lost, []

    def init_state(self, video_path=None, offload_video_to_cpu=False, **_):
        self.calls.append(("init_state", video_path, offload_video_to_cpu))
        return {"num_frames": self.n}

    def add_new_points_or_box(self, inference_state, frame_idx, obj_id, points=None, labels=None, clear_old_points=True,
                              rel_coordinates=True, use_prev_mem_frame=False, normalize_coords=True, box=None):  # fmt: skip
        self.calls.append(("box", frame_idx, obj_id, np.asarray(box, np.float64).round(3).tolist()))

    def propagate_in_video(self, inference_state, start_frame_idx, max_frame_num_to_track, reverse, tqdm_disable=False,
                           obj_ids=None, run_mem_encoder=True, propagate_preflight=False):  # fmt: skip
        self.calls.append(("propagate", start_frame_idx, reverse, propagate_preflight))
        order = range(start_frame_idx, -1, -1) if reverse else range(start_frame_idx, self.n)
        for f in order:
            mask = np.full((1, 1, 40, 60), -5.0)
            if f != self.lost:
                mask[..., 8:32, 20 + f : 40 + f] = 5.0
            yield f, [1], None, mask, np.array([[-3.0 if f == self.lost else 4.0]])


def test_worker_drives_the_upstream_tracker_forward_then_backward(tmp_path: Path) -> None:
    w = _worker_module()
    job = {"format": w.JOB_FORMAT, "frames_dir": str(tmp_path), "plan_indices": [0, 6, 12, 18, 24], "anchor": 2,
           "box": [20.0, 8.0, 50.0, 32.0], "width": 60, "height": 40, "mask_downscale": 4}  # fmt: skip
    fake = FakeTracker(5, lost=4)
    masks = w.track(fake, job)
    assert fake.calls[0] == ("init_state", str(tmp_path), True)
    assert fake.calls[1] == ("box", 2, 1, [[0.333, 0.2, 0.833, 0.8]])  # relative x1, y1, x2, y2
    assert fake.calls[2:] == [("propagate", 2, False, True), ("propagate", 2, True, True)]
    assert sorted(masks) == [0, 1, 2, 3, 4] and masks[4][1] < 0 < masks[0][1]
    out = tmp_path / "out.npz"
    w.write_result(out, job, masks, {"engine": "sam3"})
    with np.load(out) as z:
        assert z["plan_index"].tolist() == [0, 6, 12, 18, 24]
        assert z["present"].tolist() == [True, True, True, True, False]
        assert z["box"][1].tolist() == [21.0, 8.0, 41.0, 32.0] and z["mask"].shape == (5, 10, 15)
        assert json.loads(bytes(z["manifest_json"]).decode()) == {"engine": "sam3"}


def test_worker_refuses_a_device_other_than_cuda(tmp_path: Path, capsys) -> None:
    pytest.importorskip("torch")
    w = _worker_module()
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"format": w.JOB_FORMAT, "frames_dir": str(tmp_path), "plan_indices": [0], "anchor": 0,
                               "box": [0, 0, 4, 4], "width": 8, "height": 8}))  # fmt: skip
    code = w.main(["--job", str(job), "--out", str(tmp_path / "o.npz"), "--sam3-root", str(tmp_path),
                   "--checkpoint", str(tmp_path / "x.pt"), "--device", "mps"])  # fmt: skip
    assert code == w.EXIT_UNSUPPORTED
    assert "needs CUDA" in [json.loads(line) for line in capsys.readouterr().out.splitlines()][-1]["error"]


# ----------------------------------------------------------------------------- app-side runner
FAKE_WORKER = textwrap.dedent(
    """
    import json, sys
    import numpy as np
    args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
    job = json.load(open(args["--job"]))
    n = len(job["plan_indices"])
    if job["box"][0] < 0:
        print(json.dumps({"error": "No CUDA GPU is visible to PyTorch in the SAM 3 environment.", "hint": "Check nvidia-smi."}), flush=True)
        sys.exit(3)
    h, w, s = job["height"], job["width"], job["mask_downscale"]
    small = np.zeros((n, -(-h // s), -(-w // s)), bool)
    small[:, 2:8, 2:6] = True
    present = np.ones(n, bool)
    present[1] = False
    print(json.dumps({"stage": "Tracking the dancer with SAM 3", "fraction": 0.5}), flush=True)
    man = {"engine": "sam3", "upstream": {"commit": job["expected"]["commit"], "package_version": "0.1.0"},
           "checkpoint": {"sha256": job["expected"]["checkpoint_sha256"]},
           "runtime": {"device": "cuda (Fake GPU)", "torch": "2.10.0", "cuda": "12.8", "dtype": "bfloat16"},
           "frames_seen": sorted(__import__("os").listdir(job["frames_dir"]))}
    np.savez(args["--out"], plan_index=np.array(job["plan_indices"]), present=present, score=np.where(present, 3.0, -2.0),
             box=np.tile(np.array([8.0, 8.0, 24.0, 32.0], np.float32), (n, 1)), area=np.full(n, 300.0),
             centroid=np.tile(np.array([16.0, 20.0], np.float32), (n, 1)), mask=small,
             manifest_json=np.frombuffer(json.dumps(man).encode(), np.uint8))
    print(json.dumps({"done": True}), flush=True)
    """
)


class Frames:
    def __init__(self) -> None:
        self.read: list[int] = []

    def iter_frames(self, specs):
        for spec in specs:
            self.read.append(spec.index)
            yield spec, np.full((40, 32, 3), 90, np.uint8)


@pytest.fixture
def fake_sam3(data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    worker = tmp_path / "fake_worker.py"
    worker.write_text(FAKE_WORKER)
    real = sam3_engine.sam3_paths

    def paths():
        return {**real(), "python": Path(sys.executable), "worker": worker}

    monkeypatch.setattr(sam3_engine, "sam3_paths", paths)
    monkeypatch.setattr(sam3_engine, "sam3_status", lambda: {"available": True, "reason": None, "hint": None})
    paths()["root"].mkdir(parents=True, exist_ok=True)
    return worker


def test_follow_dancer_sam3_returns_a_guide_from_the_worker(fake_sam3, data_dir: Path) -> None:
    specs = [FrameSpec(i, i / 30) for i in range(31)]
    reader, stages = Frames(), []
    res = sam3_engine.follow_dancer_sam3(reader, specs, 12, [8, 8, 24, 32], 30.0, 32, 40, lambda: None,
                                         lambda f, stage: stages.append(stage))  # fmt: skip
    assert res.engine == "sam3" and res.stride == 6 and res.device == "cuda (Fake GPU)"
    assert sorted(res.samples) == [0, 6, 12, 18, 24, 30] == reader.read
    assert res.samples[6] is None and res.flags[0]["kind"] == "lost" and "SAM 3" in res.flags[0]["detail"]
    assert res.samples[12].mask.shape == (10, 8)  # type: ignore[union-attr]
    assert res.meta["frames_seen"] == [f"{i:05d}.jpg" for i in range(6)]
    assert "Preparing frames for SAM 3" in stages and "Tracking the dancer with SAM 3" in stages
    assert sam3_engine.runtime_record(res)["commit"] == sam3_engine.SAM3_COMMIT
    assert not list((data_dir / "tmp" / "sam3").iterdir())  # the JPEG copies are removed


def test_worker_errors_become_actionable_app_errors(fake_sam3) -> None:
    specs = [FrameSpec(i, i / 30) for i in range(7)]
    with pytest.raises(AppError, match="No CUDA GPU") as e:
        sam3_engine.follow_dancer_sam3(Frames(), specs, 0, [-1, 0, 10, 10], 30.0, 32, 40, lambda: None, lambda *_: None)
    assert e.value.hint == "Check nvidia-smi."


def test_cancelling_stops_the_sam3_worker(fake_sam3) -> None:
    def cancel():
        raise JobCancelledError()

    with pytest.raises(JobCancelledError):
        sam3_engine.follow_dancer_sam3(Frames(), [FrameSpec(i, i / 30) for i in range(7)], 0, [8, 8, 24, 32], 30.0, 32, 40,
                                       cancel, lambda *_: None)  # fmt: skip


def test_unavailable_sam3_raises_its_reason(sam3_dirs) -> None:
    with pytest.raises(sam3_engine.Sam3Unavailable, match="SAM 3 is not available") as e:
        sam3_engine.follow_dancer_sam3(Frames(), [FrameSpec(0, 0.0)], 0, [0, 0, 4, 4], 30.0, 32, 40, lambda: None, lambda *_: None)
    assert "make sam3-setup" in (e.value.hint or "")


# ----------------------------------------------------------------------------- fallback in a Thorough run
def _pose(dx: float = 0.0) -> MPPose:
    img = np.tile(np.array([0, 0, 0, 0.95, 0.95], np.float32), (33, 1))
    img[:, 0] = np.linspace(150, 250, 33) + dx
    img[:, 1] = np.linspace(80, 340, 33)
    img[[11, 12, 23, 24], :2] = [[170, 120], [230, 120], [175, 220], [225, 220]]
    img[[25, 26, 27, 28], :2] = [[175, 280], [225, 280], [175, 335], [225, 335]]
    return MPPose(image=img, world=img.copy())


def test_a_sam3_request_falls_back_to_sam2_keeps_heavy_and_gates_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    """SAM 3 cannot run -> SAM 2.1 masks guide, Heavy runs every pose, and the gate keeps frames where
    the mask shows somebody else (B, 1.0-2.0 s) as identity gaps without running MediaPipe there."""
    n, stride = 61, 6
    looks = {"A": (200, 40, 40), "B": (40, 180, 60)}
    who = {k: ("B" if 30 <= k <= 48 else "A") for k in range(n)}

    def rgb_of(k: int) -> np.ndarray:
        rgb = np.full((400, 400, 3), 120, np.uint8)
        rgb[40:380, 120:280] = looks[who[k]]
        return rgb

    full = np.zeros((400, 400), bool)
    full[40:380, 120:280] = True
    ys, xs = np.nonzero(full)
    sample = lambda: MaskSample(np.array([120, 40, 280, 380], np.float32), float(len(xs)),  # noqa: E731
                                np.array([xs.mean(), ys.mean()], np.float32), 3.0, full[::MASK_DOWNSCALE, ::MASK_DOWNSCALE].copy())  # fmt: skip
    sam2 = GuideResult(samples={k: sample() for k in range(0, n, stride)}, stride=stride, device="mps")

    def no_sam3(*_a, **_k):
        raise sam3_engine.Sam3Unavailable("SAM 3 is not available on this computer: needs an NVIDIA GPU with CUDA 12.6+.")

    monkeypatch.setattr(thorough, "follow_dancer_sam3", no_sam3)
    monkeypatch.setattr(thorough, "follow_dancer", lambda *_a, **_k: sam2)
    calls: list[tuple[int, str]] = []
    warnings: list[str] = []

    class Reader:
        index = 0

        def iter_frames(self, specs):
            for spec in specs:
                self.index = spec.index
                yield spec, rgb_of(spec.index)

    reader = Reader()

    class Backend:
        def run_with_oom_fallback(self, func, **_):
            return func()

        def detect(self, pic, num_poses, *, variant=None):
            calls.append((reader.index, variant))
            return [_pose()]

        def has_variant(self, variant):
            return True

        def detect_with(self, model, pic, num_poses):
            raise AssertionError("Heavy already runs every pose; no extra Heavy retry")

    ctx = SimpleNamespace(check_cancelled=lambda: None, progress=lambda *_: None, warn=warnings.append)
    cfg = analysis_service.thorough_recovery(True, "sam3")
    result = thorough.track_thorough(
        ctx, Backend(), reader, [FrameSpec(i, i / 30) for i in range(n)], {"time_s": 0.0, "box": [120, 40, 280, 380]},
        400, 400, "heavy", cfg, lambda *_a, **_k: None, n,
    )  # fmt: skip
    s = result.summary
    assert s["tracker_requested"] == "sam3" and s["guide_used"] == "sam2"
    assert s["tracker_fallback_reason"].startswith("SAM 3 did not run — SAM 3 is not available")
    assert warnings == [s["tracker_fallback_reason"]]
    assert s["pose_model"] == "MediaPipe pose_landmarker_heavy" and {v for _k, v in calls} == {"heavy"}
    assert s["tracker_runtime"]["engine"] == "sam2" and s["heavy_retries"] == 0
    gate = s["identity_gate"]
    assert gate["unverified_samples"] == 4 and gate["reacquisitions"][0]["verified_s"] == pytest.approx(54 / 30, abs=1e-3)
    held = [k for k in range(n) if result.status[k] == FRAME_AMBIGUOUS]
    # Frames within half a sample interval of a verified sample keep its box (25-26, 52-53).
    assert held == list(range(27, 52)) and not {k for k, _v in calls} & set(held) and gate["held_frames"] == 4
    assert (result.status[:27] == FRAME_TRACKED).all() and (result.status[52:] == FRAME_TRACKED).all()
    gap = s["unresolved_gaps"][0]
    assert gap["reason"] == "ambiguous" and "Fix tracking here" in gap["detail"]
    RecoverySummary.model_validate(s)  # the stored summary matches the API schema


def test_when_sam2_also_fails_the_reason_names_the_tracker_that_ran(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_a, **_k):
        raise RuntimeError("weights missing")

    monkeypatch.setattr(thorough, "follow_dancer_sam3", lambda *_a, **_k: (_ for _ in ()).throw(sam3_engine.Sam3Unavailable("SAM 3 is not available.")))
    monkeypatch.setattr(thorough, "follow_dancer", fail)

    class Reader:
        def iter_frames(self, specs):
            for spec in specs:
                yield spec, np.full((400, 400, 3), 120, np.uint8)

    class Backend:
        def run_with_oom_fallback(self, func, **_):
            return func()

        def detect(self, pic, num_poses, *, variant=None):
            return []

        def has_variant(self, variant):
            return True

    warnings: list[str] = []
    ctx = SimpleNamespace(check_cancelled=lambda: None, progress=lambda *_: None, warn=warnings.append)
    result = thorough.track_thorough(
        ctx, Backend(), Reader(), [FrameSpec(i, i / 30) for i in range(8)], {"time_s": 0.0, "box": [120, 40, 280, 380]},
        400, 400, "heavy", analysis_service.thorough_recovery(True, "sam3"), lambda *_a, **_k: None, 8,
    )  # fmt: skip
    s = result.summary
    assert s["guide_used"] == "tracker" and s["identity_gate"] is None
    assert "could not run either" in s["tracker_fallback_reason"] and "SAM 2.1 followed" not in s["tracker_fallback_reason"]
    assert s["guide_reason"].startswith("SAM 2 could not run") and len(warnings) == 2


# ----------------------------------------------------------------------------- request configuration
def _video(selection: dict | None = None) -> SimpleNamespace:
    return SimpleNamespace(sha256="cd" * 32, fps=30.0, frame_count=300, width=576, height=1024, duration_s=10.0,
                           trim_start_s=None, trim_end_s=None, dancer_selection=selection)  # fmt: skip


BOXED = {"time_s": 1.0, "method": "box", "box": [10, 20, 200, 600]}


def test_default_tracker_keeps_the_sam2_configuration_and_cache_key(monkeypatch) -> None:
    monkeypatch.setattr(analysis_service, "sam2_status", lambda: (True, None))
    video = _video(BOXED)
    default = effective_config(video, AnalysisCreate(mode="thorough"), UserPreferences())  # type: ignore[arg-type]
    explicit = effective_config(video, AnalysisCreate(mode="thorough", tracker="sam2"), UserPreferences())  # type: ignore[arg-type]
    assert default == explicit and default["recovery"]["guide"] == "sam2"
    assert not {"tracker_requested", "identity_gate"} & set(default["recovery"])
    assert cache_key(video, default) == cache_key(video, explicit)  # type: ignore[arg-type]


def test_sam3_request_asks_for_sam3_and_the_gate_and_has_its_own_key(monkeypatch) -> None:
    monkeypatch.setattr(analysis_service, "sam2_status", lambda: (True, None))
    video = _video(BOXED)
    sam2 = effective_config(video, AnalysisCreate(mode="thorough"), UserPreferences())  # type: ignore[arg-type]
    sam3 = effective_config(video, AnalysisCreate(mode="thorough", tracker="sam3"), UserPreferences())  # type: ignore[arg-type]
    rec = sam3["recovery"]
    assert rec["guide"] == "sam3" and rec["tracker_requested"] == "sam3" and rec["identity_gate"]["version"] == GATE_VERSION
    assert sam3["variant"] == "heavy" and sam3["processing_fps"] is None
    key = cache_key(video, sam3)  # type: ignore[arg-type]
    assert key != cache_key(video, sam2)  # type: ignore[arg-type]
    monkeypatch.setattr(analysis_service, "cache_pin", lambda: {"guide_version": 99})
    assert cache_key(video, sam3) != key  # type: ignore[arg-type]


def test_sam3_without_a_box_records_why() -> None:
    cfg = effective_config(_video(), AnalysisCreate(mode="thorough", tracker="sam3"), UserPreferences())  # type: ignore[arg-type]
    assert cfg["recovery"]["guide"] == "tracker" and "no box was drawn" in cfg["recovery"]["guide_reason"]


@pytest.mark.parametrize("body", [AnalysisCreate(tracker="sam3"), AnalysisCreate(mode="thorough", tracker="sam3", variant="full")])
def test_sam3_needs_thorough_and_heavy(body: AnalysisCreate) -> None:
    with pytest.raises(ValidationError):
        effective_config(_video(BOXED), body, UserPreferences())  # type: ignore[arg-type]


def test_fallback_results_are_recognised() -> None:
    def row(guide: str, used: str | None):
        return SimpleNamespace(config={"recovery": {"guide": guide}}, quality={"recovery": {"guide_used": used}} if used else None)

    assert fell_back_from_sam3(row("sam3", "sam2")) and fell_back_from_sam3(row("sam3", "tracker"))
    assert not fell_back_from_sam3(row("sam3", "sam3")) and not fell_back_from_sam3(row("sam2", "sam2"))
    assert not fell_back_from_sam3(row("sam3", None))


def test_summaries_saved_before_sam3_still_validate() -> None:
    old = {"mode": "thorough", "guide_used": "sam2", "sam_samples": 40, "sam_flags": [], "recovered_frames": 2}
    s = RecoverySummary.model_validate(old)
    assert s.tracker_requested is None and s.identity_gate is None and s.pose_model is None
