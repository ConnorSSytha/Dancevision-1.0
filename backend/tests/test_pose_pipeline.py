"""Real MediaPipe inference through the API on real dance footage (Hiplet clip, public domain)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest

from app.vision.pose.sequence import PoseSequence
from tests.conftest import require_model, require_sample, wait_for_job

pytestmark = [pytest.mark.models, pytest.mark.slow]

# Boxes measured with YOLOX on the frame at t = 1.0 s of the original 1920x1080 clip.
DANCER_2 = [867.0, 559.0, 966.0, 822.0]  # isolated
DANCER_3 = [1066.0, 525.0, 1216.0, 820.0]  # neighbour 24 px away (ambiguity expected)


@pytest.fixture(scope="module")
def hiplet_clip(sample_videos, tmp_path_factory) -> Path:
    require_model()
    src = require_sample(sample_videos, "hiplet")
    out = tmp_path_factory.mktemp("clip") / "hiplet_0_6.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-t", "6.5", "-c:v", "libx264", "-preset",
                    "veryfast", "-crf", "20", "-c:a", "aac", str(out)], check=True)  # fmt: skip
    return out


def _ready(client, path: Path) -> dict:
    p = client.post("/api/projects", json={"name": "pose"}).json()
    with open(path, "rb") as f:
        v = client.post(f"/api/projects/{p['id']}/videos", files={"file": (path.name, f)}, data={"role": "reference"}).json()
    assert wait_for_job(client, v["ingest_job_id"], 120)["status"] == "completed"
    return client.get(f"/api/videos/{v['id']}").json()


def _analyze(client, video: dict, box: list[float] | None, start: float = 0.5, end: float = 5.5) -> dict:
    vid = video["id"]
    body = {"trim_start_s": start, "trim_end_s": end}
    if box:
        body["dancer_selection"] = {"time_s": 1.0, "method": "box", "box": box}
    assert client.patch(f"/api/videos/{vid}", json=body).status_code == 200
    r = client.post(f"/api/videos/{vid}/analyses", json={})
    assert r.status_code == 201, r.text
    a = r.json()
    job = wait_for_job(client, a["job_id"], 300)
    assert job["status"] == "completed", job
    return client.get(f"/api/analyses/{a['id']}").json()


def test_isolated_dancer_is_tracked_on_the_working_timeline(client, hiplet_clip, data_dir) -> None:
    video = _ready(client, hiplet_clip)
    # 0.5-3.0 s: the dancers still stand in a line, dancer 2 is isolated.
    a = _analyze(client, video, DANCER_2, 0.5, 3.0)
    q = a["quality"]
    assert a["status"] == "completed" and a["device"] == "cpu"
    assert q["detection_rate"] > 0.9, q
    assert q["frames_total"] == len(range(int(np.ceil(0.5 * 29.97 - 1e-6)), int(np.floor(3.0 * 29.97 + 1e-6)) + 1))
    poses = client.get(f"/api/analyses/{a['id']}/poses").json()
    # Timestamps are working-video times of the frames (i / fps), inside the trim.
    ts = np.array(poses["timestamps"])
    assert ts[0] >= 0.5 - 1e-6 and ts[-1] <= 3.0 + 1e-6
    assert np.allclose(np.array(poses["frame_indices"]) / video["fps"], ts, atol=1e-5)
    # The tracked person stays dancer 2: box centre near x ~ 916 px throughout.
    centres = [(b[0] + b[2]) / 2 for b in poses["bbox"] if b]
    assert min(centres) > 820 and max(centres) < 1010, (min(centres), max(centres))
    # Keypoints are in working-video pixels and inside the tracked box.
    lw = poses["joint_names"].index("left_wrist")
    pts = [k[lw] for k in poses["kp2d"] if k[lw]]
    assert all(0 <= x <= 1920 and 0 <= y <= 1080 for x, y in pts)
    seq = PoseSequence.load(data_dir / "projects" / video["project_id"] / "analyses" / a["id"] / "pose.npz")
    assert seq.raw["mediapipe_image"].shape == (seq.n_frames, 33, 5) and seq.kp3d is not None
    # Cached: an identical request returns the same completed analysis.
    again = client.post(f"/api/videos/{video['id']}/analyses", json={})
    assert again.status_code == 200 and again.json()["id"] == a["id"] and again.json()["cached"] is True


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def test_crossing_dancers_never_swap_identity_and_gaps_are_reported(client, hiplet_clip) -> None:
    """From ~3.5 s dancer 3 crosses in front of dancer 2. Tracking each one separately must never
    put both tracks on the same person; dancer 2's occlusion must appear as reported gaps."""
    video = _ready(client, hiplet_clip)
    a2 = _analyze(client, video, DANCER_2)
    a3 = _analyze(client, video, DANCER_3)
    p2 = client.get(f"/api/analyses/{a2['id']}/poses").json()
    p3 = client.get(f"/api/analyses/{a3['id']}/poses").json()
    assert p2["timestamps"] == p3["timestamps"]
    both = [(b2, b3) for b2, b3 in zip(p2["bbox"], p3["bbox"], strict=True) if b2 and b3]
    assert len(both) > 40
    worst = max(_iou(b2, b3) for b2, b3 in both)
    assert worst < 0.5, f"identity swap: the two tracks overlapped with IoU {worst:.2f}"
    q2 = a2["quality"]
    assert q2["frame_status_counts"].get("lost", 0) + q2["frame_status_counts"].get("ambiguous", 0) > 10
    assert any(g["reason"] in ("lost", "ambiguous") for g in q2["gaps"])
    assert any("not found" in w or "overlapped" in w for w in q2["warnings"])
    statuses = set(p2["frame_status"])
    assert "tracked" in statuses and ({"lost", "ambiguous"} & statuses)
    assert a3["quality"]["detection_rate"] > 0.8


def test_selection_outside_trim_is_rejected_with_hint(client, hiplet_clip) -> None:
    video = _ready(client, hiplet_clip)
    client.patch(f"/api/videos/{video['id']}", json={"trim_start_s": 2.0, "trim_end_s": 5.0,
                 "dancer_selection": {"time_s": 1.0, "method": "box", "box": DANCER_2}})  # fmt: skip
    r = client.post(f"/api/videos/{video['id']}/analyses", json={})
    assert r.status_code == 422 and "outside" in r.json()["error"]["message"] and r.json()["error"]["hint"]
