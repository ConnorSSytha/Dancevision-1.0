"""Projects + videos API: upload -> ingest -> playback, trims across restarts, failure/cancel/retry."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.conftest import _reset_singletons, wait_for_job


def _project(client, name: str = "Test project") -> dict:
    r = client.post("/api/projects", json={"name": name, "description": "d"})
    assert r.status_code == 201, r.text
    return r.json()


def _upload(client, project_id: str, path: Path, role: str = "reference", name: str | None = None):
    with open(path, "rb") as f:
        return client.post(
            f"/api/projects/{project_id}/videos",
            files={"file": (name or path.name, f, "application/octet-stream")},
            data={"role": role},
        )


def _ready_video(client, project_id: str, path: Path, role: str = "reference") -> dict:
    r = _upload(client, project_id, path, role)
    assert r.status_code == 201, r.text
    v = r.json()
    assert v["status"] == "processing" and v["ingest_job_id"]
    job = wait_for_job(client, v["ingest_job_id"], timeout=120)
    assert job["status"] == "completed", job
    v = client.get(f"/api/videos/{v['id']}").json()
    assert v["status"] == "ready", v
    return v


def test_project_crud_and_listing(client) -> None:
    p = _project(client, "  Salsa basics ")
    assert p["name"] == "Salsa basics"
    assert client.get("/api/projects").json()[0]["id"] == p["id"]
    r = client.patch(f"/api/projects/{p['id']}", json={"name": "Salsa"})
    assert r.json()["name"] == "Salsa"
    assert client.post("/api/projects", json={"name": ""}).status_code == 422
    assert client.get("/api/projects/nope").status_code == 404
    dash = client.get("/api/dashboard").json()
    assert dash["totals"]["projects"] == 1


def test_upload_ingest_and_seekable_playback(client, synthetic_video, data_dir) -> None:
    p = _project(client)
    v = _ready_video(client, p["id"], synthetic_video)
    assert (v["fps"], v["frame_count"], v["width"], v["height"]) == (30.0, 90, 320, 240)
    assert abs(v["duration_s"] - 3.0) < 1e-6 and v["has_audio"]
    assert v["media_url"] == f"/api/videos/{v['id']}/media"
    whole = client.get(v["media_url"])
    assert whole.status_code == 200 and whole.headers["accept-ranges"] == "bytes"
    size = len(whole.content)
    part = client.get(v["media_url"], headers={"Range": "bytes=100-199"})
    assert part.status_code == 206 and len(part.content) == 100
    assert part.headers["content-range"] == f"bytes 100-199/{size}"
    assert part.content == whole.content[100:200]
    tail = client.get(v["media_url"], headers={"Range": "bytes=-50"})
    assert tail.status_code == 206 and tail.content == whole.content[-50:]
    assert client.get(v["media_url"], headers={"Range": f"bytes={size + 10}-"}).status_code == 416
    thumb = client.get(v["thumbnail_url"])
    assert thumb.status_code == 200 and thumb.content[:2] == b"\xff\xd8"
    orig = client.get(v["original_url"])
    assert orig.status_code == 200 and orig.content == synthetic_video.read_bytes()
    detail = client.get(f"/api/projects/{p['id']}").json()
    assert [x["id"] for x in detail["videos"]] == [v["id"]]
    assert detail["stats"]["reference_count"] == 1 and detail["thumbnail_url"]
    # On disk: original untouched + working copy + thumbnail, nothing partial.
    vdir = data_dir / "projects" / p["id"] / "videos" / v["id"]
    assert sorted(x.name for x in vdir.iterdir()) == ["original.mp4", "thumbnail.jpg", "working.mp4"]


def test_frame_endpoint_is_frame_accurate(client, counter_video) -> None:
    import cv2
    import numpy as np

    p = _project(client)
    v = _ready_video(client, p["id"], counter_video)
    for frame in (0, 17, 45):
        # Mid-frame time, as the player seeks; frame i shows luma i*4 (limited range).
        r = client.get(f"/api/videos/{v['id']}/frame", params={"time_s": (frame + 0.5) / 30})
        assert r.status_code == 200
        img = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_GRAYSCALE)
        expected = np.clip((frame * 4 - 16) * 255 / 219, 0, 255)
        assert abs(float(img.mean()) - expected) < 4, (frame, img.mean(), expected)


def test_trims_validate_and_survive_restart(synthetic_video, data_dir) -> None:
    from app.main import create_app

    client = TestClient(create_app())
    client.__enter__()
    p = _project(client)
    v = _ready_video(client, p["id"], synthetic_video)
    url = f"/api/videos/{v['id']}"
    r = client.patch(url, json={"trim_start_s": 0.5, "trim_end_s": 2.25})
    assert r.status_code == 200, r.text
    assert (r.json()["trim_start_s"], r.json()["trim_end_s"]) == (0.5, 2.25)
    assert r.json()["effective_start_s"] == 0.5 and r.json()["effective_end_s"] == 2.25
    bad = [
        {"trim_start_s": 1.0, "trim_end_s": 1.2},  # too short
        {"trim_start_s": 2.0, "trim_end_s": 1.0},  # reversed
        {"trim_start_s": 0.0, "trim_end_s": 9.0},  # past the end
    ]
    for body in bad:
        res = client.patch(url, json=body)
        assert res.status_code == 422, body
        assert res.json()["error"]["message"]
    sel = {"time_s": 1.0, "method": "box", "box": [40, 30, 200, 230]}
    assert client.patch(url, json={"dancer_selection": sel}).status_code == 200
    assert client.patch(url, json={"dancer_selection": {**sel, "box": [0, 0, 999, 999]}}).status_code == 422

    # Restart: a fresh app instance over the same data directory sees the same state.
    client.__exit__(None, None, None)
    _reset_singletons()
    with TestClient(create_app()) as c2:
        again = c2.get(url).json()
        assert (again["trim_start_s"], again["trim_end_s"]) == (0.5, 2.25)
        assert again["dancer_selection"]["box"] == [40, 30, 200, 230]
        assert again["status"] == "ready"
        assert c2.get(again["media_url"], headers={"Range": "bytes=0-9"}).status_code == 206
        assert c2.patch(url, json={"clear_trim": True}).json()["trim_start_s"] is None


def test_unsupported_and_empty_uploads(client, tmp_path, data_dir) -> None:
    p = _project(client)
    txt = tmp_path / "notes.txt"
    txt.write_text("hello")
    r = _upload(client, p["id"], txt)
    assert r.status_code == 415 and r.json()["error"]["hint"]
    empty = tmp_path / "empty.mp4"
    empty.write_bytes(b"")
    r = _upload(client, p["id"], empty)
    assert r.status_code == 422
    assert client.get(f"/api/projects/{p['id']}").json()["videos"] == []
    assert not (data_dir / "projects" / p["id"] / "videos").exists() or not any(
        (data_dir / "projects" / p["id"] / "videos").iterdir()
    )


def test_corrupt_upload_fails_with_hint_and_retry_keeps_state_consistent(client, tmp_path, data_dir) -> None:
    p = _project(client)
    bad = tmp_path / "broken.mp4"
    bad.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 5000)
    r = _upload(client, p["id"], bad)
    assert r.status_code == 201
    v = r.json()
    job = wait_for_job(client, v["ingest_job_id"])
    assert job["status"] == "failed" and job["error_hint"]
    v = client.get(f"/api/videos/{v['id']}").json()
    assert v["status"] == "failed" and v["error"] and v["error_hint"]
    assert v["media_url"] is None
    vdir = data_dir / "projects" / p["id"] / "videos" / v["id"]
    assert sorted(x.name for x in vdir.iterdir()) == ["original.mp4"]  # no partial outputs
    # Retry through the reprocess endpoint: status flips to processing, then fails again cleanly.
    rv = client.post(f"/api/videos/{v['id']}/reprocess")
    assert rv.status_code == 200 and rv.json()["status"] == "processing"
    job = wait_for_job(client, v["ingest_job_id"])
    assert job["status"] == "failed"
    assert client.get(f"/api/videos/{v['id']}").json()["status"] == "failed"
    # Deleting removes row and files.
    assert client.delete(f"/api/videos/{v['id']}").status_code == 204
    assert client.get(f"/api/videos/{v['id']}").status_code == 404
    assert not vdir.exists()


@pytest.fixture(scope="module")
def long_video(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("long") / "long.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=1920x1080:rate=30:duration=40",
         "-c:v", "libx264", "-preset", "ultrafast", str(out)],
        check=True,
    )  # fmt: skip
    return out


def test_cancel_during_ingest_then_retry(client, long_video, data_dir) -> None:
    p = _project(client)
    r = _upload(client, p["id"], long_video)
    v = r.json()
    job_id = v["ingest_job_id"]
    deadline = time.monotonic() + 30
    while client.get(f"/api/jobs/{job_id}").json()["status"] != "running":
        assert time.monotonic() < deadline
        time.sleep(0.05)
    time.sleep(0.5)
    client.post(f"/api/jobs/{job_id}/cancel")
    job = wait_for_job(client, job_id)
    assert job["status"] == "cancelled"
    v = client.get(f"/api/videos/{v['id']}").json()
    assert v["status"] == "failed" and "cancel" in v["error"].lower() and v["error_hint"]
    vdir = data_dir / "projects" / p["id"] / "videos" / v["id"]
    assert sorted(x.name for x in vdir.iterdir()) == ["original.mp4"]
    # Retry via the jobs API (same job id); the video goes back to processing immediately.
    assert client.post(f"/api/jobs/{job_id}/retry").status_code == 200
    assert client.get(f"/api/videos/{v['id']}").json()["status"] == "processing"
    job = wait_for_job(client, job_id, timeout=240)
    assert job["status"] == "completed", job
    v = client.get(f"/api/videos/{v['id']}").json()
    assert v["status"] == "ready" and v["frame_count"] == 1200


def test_delete_project_removes_everything(client, synthetic_video, data_dir) -> None:
    p = _project(client)
    _ready_video(client, p["id"], synthetic_video)
    _ready_video(client, p["id"], synthetic_video, role="performance")
    pdir = data_dir / "projects" / p["id"]
    assert pdir.exists()
    assert client.delete(f"/api/projects/{p['id']}").status_code == 204
    assert not pdir.exists()
    assert client.get(f"/api/projects/{p['id']}").status_code == 404
    assert client.get("/api/dashboard").json()["totals"]["videos"] == 0


def test_stalled_processing_video_is_reconciled_on_startup(data_dir) -> None:
    from app.database import models as m
    from app.database.session import init_db, session_scope
    from app.main import create_app

    init_db()
    with session_scope() as s:
        proj = m.Project(name="p")
        s.add(proj)
        s.flush()
        s.add(m.Video(id="v" * 32, project_id=proj.id, role="reference", status="processing", original_filename="x.mp4"))
    _reset_singletons()
    with TestClient(create_app()) as c:
        v = c.get("/api/videos/" + "v" * 32).json()
        assert v["status"] == "failed" and v["error_hint"]


def test_system_status_reports_backends_honestly(client) -> None:
    from app.vision.sam2_guide import sam2_status
    from app.vision.sam3_engine import sam3_status

    st = client.get("/api/system/status").json()
    ids = {b["id"]: b for b in st["backends"]}
    assert {"mediapipe_pose", "sam2", "sam3", "rtmpose"} <= set(ids)
    # The Thorough mask trackers report what their own checks find on this computer.
    assert ids["sam2"]["available"] is sam2_status()[0]
    assert ids["sam3"]["available"] is sam3_status()["available"]
    if not ids["sam3"]["available"]:
        assert "make sam3-setup" in ids["sam3"]["unavailable_reason"]
    assert ids["rtmpose"]["available"] is False and "later release" in ids["rtmpose"]["unavailable_reason"]
    assert st["privacy"]["local_only"] is True
    assert st["storage"]["disk_free_bytes"] > 0


def test_deferred_segmentation_endpoints_answer_with_actionable_errors(client, synthetic_video) -> None:
    """SAM 2 is planned for a later release: its routes keep the contract but never fake results."""
    v = _upload(client, _project(client)["id"], synthetic_video).json()
    prompt = {"time_s": 0.0, "box": [10, 10, 50, 50]}

    r = client.post(f"/api/videos/{v['id']}/segment-preview", json=prompt)
    assert r.status_code == 503
    err = r.json()["error"]
    assert err["code"] == "model_unavailable" and "later release" in err["message"] and err["hint"]

    assert client.get(f"/api/videos/{v['id']}/segmentations").json() == []
    assert client.get("/api/videos/missing/segmentations").status_code == 404
    assert client.get("/api/segmentations/missing").status_code == 404
    assert client.delete("/api/segmentations/missing").status_code == 404
