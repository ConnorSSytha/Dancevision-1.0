"""End-to-end comparisons through the HTTP API: real MediaPipe (CPU) on real dance footage.

Footage: the public-domain Hiplet clip (data/samples/hiplet_voa.webm). In its first seconds six
dancers perform the same choreography side by side; dancers 4 and 5 (line dancers) stay isolated
until ~5.5 s. Boxes were measured with YOLOX on the frame at t = 1.0 s (1920x1080).

Scenarios
1. Two different dancers in two different files (full frame vs. a 960x720 crop starting 0.6 s
   later): completes, audio sync gives a timing baseline, plausible measurements.
2. Same dancer, trims offset by 0.5 s: audio sync recovers the offset, ~no difference.
3. Same dancer, horizontally mirrored copy: mirror="auto" detects the mirroring.
4. Performance without audio: timing feedback is omitted with a reason (no fabricated timing).
5. A saved comparison reopens after an app restart.

Run: cd backend && .venv/bin/python -m pytest -q tests/test_e2e_pipeline.py
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.conftest import REAL_MODELS, _reset_singletons, require_model, require_sample, wait_for_job

pytestmark = [pytest.mark.slow, pytest.mark.models]

DANCER_4 = [1240.0, 545.0, 1378.0, 806.0]
DANCER_5 = [1476.0, 506.0, 1675.0, 815.0]
# Dancer 5 inside the crop "crop=720:540:1200:380,scale=960:720": (x - 1200) * 4/3, (y - 380) * 4/3.
DANCER_5_IN_CROP = [368.0, 168.0, 633.0, 580.0]


def _ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


@pytest.fixture(scope="module")
def clips(sample_videos, tmp_path_factory) -> dict[str, Path]:
    require_model()
    src = require_sample(sample_videos, "hiplet")
    d = tmp_path_factory.mktemp("hiplet")
    enc = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"]
    _ffmpeg("-i", str(src), "-t", "6.5", *enc, "-c:a", "aac", str(d / "full.mp4"))
    _ffmpeg("-ss", "0.6", "-i", str(src), "-t", "5.9", "-vf", "crop=720:540:1200:380,scale=960:720", *enc,
            "-c:a", "aac", str(d / "crop5.mp4"))  # fmt: skip
    _ffmpeg("-i", str(d / "full.mp4"), "-vf", "hflip", *enc, "-c:a", "copy", str(d / "mirrored.mp4"))
    _ffmpeg("-i", str(d / "crop5.mp4"), "-c:v", "copy", "-an", str(d / "crop5_silent.mp4"))
    return {k: d / f"{k}.mp4" for k in ("full", "crop5", "mirrored", "crop5_silent")}


@pytest.fixture(scope="module")
def app_state(clips, tmp_path_factory):
    data = tmp_path_factory.mktemp("e2e_data")
    mp = pytest.MonkeyPatch()
    mp.setenv("DANCEVISION_DATA_DIR", str(data))
    mp.setenv("DANCEVISION_VALIDATE_HARDWARE_ON_STARTUP", "false")
    (data / "models").symlink_to(REAL_MODELS, target_is_directory=True)
    _reset_singletons()
    from app.main import create_app

    client = TestClient(create_app())
    client.__enter__()
    project = client.post("/api/projects", json={"name": "E2E Hiplet"}).json()
    vids = {k: _upload(client, project["id"], p, "reference" if k == "full" else "performance") for k, p in clips.items()}
    yield {"client": client, "project": project, "videos": vids, "mp": mp, "create_app": create_app}
    client.__exit__(None, None, None)
    _reset_singletons()
    mp.undo()


def _upload(client, project_id: str, path: Path, role: str) -> dict:
    with open(path, "rb") as f:
        r = client.post(f"/api/projects/{project_id}/videos", files={"file": (path.name, f)}, data={"role": role})
    assert r.status_code == 201, r.text
    assert wait_for_job(client, r.json()["ingest_job_id"], 180)["status"] == "completed"
    return client.get(f"/api/videos/{r.json()['id']}").json()


def _prepare(client, video: dict, start: float, end: float, box: list[float], t: float) -> None:
    r = client.patch(f"/api/videos/{video['id']}", json={
        "trim_start_s": start, "trim_end_s": end, "dancer_selection": {"time_s": t, "method": "box", "box": box}})  # fmt: skip
    assert r.status_code == 200, r.text


def _compare(client, project_id: str, ref: dict, perf: dict, options: dict) -> dict:
    r = client.post(f"/api/projects/{project_id}/comparisons", json={
        "reference_video_id": ref["id"], "performance_video_id": perf["id"], "options": options})  # fmt: skip
    assert r.status_code == 201, r.text
    job = wait_for_job(client, r.json()["job_id"], 600)
    detail = client.get(f"/api/comparisons/{r.json()['id']}").json()
    assert job["status"] == "completed", (job, detail.get("error"))
    _invariants(detail["result"])
    return detail


def _invariants(result: dict) -> None:
    s = result["summary"]
    assert s["frames_compared"] > 30
    pt = result["alignment"]["perf_times_s"]
    assert all(b >= a - 1e-6 for a, b in zip(pt, pt[1:], strict=False)), "mapping must be monotonic"
    for f in result["findings"]:
        assert 0 <= f["confidence"] <= 1 and f["message"] and f["measurement"]["unit"]
        assert f["ref_start_s"] <= f["ref_end_s"] and f["perf_start_s"] <= f["perf_end_s"]


def test_two_dancers_two_files_same_choreography(app_state) -> None:
    c, p, v = app_state["client"], app_state["project"], app_state["videos"]
    _prepare(c, v["full"], 0.5, 5.5, DANCER_4, 1.0)
    _prepare(c, v["crop5"], 0.0, 4.9, DANCER_5_IN_CROP, 0.4)
    d = _compare(c, p["id"], v["full"], v["crop5"], {"mirror": "auto"})
    s = d["result"]["summary"]
    assert 5.0 < s["overall_pose_difference_deg"] < 40.0
    assert s["reliable_fraction"] > 0.8 and s["mirror_used"] is False
    t = s["timing"]
    assert t["available"] and t["offset_source"] == "audio"
    assert abs(t["global_offset_s"] - (-0.6)) < 0.05  # the crop starts 0.6 s into the original
    assert t["mean_abs_timing_error_s"] < 0.2  # they dance together to the same music
    for aid in (d["reference_analysis_id"], d["performance_analysis_id"]):
        a = c.get(f"/api/analyses/{aid}").json()
        assert a["quality"]["detection_rate"] > 0.9 and a["device"] == "cpu"
    app_state["first_comparison"] = d["id"]


def test_same_dancer_offset_trims_audio_sync(app_state) -> None:
    c, p, v = app_state["client"], app_state["project"], app_state["videos"]
    _prepare(c, v["full"], 0.5, 5.0, DANCER_5, 1.0)
    _prepare(c, v["crop5"], 0.4, 4.9, DANCER_5_IN_CROP, 0.4)  # starts 0.5 s later in content
    s = _compare(c, p["id"], v["full"], v["crop5"], {"mirror": "off"})["result"]["summary"]
    assert s["timing"]["available"] and s["timing"]["mean_abs_timing_error_s"] < 0.1
    assert s["overall_pose_difference_deg"] < 10.0  # same person; only resolution/crop differ


def test_mirrored_copy_is_detected(app_state) -> None:
    c, p, v = app_state["client"], app_state["project"], app_state["videos"]
    _prepare(c, v["full"], 0.5, 5.0, DANCER_4, 1.0)
    b = DANCER_4
    _prepare(c, v["mirrored"], 0.5, 5.0, [1920 - b[2], b[1], 1920 - b[0], b[3]], 1.0)
    s = _compare(c, p["id"], v["full"], v["mirrored"], {"mirror": "auto"})["result"]["summary"]
    assert s["mirror_used"] is True, s["mirror_evidence"]
    assert s["overall_pose_difference_deg"] < 8.0


def test_no_audio_means_no_timing_feedback(app_state) -> None:
    c, p, v = app_state["client"], app_state["project"], app_state["videos"]
    _prepare(c, v["full"], 0.5, 5.5, DANCER_4, 1.0)
    _prepare(c, v["crop5_silent"], 0.0, 4.9, DANCER_5_IN_CROP, 0.4)
    d = _compare(c, p["id"], v["full"], v["crop5_silent"], {"mirror": "auto"})
    s = d["result"]["summary"]
    assert s["timing"]["available"] is False and "no audio" in s["timing"]["omitted_reason"]
    assert d["result"]["motion_events"]["timing_unavailable_reason"] == "unconfirmed_music_sync"
    assert all(pair["timing_delta_s"] is None for pair in d["result"]["motion_events"]["pairs"])
    assert not any(f["kind"] == "timing" for f in d["result"]["findings"])
    assert d["result"]["alignment"]["expected_perf_times_s"] == []


def test_saved_comparison_reopens_after_restart(app_state) -> None:
    import json

    from app.core.config import get_settings

    cid = app_state["first_comparison"]
    path = get_settings().comparison_dir(app_state["project"]["id"], cid) / "result.json"
    stored = path.read_bytes()
    c = app_state["client"]
    url = f"/api/comparisons/{cid}"
    original = c.get(url).json()["result"]
    events = original["motion_events"]
    assert events["version"] == 2 and events["reference"] and events["performance"]
    assert events["reference"][0]["model_version"].startswith("pose_landmarker_full.task")
    t0 = original["alignment"]["ref_times_s"][0]
    layout = {"count1_s": t0, "spacing_marker_s": t0 + 0.5, "spacing_beats": 1, "beat_source": "manual"}
    assert c.put(f"{url}/practice", json=layout).status_code == 200
    first = c.get(url).json()["result"]["motion_events"]
    jobs = c.get("/api/jobs").json()
    shifted = {**layout, "count1_s": t0 + 0.5, "spacing_marker_s": t0 + 1}
    assert c.put(f"{url}/practice", json=shifted).status_code == 200
    before = c.get(url).json()
    second = before["result"]["motion_events"]
    i = next(i for i, event in enumerate(first["reference"]) if event["label"] and event["label"]["count"] >= 2)
    assert second["reference"][i]["label"]["count"] == first["reference"][i]["label"]["count"] - 1
    assert second["reference"][i]["support"] == first["reference"][i]["support"]
    assert second["reference"][i]["measurements"] == first["reference"][i]["measurements"]
    assert path.read_bytes() == stored and c.get("/api/jobs").json() == jobs

    c.__exit__(None, None, None)
    _reset_singletons()
    client = TestClient(app_state["create_app"]())
    client.__enter__()
    app_state["client"] = client
    after = client.get(url).json()
    assert after["status"] == "completed"
    assert after["result"]["summary"] == before["result"]["summary"]
    assert after["result"]["findings"] == before["result"]["findings"]
    assert after["result"]["motion_events"] == second
    assert client.get(f"{url}/practice").json()["count1_s"] == shifted["count1_s"]
    poses = client.get(f"/api/analyses/{after['reference_analysis_id']}/poses", params={"include_3d": False})
    assert poses.status_code == 200 and len(poses.json()["timestamps"]) > 100

    # Exercise old on-disk formats through the same route against this isolated comparison.
    old = json.loads(stored)
    old.pop("motion_events")
    try:
        path.write_text(json.dumps(old))
        legacy = client.get(url)
        assert legacy.status_code == 200 and legacy.json()["result"]["motion_events"] is None
        old["motion_events"] = {"version": 1, "basis": "image_plane", "reference": [{
            "kind": "peak_elbow_extension", "side": "left", "time_s": 1.3, "value": 165, "unit": "deg",
        }], "performance": [], "pairs": []}
        path.write_text(json.dumps(old))
        legacy = client.get(url).json()["result"]["motion_events"]
        assert legacy["version"] == 1 and legacy["reference"][0]["value"] == 165
        assert legacy["reference"][0]["label"] is None
    finally:
        path.write_bytes(stored)


def test_missing_comparison_and_missing_result_give_actionable_states(app_state) -> None:
    """Reopening a deleted comparison answers 404 with a hint; a comparison whose result file
    disappeared becomes a failed comparison that explains itself and can be run again."""
    from app.core.config import get_settings

    client, pid = app_state["client"], app_state["project"]["id"]
    r = client.get("/api/comparisons/0123456789abcdef0123456789abcdef")
    assert r.status_code == 404 and r.json()["error"]["hint"]
    cid = app_state["first_comparison"]
    (get_settings().comparison_dir(pid, cid) / "result.json").unlink()
    d = client.get(f"/api/comparisons/{cid}").json()
    assert d["status"] == "failed" and d["result"] is None
    assert "missing" in d["error"] and d["error_hint"]
    listed = {c["id"]: c for c in client.get(f"/api/projects/{pid}/comparisons").json()}
    assert listed[cid]["status"] == "failed"


def test_without_audio_trims_on_different_moves_are_paired_by_movement(app_state) -> None:
    """Real footage, no shared audio, and the performance trim starts 1.2 s later in the same
    routine: the pairing must follow the movement (same dancer, same frames) instead of forcing
    the trims together, and timing stays omitted."""
    c, p, v = app_state["client"], app_state["project"], app_state["videos"]
    _prepare(c, v["crop5"], 0.0, 4.5, DANCER_5_IN_CROP, 0.4)
    _prepare(c, v["crop5_silent"], 1.2, 5.8, DANCER_5_IN_CROP, 1.4)
    d = _compare(c, p["id"], v["crop5"], v["crop5_silent"], {"mirror": "off"})
    s = d["result"]["summary"]
    assert s["timing"]["available"] is False
    assert any("estimated from the movement" in w for w in s["warnings"]), s["warnings"]
    assert s["overall_pose_difference_deg"] < 8.0, s["overall_pose_difference_deg"]
    assert not [f["message"] for f in d["result"]["findings"] if not f["suppressed"]]
    a = d["result"]["alignment"]
    assert a["ref_times_s"][0] >= 1.0  # the reference moments before the performance trim are not paired


def test_realign_keeps_the_saved_result_until_the_new_one_is_written(app_state) -> None:
    """Saving a marked-beat offset re-runs the comparison in the background. The saved result stays at
    the same link meanwhile; a re-alignment that fails leaves it in place and reports why; a valid one
    replaces it in place with the offset's sign unchanged (perf_time = ref_time + offset)."""
    c, p, v = app_state["client"], app_state["project"], app_state["videos"]
    _prepare(c, v["full"], 0.5, 5.0, DANCER_5, 1.0)
    _prepare(c, v["crop5"], 0.4, 4.9, DANCER_5_IN_CROP, 0.4)
    d = _compare(c, p["id"], v["full"], v["crop5"], {"mirror": "off"})
    cid, before = d["id"], d["result"]
    bad = {"mirror": "off", "anchors": [{"ref_time_s": 1.0, "perf_time_s": 6.0}]}  # leaves no shared music
    r = c.post(f"/api/comparisons/{cid}/realign", json={"options": bad})
    assert r.status_code == 200 and r.json()["status"] == "completed" and r.json()["pending_realign"], r.text
    assert wait_for_job(c, r.json()["job_id"], 120)["status"] == "failed"
    after = c.get(f"/api/comparisons/{cid}").json()
    assert after["status"] == "completed" and after["result"]["summary"] == before["summary"]
    assert after["pending_realign"]["status"] == "failed" and after["pending_realign"]["error"]
    assert after["options"]["anchors"] == []
    good = {"mirror": "off", "anchors": [{"ref_time_s": 2.0, "perf_time_s": 1.4}]}  # the crop starts 0.6 s later
    r = c.post(f"/api/comparisons/{cid}/realign", json={"options": good})
    assert wait_for_job(c, r.json()["job_id"], 120)["status"] == "completed"
    final = c.get(f"/api/comparisons/{cid}").json()
    t = final["result"]["summary"]["timing"]
    assert final["id"] == cid and final["status"] == "completed" and final["pending_realign"] is None
    assert t["available"] and t["offset_source"] == "manual" and t["global_offset_s"] == pytest.approx(-0.6, abs=1e-6)
    assert final["options"]["anchors"] == good["anchors"]


def test_practice_counts_and_markers_are_saved_with_the_comparison(app_state) -> None:
    """8-count layout + choreography markers round-trip through practice.json; the result is untouched."""
    c, p, v = app_state["client"], app_state["project"], app_state["videos"]
    _prepare(c, v["full"], 0.5, 5.0, DANCER_5, 1.0)
    _prepare(c, v["crop5"], 0.4, 4.9, DANCER_5_IN_CROP, 0.4)
    d = _compare(c, p["id"], v["full"], v["crop5"], {"mirror": "off"})
    beats = c.get(f"/api/comparisons/{d['id']}/beats").json()
    assert beats["available"] and isinstance(beats["beats_s"], list) and (beats["reliable"] or beats["reason"])
    assert c.get(f"/api/comparisons/{d['id']}/practice").json()["count1_s"] is None
    body = {"count1_s": 1.0, "spacing_marker_s": 5.0, "beat_source": "manual",
            "markers": [{"id": "m1", "time_s": 2.5, "label": "Turn"}]}  # fmt: skip
    r = c.put(f"/api/comparisons/{d['id']}/practice", json=body)
    assert r.status_code == 200 and r.json()["updated_at"]
    back = c.get(f"/api/comparisons/{d['id']}/practice").json()
    assert back["count1_s"] == 1.0 and back["spacing_marker_s"] == 5.0 and back["markers"][0]["label"] == "Turn"
    bad = c.put(f"/api/comparisons/{d['id']}/practice", json={**body, "spacing_marker_s": 0.9})
    assert bad.status_code == 422 and bad.json()["error"]["hint"]
    assert c.get(f"/api/comparisons/{d['id']}").json()["result"]["summary"] == d["result"]["summary"]


def test_fix_tracking_here_saves_a_separate_repaired_analysis(app_state) -> None:
    """Re-track an interval of the performance from a corrected box: a new analysis (marked as a
    repair of the original) is used by the comparison; the original stays and can be used again."""
    c, p, v = app_state["client"], app_state["project"], app_state["videos"]
    _prepare(c, v["full"], 0.5, 5.0, DANCER_5, 1.0)
    _prepare(c, v["crop5"], 0.4, 4.9, DANCER_5_IN_CROP, 0.4)
    d = _compare(c, p["id"], v["full"], v["crop5"], {"mirror": "off"})
    orig = d["performance_analysis_id"]
    r = c.post(f"/api/comparisons/{d['id']}/repair",
               json={"side": "performance", "time_s": 1.4, "box": DANCER_5_IN_CROP, "start_s": 1.0, "end_s": 2.6})  # fmt: skip
    assert r.status_code == 200 and r.json()["pending_realign"], r.text
    assert wait_for_job(c, r.json()["job_id"], 600)["status"] == "completed"
    after = c.get(f"/api/comparisons/{d['id']}").json()
    rep = c.get(f"/api/analyses/{after['performance_analysis_id']}").json()
    assert after["id"] == d["id"] and after["performance_analysis_id"] != orig and after["pending_realign"] is None
    assert rep["config"]["repair"]["base_analysis_id"] == orig and rep["quality"]["recovery"]["repair"]["frames"] > 10
    assert c.get(f"/api/analyses/{orig}").json()["status"] == "completed"
    back = c.post(f"/api/comparisons/{d['id']}/use-analysis", json={"side": "performance", "analysis_id": orig})
    assert back.status_code == 200 and wait_for_job(c, back.json()["job_id"], 120)["status"] == "completed"
    assert c.get(f"/api/comparisons/{d['id']}").json()["performance_analysis_id"] == orig


def _precision3d(c, cid: str) -> dict:
    r = c.post(f"/api/comparisons/{cid}/precision3d")
    assert r.status_code == 202, r.text
    job = wait_for_job(c, r.json()["job"]["id"], 1200)
    st = c.get(f"/api/comparisons/{cid}/precision3d").json()
    assert job["status"] == "completed", (job.get("error"), job.get("error_hint"))
    assert st["result"] is not None and not st["stale"]
    return st


def _p3d_report(name: str, res: dict) -> None:
    print(f"\n[{name}] views={res['views']} correction={res['correction'] and res['correction']['text']} runtime={res['runtime_s']}")
    for m in res["metrics"]:
        print(f"   {m['key']:<20} {m['reliability']:<9} cov={m['coverage']:<6} noise={m['noise']} flip_unc={m['uncertainty']} mean|diff|={m['mean_abs_diff']}")
    for side, s in res["sides"].items():
        keys = ("guide", "view", "view_2d", "view_3d", "pose_fraction", "full_limbs_fraction", "identity_uncertain_fraction", "flip_matched_fraction", "flip_seconds", "analysis_seconds", "motion_cached")
        print("  ", side, {k: s[k] for k in keys}, s["joint_coverage"])
    for w in res["warnings"]:
        print("   warning:", w)


def test_precision3d_controls_cache_and_reopen(app_state) -> None:
    """Precision 3D with real Thorough + Heavy inference (and the flip test) on two controls whose
    true difference is zero — the clip vs its mirrored copy, and the same dancer framed differently
    (crop + rescale) — neither may produce a correction. A different dancer against the same reference
    reuses the reference's cached analysis; the saved result reopens after a restart; without a music
    clock Precision 3D does not start."""
    require_model("mediapipe_pose_heavy")
    c, p, v = app_state["client"], app_state["project"], app_state["videos"]
    # Control 1: the same clip mirrored (music clock from the shared audio, compared mirrored).
    _prepare(c, v["full"], 0.5, 5.0, DANCER_4, 1.0)
    b = DANCER_4
    _prepare(c, v["mirrored"], 0.5, 5.0, [1920 - b[2], b[1], 1920 - b[0], b[3]], 1.0)
    d = _compare(c, p["id"], v["full"], v["mirrored"], {"mirror": "auto"})
    assert d["result"]["summary"]["mirror_used"]
    st = _precision3d(c, d["id"])
    res = st["result"]
    _p3d_report("mirrored copy", res)
    assert res["estimated"] and res["model"]["variant"] == "heavy" and res["model"]["model_sha256"] and res["mirror_used"]
    assert res["correction"] is None, res["correction"]
    assert all(s["flip_matched_fraction"] > 0.9 for s in res["sides"].values())
    rotations = res["event_rotations"]
    assert len(rotations["reference"]) == len(d["result"]["motion_events"]["reference"])
    assert len(rotations["performance"]) == len(d["result"]["motion_events"]["performance"])
    assert rotations["reference"] and rotations["performance"] and not rotations["coaching_validated"]
    assert all(o[turn]["value"] is None and o[turn]["unavailable_reason"]
               for side in ("reference", "performance") for o in rotations[side] for turn in ("torso_turn", "pelvis_turn"))
    assert len(res["replay"]["reference"]) == len(res["replay"]["times_s"]) == len(res["replay"]["performance"])
    ref_analysis = res["sides"]["reference"]["analysis_id"]
    assert c.get(f"/api/analyses/{ref_analysis}").json()["config"]["mode"] == "thorough"
    app_state["p3d_ref_analysis"] = ref_analysis

    # A different dancer against the same reference: the reference's analysis and 3D motion are reused.
    _prepare(c, v["crop5"], 0.0, 4.9, DANCER_5_IN_CROP, 0.4)
    d2 = _compare(c, p["id"], v["full"], v["crop5"], {"mirror": "off"})
    res2 = _precision3d(c, d2["id"])["result"]
    _p3d_report("dancer 4 vs dancer 5", res2)
    assert res2["sides"]["reference"]["analysis_id"] == ref_analysis and res2["sides"]["reference"]["motion_cached"]

    # Control 2: the same dancer (5) in the full frame and in a rescaled crop starting 0.5 s later.
    _prepare(c, v["full"], 0.5, 5.0, DANCER_5, 1.0)
    _prepare(c, v["crop5"], 0.4, 4.9, DANCER_5_IN_CROP, 0.4)
    d4 = _compare(c, p["id"], v["full"], v["crop5"], {"mirror": "off"})
    res4 = _precision3d(c, d4["id"])["result"]
    _p3d_report("same dancer, different framing", res4)
    assert res4["correction"] is None, res4["correction"]

    # Reopen after a restart: the saved 3D result and replay come back unchanged.
    app_state["client"].__exit__(None, None, None)
    _reset_singletons()
    client = TestClient(app_state["create_app"]())
    client.__enter__()
    app_state["client"] = client
    again = client.get(f"/api/comparisons/{d['id']}/precision3d").json()
    assert again["result"] == res and again["job"]["status"] == "completed"

    # No music clock (performance without audio): Precision 3D does not start.
    _prepare(client, v["full"], 0.5, 5.5, DANCER_4, 1.0)
    _prepare(client, v["crop5_silent"], 0.0, 4.9, DANCER_5_IN_CROP, 0.4)
    d3 = _compare(client, p["id"], v["full"], v["crop5_silent"], {"mirror": "auto"})
    r = client.post(f"/api/comparisons/{d3['id']}/precision3d")
    assert r.status_code == 409 and "music sync" in r.json()["error"]["message"].lower(), r.text
    assert client.get(f"/api/comparisons/{d3['id']}/precision3d").json()["ready"] is False


def test_precision3d_brief_occlusion_is_flagged_not_reported(app_state, clips, tmp_path_factory) -> None:
    """The same clip with the dancer's legs covered for 0.4 s: the covered frames are flagged and left
    out of the leg metrics, and no correction is invented from the occlusion."""
    require_model("mediapipe_pose_heavy")
    c, p, v = app_state["client"], app_state["project"], app_state["videos"]
    out = tmp_path_factory.mktemp("occl") / "occluded.mp4"
    enc = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"]
    _ffmpeg("-i", str(clips["full"]), "-vf", "drawbox=x=1215:y=655:w=190:h=190:color=black:t=fill:enable='between(t,2.0,2.4)'",
            *enc, "-c:a", "copy", str(out))  # fmt: skip
    occl = _upload(c, p["id"], out, "performance")
    _prepare(c, v["full"], 0.5, 5.0, DANCER_4, 1.0)
    _prepare(c, occl, 0.5, 5.0, DANCER_4, 1.0)
    d = _compare(c, p["id"], v["full"], occl, {"mirror": "off"})
    res = _precision3d(c, d["id"])["result"]
    _p3d_report("brief leg occlusion 2.0-2.4 s", res)
    assert res["correction"] is None, res["correction"]
    from app.core.config import get_settings
    from app.vision.motion3d import F_LOST, F_OCCLUDED, Motion3D
    from app.vision.pose.skeleton import J

    aid = res["sides"]["performance"]["analysis_id"]
    mo = Motion3D.load(get_settings().analysis_dir(p["id"], aid) / "motion3d.npz")
    w = (mo.timestamps >= 2.05) & (mo.timestamps < 2.35)
    flagged = (mo.flags[w] & (F_OCCLUDED | F_LOST)) > 0
    legs_valid = mo.valid[w][:, [J("left_ankle"), J("right_ankle"), J("left_knee"), J("right_knee")]].all(axis=1)
    print(f"   occluded span: {flagged.mean():.0%} of frames flagged, legs valid in {legs_valid.mean():.0%}")
    app_state["p3d_occlusion"] = {"flagged": float(flagged.mean()), "legs_valid": float(legs_valid.mean())}
    assert flagged.mean() >= 0.5 and legs_valid.mean() <= 0.5


def test_precision3d_finds_deliberate_changes_injected_into_real_motion(app_state) -> None:
    """Deliberate changes injected at one count (8-count 1, count 5) into the REAL estimated 3D motion
    of the Hiplet dancer, keeping its own noise and flip-test disagreement: a correction may only name
    that count, the changed body part and the right direction — or nothing, when the change does not
    stand out from the model's disagreement in this (frontal) view."""
    import numpy as np

    from app.analysis.compare3d import compare3d
    from app.core.config import get_settings
    from app.vision.motion3d import Motion3D, orient
    from app.vision.pose.skeleton import J

    aid = app_state.get("p3d_ref_analysis")
    if not aid:
        pytest.skip("needs test_precision3d_controls_cache_and_reopen in the same run")
    a = app_state["client"].get(f"/api/analyses/{aid}").json()
    ref = Motion3D.load(get_settings().analysis_dir(a["project_id"], aid) / "motion3d.npz")
    view = a["quality"]["camera_view"]["dominant"]
    grid = [float(t) for t in ref.timestamps[::2]]
    beats = [grid[0] + 0.5 * i for i in range(int((grid[-1] - grid[0]) / 0.5) + 2)]
    t0, t1 = beats[4], beats[5]  # 8-count 1, count 5
    leg = ref.segments["leg"]

    def inject(fn) -> Motion3D:  # noqa: ANN001
        out = {}
        for name in ("joints", "joints_orig", "joints_flip"):
            x = getattr(ref, name).copy()
            for k in np.flatnonzero((ref.timestamps >= t0) & (ref.timestamps < t1)):
                fn(x[k])
            out[name] = x
        pr, py, tr, ty = orient(out["joints"], ref.valid)
        return Motion3D(ref.timestamps, ref.frame_indices, out["joints"], ref.valid, pr, tr, py, ty, ref.floor_x_m, ref.depth_rel,
                        ref.flags, ref.segments, ref.meta, out["joints_orig"], out["joints_flip"])  # fmt: skip

    def deeper(p: np.ndarray) -> None:  # the feet come up relative to the hips: a deeper landing
        for s in ("left", "right"):
            p[J(f"{s}_knee")] += [0.0, 0.06 * leg / 0.9, 0.12]
            for n in ("ankle", "heel", "toe"):
                p[J(f"{s}_{n}")] += [0.0, 0.14 * leg / 0.9, 0.0]

    def reach(p: np.ndarray) -> None:  # the right arm straight forward (toward the dancer's front = +Z here)
        sh = p[J("right_shoulder")]
        p[J("right_elbow")] = sh + [0.0, -0.02, 0.27]
        p[J("right_wrist")] = sh + [0.0, -0.04, 0.53]

    def turn(p: np.ndarray) -> None:  # shoulders and arms turned 35 degrees to the dancer's left
        ang = np.radians(35)  # rotation about +Y: forward turns toward +X = the dancer's left (yaw + 35)
        rot = np.array([[np.cos(ang), 0, np.sin(ang)], [0, 1, 0], [-np.sin(ang), 0, np.cos(ang)]])
        for n in ("left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist"):
            p[J(n)] = rot @ p[J(n)]

    cases = {"landing": (deeper, {"landing_depth", "knee_bend_left", "knee_bend_right"}, "hips"),
             "reach": (reach, {"reach_forward_right", "elbow_ext_right"}, "right arm"),
             "turn": (turn, {"torso_turn"}, "upper body")}  # fmt: skip
    found = {}
    for name, (fn, metrics, _part) in cases.items():
        r = compare3d(ref, inject(fn), grid, grid, {"reference": view, "performance": view}, False, beats)
        cs = r["corrections"]
        print(f"\n[injected {name}] view={view} -> correction: {r['correction'] and r['correction']['text']}")
        for x in cs:
            print(f"   {x['where']} {x['metric']} {x['direction']} {x['reliability']} diff={x['difference']} unc={x['uncertainty']} score={x['score']}")
        for m in r["metrics"]:
            if m["key"] in metrics:
                print(f"   metric {m['key']}: {m['reliability']} flip_unc={m['uncertainty']} ({m['why']})")
        assert all(x["section"] == 0 and x["count"] == 5 for x in cs), "a correction outside the changed count"
        assert all(x["metric"] in metrics for x in cs), "a correction for a body part that was not changed"
        found[name] = cs[0] if cs else None
    lc = found["landing"]
    assert lc is not None, "the deeper landing (an image-plane change) was not found"
    assert lc["direction"] == ("less" if lc["metric"] == "landing_depth" else "more"), lc  # land higher / bend the knee less
    if found["reach"] is not None and found["reach"]["metric"] == "reach_forward_right":
        assert found["reach"]["direction"] == "more" and "right" in found["reach"]["action"]
    if found["turn"] is not None:
        assert found["turn"]["direction"] == "more" and "to your right" in found["turn"]["action"]
    app_state["p3d_injected"] = {k: (v["text"] if v else None) for k, v in found.items()}
