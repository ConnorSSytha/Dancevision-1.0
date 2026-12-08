#!/usr/bin/env python
"""Tracker benchmark: SAM 2.1 + MediaPipe Heavy versus SAM 3 + MediaPipe Heavy (Thorough Analysis).

Runs the real pose-analysis job through the API in an isolated data folder (the user's projects are
never touched; data/models is linked for the weights) on three cases:

* group_labeled — the hand-labeled Hiplet group crop of tests/test_leg_recovery_footage.py: a kick,
  the selected dancer's exit (frames 51-55) and return (59-72), an occlusion (104). Identity is
  checked at the labeled torsos; knee/ankle placement against the labeled joints.
* crossing — Hiplet 0.5-5.5 s at 1080p: dancer 3 crosses in front of dancer 2 from ~3.3 s. Both are
  analysed; a frame where the two tracks overlap (IoU >= 0.5) is a wrong-dancer switch.
* solo_download11 — a copy of the user's Download (11).mp4 (solo, wide trousers, jumps; the box-less
  analysis lost the dancer from 0.4 to 6.7 s) with the dancer box saved in its project.

Every tracker gets the identical clip, dancer selection, frame plan and MediaPipe Heavy settings;
the requests differ only in ``tracker``. Where SAM 3 cannot run, the "sam3" request runs its
recorded fallback (SAM 2.1 masks + the identity gate + Heavy) and is labelled as such. SAM 2.1 masks
are computed once per clip and dancer and reused by the fallback (no repeated inference); that time
is added back into the fallback's total.

usage: backend/.venv/bin/python scripts/benchmark_trackers.py --out data/benchmarks/sam3/<run> \
          [--cases group_labeled,crossing,solo_download11] [--trackers sam2,sam3] [--solo PATH]
Writes <out>/results.json and, per run, <out>/<case>/<run>/{pose.npz,guide.npz,analysis.json}.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

SOLO_DEFAULT = Path.home() / "Downloads" / "Download (11).mp4"
# The dancer box saved for Download (11) in the user's project "Sailor - Coconut" (read-only copy).
SOLO_SELECTION = {"time_s": 0.217, "method": "box", "box": [163.4, 282.3, 397.9, 906.6]}
DANCER_2 = [867.0, 559.0, 966.0, 822.0]  # tests/test_thorough.py, at 1.0 s
DANCER_3 = [1066.0, 525.0, 1216.0, 820.0]
RETURN_FRAME = 59  # group_labeled: first labeled frame with the selected dancer back in view


def _env(data: Path) -> None:
    os.environ["DANCEVISION_DATA_DIR"] = str(data)
    os.environ["DANCEVISION_VALIDATE_HARDWARE_ON_STARTUP"] = "false"
    data.mkdir(parents=True, exist_ok=True)
    models = data / "models"
    if not models.exists():
        models.symlink_to(ROOT / "data" / "models", target_is_directory=True)


def _ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


def _wait(client, job_id: str, timeout: float = 3600) -> dict:
    t0 = time.monotonic()
    while True:
        j = client.get(f"/api/jobs/{job_id}").json()
        if j["status"] in ("completed", "failed", "cancelled", "interrupted"):
            return j
        if time.monotonic() - t0 > timeout:
            raise TimeoutError(job_id)
        time.sleep(0.5)


def _upload(client, pid: str, path: Path, role: str = "reference") -> dict:
    with open(path, "rb") as f:
        v = client.post(f"/api/projects/{pid}/videos", files={"file": (path.name, f)}, data={"role": role}).json()
    assert _wait(client, v["ingest_job_id"], 600)["status"] == "completed", v
    return client.get(f"/api/videos/{v['id']}").json()


def _project_video(client, name: str, make_clip) -> dict:  # noqa: ANN001
    """The benchmark project's video, reused by a later phase (same working copy, same frames)."""
    for p in client.get("/api/projects").json():
        if p["name"] == name:
            videos = client.get(f"/api/projects/{p['id']}").json()["videos"]
            if videos and videos[0]["status"] == "ready":
                return videos[0]
    pid = client.post("/api/projects", json={"name": name}).json()["id"]
    return _upload(client, pid, make_clip())


class GuideTap:
    """Reuse SAM 2.1 masks per clip/dancer (in memory and in ``cache_dir``, so a later phase of the
    benchmark never repeats SAM 2.1 inference) and keep the guide each job actually used."""

    def __init__(self, cache_dir: Path) -> None:
        from app.vision import thorough

        self.thorough = thorough
        self.real_sam2, self.real_sam3 = thorough.follow_dancer, thorough.follow_dancer_sam3
        self.cache: dict[str, object] = {}
        self.cache_dir = cache_dir
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.last: dict = {}
        thorough.follow_dancer = self.sam2
        thorough.follow_dancer_sam3 = self.sam3

    def sam2(self, reader, frames, i0, box, fps, check, progress):  # noqa: ANN001
        import hashlib
        import pickle

        key = json.dumps([str(reader.path), len(frames), round(frames[0].time_s, 4), round(frames[-1].time_s, 4), i0,
                          [round(float(v), 1) for v in box]])  # fmt: skip
        path = self.cache_dir / f"sam2_{hashlib.sha1(key.encode()).hexdigest()[:16]}.pkl"
        reused = key in self.cache or path.is_file()
        if key not in self.cache:
            if path.is_file():
                self.cache[key] = pickle.loads(path.read_bytes())
            else:
                self.cache[key] = self.real_sam2(reader, frames, i0, box, fps, check, progress)
                path.write_bytes(pickle.dumps(self.cache[key]))
        res = copy.deepcopy(self.cache[key])
        self.last = {"guide": res, "reused_sam2": reused, "sam2_seconds": self.cache[key].seconds}  # type: ignore[attr-defined]
        return res

    def sam3(self, *args, **kwargs):  # noqa: ANN002, ANN003
        res = self.real_sam3(*args, **kwargs)  # raises where SAM 3 cannot run (the job falls back)
        self.last = {"guide": res, "reused_sam2": False, "sam2_seconds": None}
        return res


def _coverage(seq) -> dict:
    from app.vision.pose.skeleton import J

    W, H = seq.image_size
    xy = seq.kp2d
    inside = np.isfinite(xy).all(-1) & (xy[..., 0] >= 0) & (xy[..., 0] <= W) & (xy[..., 1] >= 0) & (xy[..., 1] <= H)
    rel = seq.detected[:, None] & (seq.conf2d >= 0.5) & inside
    idx = lambda *names: [J(n) for n in names]  # noqa: E731
    limbs = idx(*(f"{s}_{p}" for p in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle") for s in ("left", "right")))
    pct = lambda m: round(100.0 * float(np.mean(m)), 1)  # noqa: E731
    return {
        "present": pct(seq.detected), "body": pct(rel[:, idx("left_shoulder", "right_shoulder", "left_hip", "right_hip")].all(1)),
        "left_knee": pct(rel[:, J("left_knee")]), "right_knee": pct(rel[:, J("right_knee")]),
        "left_ankle": pct(rel[:, J("left_ankle")]), "right_ankle": pct(rel[:, J("right_ankle")]),
        "full_body": pct(rel[:, limbs].all(1)),
    }  # fmt: skip


def _gaps(analysis: dict) -> dict:
    gaps = analysis["quality"]["gaps"]
    longest = max((g["end_s"] - g["start_s"] for g in gaps), default=0.0)
    return {"count": len(gaps), "longest_s": round(longest, 3), "unresolved": len(analysis["quality"]["recovery"]["unresolved_gaps"])}


def _save_guide(path: Path, tap: GuideTap) -> None:
    g = tap.last.get("guide")
    if g is None:
        return
    keys = sorted(g.samples)
    present = np.array([g.samples[k] is not None for k in keys])
    first = next((s for s in g.samples.values() if s is not None), None)
    shape = first.mask.shape if first is not None else (1, 1)
    np.savez_compressed(
        path, keys=np.array(keys), present=present,
        box=np.array([g.samples[k].box if g.samples[k] is not None else np.full(4, np.nan) for k in keys], np.float32),
        flag=np.array([(g.samples[k].flag or "") if g.samples[k] is not None else "lost" for k in keys]),
        mask=np.array([g.samples[k].mask if g.samples[k] is not None else np.zeros(shape, bool) for k in keys]),
        engine=np.array(g.engine), stride=np.array(g.stride),
    )  # fmt: skip


def _analyse(client, tap: GuideTap, video: dict, tracker: str, out: Path) -> tuple[dict, object, dict]:
    from app.core.config import get_settings
    from app.vision.pose.sequence import PoseSequence

    tap.last = {}
    r = client.post(f"/api/videos/{video['id']}/analyses", json={"mode": "thorough", "tracker": tracker})
    assert r.status_code in (200, 201), r.text
    job = _wait(client, r.json()["job_id"])
    if job["status"] != "completed":
        raise RuntimeError(f"{tracker} analysis {job['status']}: {job.get('error')} {job.get('error_hint')}")
    a = client.get(f"/api/analyses/{r.json()['id']}").json()
    pose = get_settings().analysis_dir(a["project_id"], a["id"]) / "pose.npz"
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(pose, out / "pose.npz")
    _save_guide(out / "guide.npz", tap)
    (out / "analysis.json").write_text(json.dumps(a, indent=1))
    rec = a["quality"]["recovery"]
    reused = bool(tap.last.get("reused_sam2"))
    timing = {
        "processing_s": a["processing_time_s"], "mask_tracker_s": rec["sam_seconds"],
        "mask_tracker_reused": reused,
        "total_s": round(a["processing_time_s"] + (tap.last["sam2_seconds"] if reused else 0.0), 2),
        "recovery_s": rec["recovery_seconds"],
    }
    diag = {
        "tracker_requested": rec.get("tracker_requested"), "tracker_ran": rec["guide_used"],
        "fallback_reason": rec.get("tracker_fallback_reason"), "pose_model": rec.get("pose_model"),
        "pose_device": a["device"], "mask_device": rec.get("sam_device"), "identity_gate": rec.get("identity_gate"),
        "sam_flags": len(rec.get("sam_flags") or []), "job_result": job.get("result"),
    }  # fmt: skip
    return a, PoseSequence.load(pose), {"timing": timing, "diagnostics": diag}


def _reacquire_group(seq, torsos: dict) -> dict:
    """First frame after the exit whose pose is the selected dancer (torso within 65 px of the labeled
    target torso, interpolated between labeled frames 59, 66 and 72, and nearer than the other)."""
    from app.vision.pose.skeleton import J

    core = [J(f"{side}_{j}") for j in ("shoulder", "hip") for side in ("left", "right")]
    frames = {int(f): k for k, f in enumerate(seq.frame_indices)}
    labeled = [f for f in (59, 66, 72) if torsos[f][0] is not None]

    def expected(f: int) -> tuple[np.ndarray, np.ndarray]:
        lo = max([x for x in labeled if x <= f], default=labeled[0])
        hi = min([x for x in labeled if x >= f], default=labeled[-1])
        w = 0.0 if hi == lo else (f - lo) / (hi - lo)
        tgt = (1 - w) * np.array(torsos[lo][0]) + w * np.array(torsos[hi][0])
        oth = (1 - w) * np.array(torsos[lo][1]) + w * np.array(torsos[hi][1])
        return tgt, oth

    wrong = []
    for f in range(56, 73):
        k = frames.get(f)
        if k is None or not seq.detected[k]:
            continue
        c = np.nanmean(seq.kp2d[k, core], axis=0)
        tgt, oth = expected(f)
        td, od = float(np.linalg.norm(c - tgt)), float(np.linalg.norm(c - oth))
        if td < 65 and td + 15 < od:
            fps = 1.0 / float(seq.timestamps[1] - seq.timestamps[0])
            return {"frame": f, "after_return_frames": f - RETURN_FRAME, "after_return_s": round((f - RETURN_FRAME) / fps, 3), "wrong_before": wrong}
        if od < 55 and od + 15 < td:
            wrong.append(f)
    return {"frame": None, "after_return_frames": None, "after_return_s": None, "wrong_before": wrong}


def case_group(client, tap: GuideTap, trackers: list[str], out: Path, work: Path) -> dict:
    from tests.test_leg_recovery_footage import CLIPS, TORSOS
    from tests.test_thorough_model_benchmark import GROUP_EXTRA_TORSOS, _measure

    sample, start, duration, filters, box = CLIPS["group"]

    def make() -> Path:
        clip = work / "group_labeled.mp4"
        _ffmpeg("-ss", str(start), "-i", str(ROOT / "data" / "samples" / "hiplet_voa.webm"), "-t", str(duration), "-vf", filters,
                "-an", "-pix_fmt", "yuv420p", "-preset", "veryfast", str(clip))  # fmt: skip
        return clip

    video = _project_video(client, "Tracker benchmark: group (labeled)", make)
    client.patch(f"/api/videos/{video['id']}", json={"dancer_selection": {"time_s": 0.3, "method": "box", "box": box}})
    runs = {}
    for tracker in trackers:
        a, seq, extra = _analyse(client, tap, video, tracker, out / "group_labeled" / tracker)
        metrics, _errors = _measure(seq, "group")
        ids = list(metrics.pop("identity").values())
        runs[tracker] = {
            "analysis_id": a["id"], "coverage": _coverage(seq), "gaps": _gaps(a), **extra,
            "identity_at_labels": {k: ids.count(k) for k in ("target", "wrong", "no_pose", "uncertain")},
            "wrong_frames": [f for f, v in _measure(seq, "group")[0]["identity"].items() if v == "wrong"],
            "reacquire": _reacquire_group(seq, {**TORSOS, **GROUP_EXTRA_TORSOS}),
            "knees": metrics["knees"], "ankles": metrics["ankles"],
            "confident_misplacements": metrics["confident_misplacements"],
        }  # fmt: skip
    return {"clip": "Hiplet 5.0-10.9 s, crop 900x660, 20 fps (hand-labeled)", "frames": int(seq.n_frames), "runs": runs}


def case_crossing(client, tap: GuideTap, trackers: list[str], out: Path, work: Path) -> dict:
    def make() -> Path:
        clip = work / "hiplet_0_6.mp4"
        _ffmpeg("-i", str(ROOT / "data" / "samples" / "hiplet_voa.webm"), "-t", "6.5", "-c:v", "libx264", "-preset", "veryfast",
                "-crf", "20", "-c:a", "aac", str(clip))  # fmt: skip
        return clip

    video = _project_video(client, "Tracker benchmark: crossing", make)
    client.patch(f"/api/videos/{video['id']}", json={"trim_start_s": 0.5, "trim_end_s": 5.5})
    seqs: dict[tuple[str, str], object] = {}
    runs: dict[str, dict] = {t: {} for t in trackers}
    for name, box in (("dancer2", DANCER_2), ("dancer3", DANCER_3)):
        client.patch(f"/api/videos/{video['id']}", json={"dancer_selection": {"time_s": 1.0, "method": "box", "box": box}})
        for tracker in trackers:
            a, seq, extra = _analyse(client, tap, video, tracker, out / "crossing" / f"{tracker}_{name}")
            seqs[tracker, name] = seq
            runs[tracker][name] = {"analysis_id": a["id"], "coverage": _coverage(seq), "gaps": _gaps(a), **extra}
    for tracker in trackers:
        a, b = seqs[tracker, "dancer2"], seqs[tracker, "dancer3"]
        both = a.detected & b.detected
        ious = np.zeros(len(both))
        for k in np.flatnonzero(both):
            p, q = a.bbox[k], b.bbox[k]
            ix = max(0.0, min(p[2], q[2]) - max(p[0], q[0])) * max(0.0, min(p[3], q[3]) - max(p[1], q[1]))
            u = (p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]) - ix
            ious[k] = ix / u if u > 0 else 0.0
        switch = np.flatnonzero(ious >= 0.5)
        events = int(np.sum(np.diff(np.r_[-2, switch]) > 1)) if switch.size else 0
        runs[tracker]["switch_frames"] = [round(float(a.timestamps[k]), 3) for k in switch]
        runs[tracker]["switch_events"] = events
        runs[tracker]["max_track_iou"] = round(float(ious.max()), 3) if both.any() else None
    return {"clip": "Hiplet 0.5-5.5 s, 1920x1080, 29.97 fps; dancer 3 crosses in front of dancer 2 from ~3.3 s",
            "frames": int(a.n_frames), "runs": runs}  # fmt: skip


def case_solo(client, tap: GuideTap, trackers: list[str], out: Path, work: Path, solo: Path) -> dict:
    def make() -> Path:
        clip = work / "download11.mp4"
        shutil.copy2(solo, clip)
        return clip

    video = _project_video(client, "Tracker benchmark: solo (Download (11) copy)", make)
    client.patch(f"/api/videos/{video['id']}", json={"dancer_selection": SOLO_SELECTION})
    runs = {}
    for tracker in trackers:
        a, seq, extra = _analyse(client, tap, video, tracker, out / "solo_download11" / tracker)
        early = seq.timestamps < 7.0
        runs[tracker] = {
            "analysis_id": a["id"], "coverage": _coverage(seq), "gaps": _gaps(a), **extra,
            "present_0_7s": round(100.0 * float(np.mean(seq.detected[early])), 1),
            "identity_switch_suspects_s": a["quality"]["identity_switch_suspects_s"],
        }  # fmt: skip
    return {"clip": "copy of Download (11).mp4: 576x1024, 30 fps, 14.4 s, solo", "frames": int(seq.n_frames), "runs": runs}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cases", default="group_labeled,crossing,solo_download11")
    ap.add_argument("--trackers", default="sam2,sam3")
    ap.add_argument("--solo", type=Path, default=SOLO_DEFAULT)
    args = ap.parse_args()
    out = args.out.resolve()
    work = out / "clips"
    work.mkdir(parents=True, exist_ok=True)
    _env(out / "data")
    from fastapi.testclient import TestClient

    from app.main import create_app
    from app.vision.sam3_engine import sam3_status

    trackers = args.trackers.split(",")
    tap = GuideTap(out / "mask_cache")
    previous = json.loads((out / "results.json").read_text()) if (out / "results.json").is_file() else {"cases": {}}
    results: dict = {
        "phases": previous.get("phases", []) + [{"trackers": trackers, "cases": args.cases.split(","), "started": time.strftime("%Y-%m-%d %H:%M:%S")}],
        "meta": {
            "started": time.strftime("%Y-%m-%d %H:%M:%S"), "machine": f"{platform.machine()} {platform.platform()}",
            "git": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
            "git_dirty": bool(subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"], capture_output=True, text=True).stdout.strip()),
            "sam3": {k: v for k, v in sam3_status().items() if k in ("available", "reason", "pin", "verified_inference")},
            "note": "SAM 2.1 masks are computed once per clip and dancer and reused by the SAM 3 fallback; total_s adds that time back.",
        },
        "cases": {},
    }  # fmt: skip
    with TestClient(create_app()) as client:
        for case in args.cases.split(","):
            t0 = time.monotonic()
            print(f"== {case}", flush=True)
            if case == "group_labeled":
                results["cases"][case] = case_group(client, tap, trackers, out, work)
            elif case == "crossing":
                results["cases"][case] = case_crossing(client, tap, trackers, out, work)
            elif case == "solo_download11":
                if not args.solo.is_file():
                    results["cases"][case] = {"skipped": f"{args.solo} not found"}
                    continue
                results["cases"][case] = case_solo(client, tap, trackers, out, work, args.solo)
            # Merge with an earlier phase of the same benchmark (e.g. SAM 2.1 first, then SAM 3).
            merged = previous["cases"].get(case, {})
            runs = {**merged.get("runs", {}), **results["cases"][case].get("runs", {})}
            results["cases"][case] = {**merged, **results["cases"][case], "runs": runs,
                                      "wall_s": {**(merged.get("wall_s") if isinstance(merged.get("wall_s"), dict) else {}),
                                                 ",".join(trackers): round(time.monotonic() - t0, 1)}}  # fmt: skip
            (out / "results.json").write_text(json.dumps(results, indent=1, default=str))
        for case, data in previous["cases"].items():
            results["cases"].setdefault(case, data)
        (out / "results.json").write_text(json.dumps(results, indent=1, default=str))
    print(json.dumps(results, indent=1, default=str)[:6000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
