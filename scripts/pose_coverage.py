#!/usr/bin/env python
"""Pose coverage report: run the real pose-analysis job (through the API, in an isolated data
folder — the user's data is never touched) on movement-case fixtures and report fixed coverage
metrics for the standard mode and Thorough Analysis (IMAGE and VIDEO running modes).

Metric definitions (fixed before measuring; identical for every mode):
* Evaluation frames E: every frame of the normalised working video inside the analysed range.
  Same E and denominator |E| for every mode; frames a mode did not analyse count as not covered.
* Dancer present: a pose is attributed to the selected dancer (status tracked or low_confidence).
* Reliable joint: present AND confidence >= 0.5 (the comparison engine's threshold,
  backend/app/analysis/signal.py MIN_CONF) AND the landmark lies inside the image.
* Knee / ankle coverage: frames where that joint is reliable / |E| (left and right separately).
* Full-body coverage: frames where all 12 limb joints (shoulders, elbows, wrists, hips, knees,
  ankles) are reliable / |E|.
* Unresolved gaps: maximal runs of frames in E without the dancer (count, seconds).
* Confirmed identity switches: frames whose attributed pose belongs to someone else, checked
  against ground truth — synthetic intruder: the dancer is fully covered by the intruder in
  [1.65, 2.23] s, so any pose there is the intruder; synthetic occlusion: the dancer stands still in
  a known region; two-dancer clip: the two selected dancers' tracks must never coincide (IoU >= 0.5).
  Tracker warnings (ambiguous frames, identity-switch suspects) are reported separately.
* Runtime: the analysis job's processing time on this machine (wall seconds) and frames/s.

usage:
  backend/.venv/bin/python scripts/pose_coverage.py --fixtures DIR [--cases a,b] \
      [--modes standard,thorough,thorough-video] [--out report.json]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

PORTRAIT_MOVES = {  # frame indices of the user's 30 fps portrait clip (inspected visually)
    "kick": list(range(176, 197)) + list(range(232, 247)) + list(range(430, 463)),
    "turn": list(range(208, 232)),
    "crossed_legs": list(range(394, 415)),
}
KATHAK_BOX = [982.0, 525.0, 1266.0, 1062.0]  # 1920x1080 base, dancer stands still
CASES: dict[str, dict] = {
    "portrait_box_ref": {"file": "portrait_jt.mp4", "select": (0.0, [140.5, 340.8, 408.8, 976.5]), "moves": PORTRAIT_MOVES,
                         "about": "user's portrait clip, reference dancer box (kicks, turn, crossed legs; wide trousers)"},
    "portrait_box_perf": {"file": "portrait_jt.mp4", "select": (0.0, [132.4, 332.8, 430.8, 952.5]), "moves": PORTRAIT_MOVES,
                          "about": "user's portrait clip, performance dancer box"},
    "portrait_nobox": {"file": "portrait_jt.mp4", "select": None, "moves": PORTRAIT_MOVES, "about": "user's portrait clip, no box"},
    "kathak_turns": {"file": "kathak_turns.mp4", "select": (0.0, "auto"), "about": "Kathak spins (turns, back views, flaring skirt)"},
    "occlusion": {"file": "occlusion_synth.mp4", "select": (0.0, KATHAK_BOX), "gt": "static",
                  "about": "brief occlusion: full body 1.0-1.4 s, lower body 2.4-2.9 s (synthetic)"},
    "intruder_same": {"file": "intruder_same.mp4", "select": (0.0, KATHAK_BOX), "gt": "intruder",
                      "about": "another dancer (same costume) enters and covers the dancer 1.6-2.3 s (synthetic)"},
    "intruder_recolored": {"file": "intruder_recolored.mp4", "select": (0.0, KATHAK_BOX), "gt": "intruder",
                           "about": "another dancer (different colours) enters and covers the dancer (synthetic)"},
    "hiplet_crossing": {"file": "hiplet_crossing.mp4", "select": (1.0, [867.0, 559.0, 966.0, 822.0]),
                        "pair": (1.0, [1066.0, 525.0, 1216.0, 820.0]), "gt": "pair",
                        "about": "six dancers; dancer 3 crosses in front of the selected dancer 2 from ~3.3 s"},
    "portrait_kicks_60fps": {"file": "portrait_kicks_60fps.mp4", "select": (0.0, "auto"), "about": "portrait 5.5-8.5 s at 60 fps (leg lift, sweep kick)"},
    "kathak_60fps": {"file": "kathak_60fps.mp4", "select": (0.0, [v * 2 / 3 for v in KATHAK_BOX]), "about": "Kathak at 1280x720, 60 fps"},
}
J = {n: i for i, n in enumerate((
    "nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder", "left_elbow",
    "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle",
    "right_ankle", "left_heel", "right_heel", "left_toe", "right_toe"))}  # fmt: skip
LIMB12 = [J[f"{s}_{p}"] for p in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle") for s in ("left", "right")]
TORSO4 = [J["left_shoulder"], J["right_shoulder"], J["left_hip"], J["right_hip"]]
MIN_CONF = 0.5


def _env(data: Path) -> None:
    os.environ["DANCEVISION_DATA_DIR"] = str(data)
    os.environ["DANCEVISION_VALIDATE_HARDWARE_ON_STARTUP"] = "false"
    models = data / "models"
    if not models.exists():
        models.symlink_to(ROOT / "data" / "models", target_is_directory=True)


def _wait(client, job_id: str, timeout: float = 1800) -> dict:
    t0 = time.monotonic()
    while True:
        j = client.get(f"/api/jobs/{job_id}").json()
        if j["status"] in ("completed", "failed", "cancelled", "interrupted"):
            return j
        if time.monotonic() - t0 > timeout:
            raise TimeoutError(job_id)
        time.sleep(0.5)


def _auto_box(working: Path, video: dict, t: float) -> list[float]:
    """Largest person on the full frame at t (documented fallback when no box was measured)."""
    from app.services.frames import FrameReader, plan_frames
    from app.vision.pose.mediapipe_backend import MediaPipePoseBackend
    from app.vision.registry import get_registry

    backend = get_registry().get("mediapipe_pose")
    assert isinstance(backend, MediaPipePoseBackend)
    backend.ensure_loaded("full", "cpu")
    fps, w, h = float(video["fps"]), int(video["width"]), int(video["height"])
    frames = plan_frames(fps, int(video["frame_count"]), t, t + 1.5 / fps, None)
    rgb = next(iter(FrameReader(working, w, h, fps).iter_frames(frames[:1])))[1]
    poses = backend.detect(rgb, num_poses=4)
    if not poses:
        raise RuntimeError(f"nobody found at {t} s in {working}")
    boxes = [p.box(0.0) for p in poses]
    b = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    return [round(float(v), 1) for v in (max(0, b[0]), max(0, b[1]), min(w, b[2]), min(h, b[3]))]


def _metrics(poses: dict, eval_frames: np.ndarray, fps: float, moves: dict | None) -> dict:
    W, H = poses["image_width"], poses["image_height"]
    pos = {int(f): k for k, f in enumerate(poses["frame_indices"])}
    n = len(eval_frames)
    present = np.zeros(n, bool)
    rel = np.zeros((n, 21), bool)
    for e, f in enumerate(eval_frames):
        k = pos.get(int(f))
        if k is None or not poses["detected"][k]:
            continue
        present[e] = True
        for j, xy in enumerate(poses["kp2d"][k]):
            if xy is not None and poses["conf2d"][k][j] >= MIN_CONF and 0 <= xy[0] <= W and 0 <= xy[1] <= H:
                rel[e, j] = True
    gaps, i = [], 0
    while i < n:
        if present[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and not present[j + 1]:
            j += 1
        gaps.append((int(eval_frames[i]), int(eval_frames[j])))
        i = j + 1
    out = {
        "E": n,
        "present": round(float(present.mean()), 4),
        "left_knee": round(float(rel[:, J["left_knee"]].mean()), 4),
        "right_knee": round(float(rel[:, J["right_knee"]].mean()), 4),
        "left_ankle": round(float(rel[:, J["left_ankle"]].mean()), 4),
        "right_ankle": round(float(rel[:, J["right_ankle"]].mean()), 4),
        "full_body": round(float(rel[:, LIMB12].all(axis=1).mean()), 4),
        "torso": round(float(rel[:, TORSO4].all(axis=1).mean()), 4),
        "gaps_n": len(gaps),
        "gaps_s": round(sum((b - a + 1) / fps for a, b in gaps), 2),
        "longest_gap_s": round(max(((b - a + 1) / fps for a, b in gaps), default=0.0), 2),
    }
    if moves:
        idx = {int(f): e for e, f in enumerate(eval_frames)}
        out["moves"] = {}
        for name, frames in moves.items():
            es = [idx[f] for f in frames if f in idx]
            if es:
                out["moves"][name] = {
                    "n": len(es),
                    "present": round(float(present[es].mean()), 3),
                    "knees": round(float(rel[es][:, [J["left_knee"], J["right_knee"]]].all(axis=1).mean()), 3),
                    "ankles": round(float(rel[es][:, [J["left_ankle"], J["right_ankle"]]].all(axis=1).mean()), 3),
                    "full_body": round(float(rel[es][:, LIMB12].all(axis=1).mean()), 3),
                }
    return out


def _torso_centres(poses: dict) -> list[tuple[float, float] | None]:
    out = []
    for k, kp in enumerate(poses["kp2d"]):
        pts = [kp[j] for j in TORSO4 if kp[j] is not None]
        out.append(tuple(np.mean(pts, axis=0)) if poses["detected"][k] and len(pts) == 4 else None)
    return out


def _intruder_x(t: float) -> float:
    """Left edge of the intruder panel (build_fixtures.sh)."""
    if t < 0.3:
        return 1920.0
    if t < 1.8:
        return 1920 - (t - 0.3) / 1.5 * 920
    if t < 2.1:
        return 1000.0
    if t < 3.4:
        return 1000 + (t - 2.1) / 1.3 * 920
    return 1920.0


def _switches(case: dict, poses: dict, pair_poses: dict | None) -> tuple[int, list[float]]:
    """Confirmed identity switches (frames) from ground truth, with their times."""
    gt = case.get("gt")
    ts = poses["timestamps"]
    bad: list[float] = []
    if gt in ("static", "intruder"):
        x1, y1, x2, y2 = 930, 450, 1320, 1080
        cx_dancer = (KATHAK_BOX[0] + KATHAK_BOX[2]) / 2
        for k, c in enumerate(_torso_centres(poses)):
            if c is None:
                continue
            t = ts[k]
            if gt == "intruder" and 1.65 <= t <= 2.23:
                bad.append(t)  # the dancer is fully covered: any attributed pose is the intruder
            elif not (x1 <= c[0] <= x2 and y1 <= c[1] <= y2):
                bad.append(t)
            elif gt == "intruder":
                xi = _intruder_x(t) + 1329 - cx_dancer
                if abs(c[0] - xi) + 60 < abs(c[0] - cx_dancer):
                    bad.append(t)
    elif gt == "pair" and pair_poses is not None:
        for k, (a, b) in enumerate(zip(poses["bbox"], pair_poses["bbox"], strict=False)):
            if a and b:
                ix = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
                u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix
                if u > 0 and ix / u >= 0.5:
                    bad.append(ts[k])
    return len(bad), [round(t, 3) for t in bad[:10]]


def run(args: argparse.Namespace) -> dict:
    data = Path(args.data_dir or tempfile.mkdtemp(prefix="dv_pose_cov_"))
    data.mkdir(parents=True, exist_ok=True)
    _env(data)
    from fastapi.testclient import TestClient

    from app.main import create_app
    from app.vision import analysis_service, thorough

    fixtures = Path(args.fixtures)
    names = [c for c in (args.cases.split(",") if args.cases else CASES)]
    modes = args.modes.split(",")
    report: dict = {"definitions": __doc__.split("Metric definitions")[1].split("usage:")[0].strip(), "cases": {}}
    with TestClient(create_app()) as client:
        project = client.post("/api/projects", json={"name": "pose coverage"}).json()
        uploaded: dict[str, dict] = {}
        for name in names:
            case = CASES[name]
            path = fixtures / case["file"]
            if case["file"] not in uploaded:
                with open(path, "rb") as f:
                    r = client.post(f"/api/projects/{project['id']}/videos", files={"file": (path.name, f)}, data={"role": "reference"})
                assert r.status_code == 201, r.text
                assert _wait(client, r.json()["ingest_job_id"])["status"] == "completed"
                uploaded[case["file"]] = client.get(f"/api/videos/{r.json()['id']}").json()
            video = uploaded[case["file"]]
            fps = float(video["fps"])
            eval_frames = np.arange(int(video["frame_count"]))
            entry: dict = {"about": case["about"], "fixture": case["file"], "fps": fps, "size": [video["width"], video["height"]], "modes": {}}

            def analyse(sel: tuple | None, mode: str, video=video, entry=entry) -> tuple[dict, dict]:
                patch: dict = {"clear_trim": True}
                if sel is None:
                    patch["clear_dancer_selection"] = True
                else:
                    t, box = sel
                    if box == "auto":
                        box = _auto_box(data / "projects" / project["id"] / "videos" / video["id"] / "working.mp4", video, t)
                        entry["auto_box"] = box
                    patch["dancer_selection"] = {"time_s": t, "method": "box", "box": box}
                assert client.patch(f"/api/videos/{video['id']}", json=patch).status_code == 200
                body = {"mode": "standard" if mode == "standard" else "thorough"}
                saved = dict(thorough.DEFAULT_RECOVERY)
                saved_status = analysis_service.sam2_status
                if mode == "thorough-video":
                    thorough.DEFAULT_RECOVERY["running_mode"] = "VIDEO"
                if mode in ("thorough-nosam", "thorough-video"):
                    analysis_service.sam2_status = lambda: (False, "disabled for this comparison run")
                try:
                    r = client.post(f"/api/videos/{video['id']}/analyses", json=body)
                finally:
                    thorough.DEFAULT_RECOVERY.clear()
                    thorough.DEFAULT_RECOVERY.update(saved)
                    analysis_service.sam2_status = saved_status
                assert r.status_code in (200, 201), r.text
                a = r.json()
                if a["status"] != "completed":
                    j = _wait(client, a["job_id"])
                    assert j["status"] == "completed", j
                a = client.get(f"/api/analyses/{a['id']}").json()
                p = client.get(f"/api/analyses/{a['id']}/poses", params={"include_3d": False}).json()
                return a, p

            for mode in modes:
                a, p = analyse(case.get("select"), mode)
                pair = analyse(case["pair"], mode)[1] if case.get("pair") else None
                m = _metrics(p, eval_frames, fps, case.get("moves"))
                n_sw, sw_t = _switches(case, p, pair)
                q = a["quality"]
                rec = q.get("recovery") or {}
                m.update({
                    "confirmed_switch_frames": n_sw if case.get("gt") else None,
                    "confirmed_switch_times": sw_t,
                    "tracker_warnings": {"ambiguous_frames": q["frame_status_counts"].get("ambiguous", 0),
                                         "identity_switch_suspects": len(q.get("identity_switch_suspects_s") or [])},
                    "runtime_s": a["processing_time_s"],
                    "frames_processed": a["frames_processed"],
                    "fps": round(a["frames_processed"] / a["processing_time_s"], 1) if a["processing_time_s"] else None,
                    "recovery": {k: rec.get(k) for k in ("guide_used", "guide_reason", "guided_frames", "sam_samples", "sam_seconds",
                                                         "weak_frames", "frames_retried", "recovered_frames", "recovered_leg_frames",
                                                         "heavy_retries", "heavy_recovered", "retry_outcomes", "detector_calls")} | {"sam_flags": len(rec.get("sam_flags") or [])} if rec else None,
                    "unresolved": [(g["start_s"], g["end_s"], g["reason"]) for g in (rec.get("unresolved_gaps") or [])][:8],
                })  # fmt: skip
                entry["modes"][mode] = m
                print(f"{name:22s} {mode:15s} present {m['present']:.3f} knees L/R {m['left_knee']:.3f}/{m['right_knee']:.3f} "
                      f"ankles L/R {m['left_ankle']:.3f}/{m['right_ankle']:.3f} full {m['full_body']:.3f} gaps {m['gaps_n']} "
                      f"({m['gaps_s']} s, longest {m['longest_gap_s']} s) switches {m['confirmed_switch_frames']} warn {m['tracker_warnings']} "
                      f"{m['runtime_s']} s", flush=True)  # fmt: skip
            report["cases"][name] = entry
            if args.out:
                Path(args.out).write_text(json.dumps(report, indent=1))
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fixtures", required=True, help="folder with the fixture clips (see CASES)")
    ap.add_argument("--cases", default="", help="comma-separated subset of: " + ",".join(CASES))
    ap.add_argument("--modes", default="standard,thorough", help="standard, thorough (SAM 2 when available), thorough-nosam, thorough-video")
    ap.add_argument("--data-dir", default="", help="isolated data folder (default: a new temp folder)")
    ap.add_argument("--out", default="", help="write the JSON report here")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
