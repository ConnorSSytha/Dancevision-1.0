"""Hand-labelled windows on the local sample videos. Run with pytest -s to see the audit.

Each label is an approximate working-video event time judged from visible frames before looking
at detector output. Only the listed side and event type are scored inside each reviewed window.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from app.analysis.motion_events import HIPS, Samples, extract_events, label_and_pair
from app.core.config import get_settings
from app.schemas.comparison import PracticeData
from app.vision.pose.sequence import PoseSequence
from app.vision.pose.skeleton import J
from tests.conftest import require_model, require_sample, wait_for_job
from tests.test_analysis_engine import run
from tests.test_e2e_pipeline import _ffmpeg, _prepare, _upload

pytestmark = [pytest.mark.slow, pytest.mark.models]
ARM = "peak_elbow_extension"
FOOT = "possible_foot_plant"
LOW = "landing_low_point"
TOLERANCE_S = 0.12

# Times below are from the attributed source files. Entire recordings are held out.
CASES = {
    "hiplet": {
        "segment": (0.0, 4.7), "box": (1476, 506, 1675, 815), "select": 1.0,
        "windows": [
            (ARM, "left", 0.55, 3.04, (0.67, 1.18, 1.57, 2.10, 2.52, 2.92)),
            (FOOT, "right", 1.52, 2.95, (1.74, 2.57)),
            (LOW, "right", 1.67, 2.95, (1.84, 2.74)),
        ],
    },
    "kathak": {
        "segment": (9.5, 14.2), "box": (765, 545, 1040, 1079), "select": 10.0,
        "windows": [(ARM, "left", 10.65, 11.54, (11.04,))],
    },
    "whine_up": {
        "segment": (7.3, 11.0), "box": (82, 129, 168, 297), "select": 7.8,
        "windows": [
            (ARM, "right", 9.60, 10.15, (9.93,)),
            (FOOT, "right", 10.04, 10.48, (10.20,)),
        ],
        "occlusion": (8.55, 8.86),
    },
}


def _audit(seq: PoseSequence, case: dict, start: float) -> None:
    events, _, coverage = extract_events(seq, seq.start_s, seq.end_s)
    for kind, side, lo, hi, labels in case["windows"]:
        candidates = [e.time_s + start for e in events if e.kind == kind and e.side == side
                      and e.validity == "candidate" and lo <= e.time_s + start <= hi]
        errors = []
        for label in labels:
            if candidates:
                nearest = min(range(len(candidates)), key=lambda i: abs(candidates[i] - label))
                if abs(candidates[nearest] - label) <= TOLERANCE_S:
                    errors.append(candidates.pop(nearest) - label)
        mae = f"{1000 * np.mean(np.abs(errors)):.0f} ms" if errors else "n/a"
        signed = f"{1000 * np.mean(errors):+.0f} ms" if errors else "n/a"
        region, joints = {ARM: ("arm", ("shoulder", "elbow", "wrist")), FOOT: ("foot", ("heel", "toe")),
                          LOW: ("landing", ("heel", "toe"))}[kind]
        samples = Samples.from_sequence(seq, lo - start, hi - start)
        required = [J(f"{side}_{joint}") for joint in joints] + (HIPS if kind == LOW else [])
        seen = samples.coverage(required, samples.good[:, required].all(axis=1))
        print(f"{kind}/{side}: matched={len(errors)} missed={len(labels) - len(errors)} false={len(candidates)} "
              f"MAE={mae} bias={signed} window={seen.measurable_samples}/{seen.total_samples} "
              f"clip={coverage[f'{side}_{region}'].measurable_samples}/{seq.n_frames}")
    if "occlusion" in case:
        lo, hi = case["occlusion"]
        occluded = (seq.timestamps + start >= lo) & (seq.timestamps + start <= hi)
        print(f"occlusion: untracked={int((occluded & ~seq.detected).sum())}/{int(occluded.sum())}, "
              f"events={[(e.kind, round(e.time_s + start, 3)) for e in events if lo <= e.time_s + start <= hi]}")


def _audit_hiplet_controls(seq: PoseSequence) -> None:
    counts = PracticeData(beat_source="manual", count1_s=0, spacing_marker_s=0.5, spacing_beats=1)
    # Preserve the original observed landmarks and shift the take on an independently fixed clock.
    # A real dancer performing an early or late take is a separate validation still to do.
    lo, hi = 0.55, 3.04
    for shift in (0, -0.2, 0.2):
        performance = replace(seq, timestamps=seq.timestamps + shift).slice_time(0, None)
        expected_offset = seq.start_s - performance.start_s
        result = run(seq, performance, mirror="off", sync_offset_s=expected_offset)
        events = label_and_pair(result, counts)
        pairs = [p for p in events.pairs
                 if events.reference[p.reference_index].kind == ARM and events.reference[p.reference_index].side == "left"
                 and lo <= events.reference[p.reference_index].time_s <= hi]
        deltas = [p.timing_delta_s for p in pairs if p.timing_delta_s is not None]
        assert deltas and all(d == pytest.approx(shift, abs=0.001) for d in deltas)
        assert all(p.differences["elbow_angle"].delta == 0 for p in pairs)
        correct = sum(np.sign(d) == np.sign(shift) for d in deltas)
        print(f"Hiplet time shift {shift:+.2f} s: sign={correct}/{len(deltas)}, "
              f"MAE={1000 * np.mean(np.abs(np.array(deltas) - shift)):.0f} ms")


@pytest.mark.parametrize("clip", CASES)
def test_motion_event_footage_audit(client, sample_videos, tmp_path: Path, clip: str) -> None:
    require_model()
    case = CASES[clip]
    start, end = case["segment"]
    source = require_sample(sample_videos, clip)
    working = tmp_path / f"{clip}.mp4"
    _ffmpeg("-ss", str(start), "-i", str(source), "-t", str(end - start), "-c:v", "libx264",
            "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-an", str(working))
    project = client.post("/api/projects", json={"name": f"Motion event audit: {clip}"}).json()
    video = _upload(client, project["id"], working, "reference")
    _prepare(client, video, 0, video["duration_s"], case["box"], case["select"] - start)
    response = client.post(f"/api/videos/{video['id']}/analyses", json={})
    assert response.status_code == 201, response.text
    analysis = response.json()
    job = wait_for_job(client, analysis["job_id"], 180)
    assert job["status"] == "completed", job
    seq = PoseSequence.load(get_settings().analysis_dir(project["id"], analysis["id"]) / "pose.npz")
    assert seq.detected.any() and seq.meta["device"] == "cpu"
    print(f"\n{clip} (MediaPipe {seq.meta['variant']}, {seq.meta['device']}):")
    _audit(seq, case, start)
    if clip == "hiplet":
        _audit_hiplet_controls(seq)
