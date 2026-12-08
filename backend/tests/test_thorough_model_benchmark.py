"""Compare the old and new Thorough defaults against manual labels on local footage."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from app.vision.pose.sequence import PoseSequence
from app.vision.sam2_guide import models_path, sam2_status
from tests.conftest import require_model, wait_for_job
from tests.test_leg_recovery_footage import LABELS, LANDMARKS, TORSOS, audit, upload_audit_clip
from tests.test_thorough import _pose_path

pytestmark = [pytest.mark.slow, pytest.mark.models]

# Extra hand labels locked from the source frames before comparing the two models. Anatomy is
# followed from the kick preparation and across the crossing. Clipped/obscured joints stay null.
GROUP_EXTRA_LABELS = {
    12: [(198, 451), (66, 451), (238, 555), (85, 574)],
    15: [(145, 406), (50, 448), (200, 470), (75, 563)],
    17: [None, None, None, (65, 550)],
    21: [None, None, None, (57, 544)],
    96: [(294, 428), (265, 420), (328, 481), (269, 520)],
    100: [None, (286, 425), None, (277, 515)],
    116: [(536, 436), (505, 430), (553, 508), (501, 512)],
}
GROUP_EXTRA_TORSOS = {
    12: ((118, 285), (48, 337)), 15: ((100, 265), (37, 326)),
    96: ((287, 291), (394, 235)), 100: ((310, 289), (389, 213)),
    116: ((502, 303), (284, 302)),
}
HIGH_VISIBILITY = 0.80
LARGE_ERROR_PX = 25


def _measure(seq: PoseSequence, name: str) -> tuple[dict, dict[tuple[int, int], float]]:
    labels, torsos = LABELS[name], TORSOS
    if name == "group":
        labels = {**labels, **GROUP_EXTRA_LABELS}
        torsos = {**torsos, **GROUP_EXTRA_TORSOS}
    result = audit(seq, name, labels=labels, torsos=torsos)
    errors = result.pop("errors")
    by_frame = {int(f): i for i, f in enumerate(seq.frame_indices)}
    high_errors = {(f, j): err for (f, j), err in errors.items()
                   if seq.conf2d[by_frame[f], LANDMARKS[j]] >= HIGH_VISIBILITY}
    for feature, joints in (("knees", (0, 1)), ("ankles", (2, 3))):
        measured = [err for (_, j), err in errors.items() if j in joints]
        high = [err for (_, j), err in high_errors.items() if j in joints]
        result[feature] = {
            "labels": sum(coords[j] is not None for coords in labels.values() for j in joints),
            "measured": len(measured),
            "mean_error_px": round(float(np.mean(measured)), 2) if measured else None,
            "confident_misplacements": sum(err > LARGE_ERROR_PX for err in high),
            "confident_measured": len(high),
        }
    result["confident_misplacements"] = [
        [f, seq.joint_names[LANDMARKS[j]], round(err, 1)] for (f, j), err in high_errors.items() if err > LARGE_ERROR_PX
    ]
    return result, errors


@pytest.mark.parametrize("name", ["solo", "group"])
def test_thorough_model_benchmark(client, sample_videos, tmp_path: Path, name: str) -> None:
    require_model()
    require_model("mediapipe_pose_heavy")
    ready, why = sam2_status()
    if not ready:
        pytest.skip(why)

    with (models_path() / "model.safetensors").open("rb") as weights:
        checkpoint = hashlib.file_digest(weights, "sha256").hexdigest()
    video = upload_audit_clip(client, sample_videos, tmp_path, name)
    url = f"/api/videos/{video['id']}/analyses"
    data = {}
    errors = {}
    # Reverse order between clips so the same model does not always run first.
    for variant in (("full", "heavy") if name == "solo" else ("heavy", "full")):
        body = {"mode": "thorough"}
        if variant == "full":
            body["variant"] = variant
        res = client.post(url, json=body)
        assert res.status_code == 201, res.text
        request = res.json()
        assert wait_for_job(client, request["job_id"], 900)["status"] == "completed"
        analysis = client.get(f"/api/analyses/{request['id']}").json()
        recovery = analysis["quality"]["recovery"]
        seq = PoseSequence.load(_pose_path(analysis))
        assert recovery["guide_used"] == "sam2" and analysis["config"]["processing_fps"] is None
        assert recovery["detector_calls_tracking"] >= video["frame_count"] == seq.n_frames
        np.testing.assert_array_equal(seq.frame_indices, np.arange(video["frame_count"]))
        assert seq.meta["model"] == f"pose_landmarker_{variant}.task"
        assert seq.meta["variant"] == analysis["config"]["variant"] == variant
        assert analysis["model_name"] == f"MediaPipe pose_landmarker_{variant}"
        assert analysis["device"] == seq.meta["device"] == "cpu"
        if variant == "heavy":
            assert recovery["heavy_retries"] == 0
        metrics, errors[variant] = _measure(seq, name)
        metrics.update(
            seconds=analysis["processing_time_s"], sam_seconds=recovery["sam_seconds"],
            retry_seconds=recovery["recovery_seconds"], heavy_retries=recovery["heavy_retries"],
            pose_device=analysis["device"], sam_device=recovery["sam_device"],
        )
        data[variant] = analysis
        print(f"\n{name}/{variant} SAM SHA-256 {checkpoint} {json.dumps(metrics)}", flush=True)
    assert data["full"]["id"] != data["heavy"]["id"]
    for field in ("recovery", "segment", "dancer_selection"):
        assert data["full"]["config"][field] == data["heavy"]["config"][field]
    repeated = client.post(url, json={"mode": "thorough"})
    assert repeated.status_code == 200 and repeated.json()["id"] == data["heavy"]["id"]
    for feature, joints in (("knees", (0, 1)), ("ankles", (2, 3))):
        left, right = errors["full"], errors["heavy"]
        common = sorted(key for key in left.keys() & right.keys() if key[1] in joints)
        assert common
        print(f"\n{name}/{feature} shared N={len(common)} "
              f"Full={np.mean([left[k] for k in common]):.2f} px "
              f"Heavy={np.mean([right[k] for k in common]):.2f} px", flush=True)
