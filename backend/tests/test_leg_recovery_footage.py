"""Local annotated audit for Thorough leg recovery. Run with pytest -s to print the metrics."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from app.vision.leg_recovery import LEG_NAMES, LegReview
from app.vision.pose.sequence import PoseSequence
from app.vision.pose.skeleton import J
from tests.conftest import require_model, require_sample, wait_for_job
from tests.test_e2e_pipeline import _ffmpeg, _upload
from tests.test_thorough import _pose_path

pytestmark = [pytest.mark.slow, pytest.mark.models]

# Approximate image-pixel joint centres, hand-labelled from the 20 fps clips before judging model
# coordinates. Order is anatomical left knee, right knee, left ankle, right ankle. Hidden, clipped,
# or ambiguous joints have no position label. Frame numbers are on the resulting working videos.
LABELS = {
    "solo": {
        3: [(327, 477), (135, 506), (374, 615), (171, 622)],
        12: [(283, 504), (195, 511), (367, 615), (187, 618)],
        18: [(339, 470), (144, 508), (393, 611), (172, 620)],
        27: [(295, 504), (174, 508), (375, 616), (182, 620)],
        33: [(345, 481), (135, 507), (406, 612), (173, 620)],
        42: [(363, 484), (137, 512), (406, 617), (177, 620)],
    },
    "group": {
        6: [(217, 444), (99, 448), (250, 543), (62, 540)],
        66: [(70, 437), None, (64, 548), None],
        72: [None, None, (77, 559), (115, 547)],
        90: [(250, 440), (228, 433), (225, 524), (263, 519)],
        99: [None, (283, 420), None, (275, 523)],
        113: [(501, 444), (469, 436), None, (485, 518)],
    },
}
# Target torso followed by the nearest other visible torso, where one can be identified. These
# labels include the kick (17–21), exit (51–55), return (59–72), and occlusion (104).
TORSOS = {
    6: ((173, 285), (65, 334)),
    17: ((97, 235), (48, 310)),
    19: ((98, 218), (43, 319)),
    21: ((100, 225), (26, 310)),
    51: (None, (58, 321)),
    53: (None, (57, 323)),
    55: (None, (54, 319)),
    59: ((25, 213), (48, 318)),
    66: ((61, 260), (16, 336)),
    72: ((113, 264), (39, 318)),
    90: ((246, 293), (433, 206)),
    99: ((312, 282), (403, 162)),
    104: (None, (382, 200)),
    113: ((463, 306), (341, 327)),
}
CLIPS = {
    "solo": ("stanky_leg", 5.45, 2.5, "scale=540:960,fps=20", [75, 40, 440, 700]),
    "group": ("hiplet", 5.0, 5.9, "crop=900:660:865:300,fps=20", [18, 130, 315, 625]),
}
LANDMARKS = [J(name) for name in LEG_NAMES]
CORE = [J(f"{side}_{joint}") for joint in ("shoulder", "hip") for side in ("left", "right")]


def audit(seq: PoseSequence, name: str, *, labels: dict | None = None, torsos: dict | None = None) -> dict:
    """Coverage over all frames. Human placement and identity metrics use a fixed reviewed subset."""
    points = seq.kp2d[:, LANDMARKS]
    valid = (seq.conf2d[:, LANDMARKS] >= 0.5) & seq.detected[:, None] & np.isfinite(points).all(axis=-1)
    frames = {int(f): k for k, f in enumerate(seq.frame_indices)}
    identity = {}
    if name == "group":
        for f, (target, other) in (TORSOS if torsos is None else torsos).items():
            k = frames[f]
            if not seq.detected[k]:
                identity[f] = "no_pose"
                continue
            center = seq.kp2d[k, CORE].mean(axis=0)
            td = np.linalg.norm(center - target) if target is not None else np.inf
            od = np.linalg.norm(center - other)
            if od < 55 and od + 15 < td:
                identity[f] = "wrong"
            elif td < 65 and td + 15 < od:
                identity[f] = "target"
            else:
                identity[f] = "uncertain"
    errors: dict[tuple[int, int], float] = {}
    swap = {"knees": [0, 0], "ankles": [0, 0]}
    swaps = set()
    labelled_recovered = []
    recovered = seq.raw.get("leg_retry_recovered", np.zeros_like(valid))
    for f, coords in (LABELS[name] if labels is None else labels).items():
        k = frames[f]
        if name == "group" and identity[f] != "target":
            continue
        for j, xy in enumerate(coords):
            if xy is None or not valid[k, j]:
                continue
            error = float(np.linalg.norm(points[k, j] - xy))
            errors[f, j] = error
            if recovered[k, j]:
                labelled_recovered.append(error)
        for label, i in (("knees", 0), ("ankles", 2)):
            a, b = coords[i:i + 2]
            if (a is None or b is None or not valid[k, i:i + 2].all()
                    or np.linalg.norm(np.array(a) - b) < 25):
                continue
            swapped = np.linalg.norm(points[k, i] - b) + np.linalg.norm(points[k, i + 1] - a)
            crossed = swapped + 15 < errors[f, i] + errors[f, i + 1]
            swap[label][0] += int(crossed)
            swap[label][1] += 1
            if crossed:
                swaps.add(f)
    return {
        "frames": seq.n_frames, "coverage": valid.sum(axis=0).tolist(),
        "identity": identity, "swaps": swap, "swap_frames": sorted(swaps), "errors": errors,
        "retry_annotations": recovered.sum(axis=0).tolist(),
        "labelled_recovered": labelled_recovered,
    }


def upload_audit_clip(client, sample_videos, tmp_path: Path, name: str) -> dict:
    sample, start, duration, filters, box = CLIPS[name]
    source = require_sample(sample_videos, sample)
    clip = tmp_path / f"{name}.mp4"
    _ffmpeg("-ss", str(start), "-i", str(source), "-t", str(duration), "-vf", filters, "-an",
            "-pix_fmt", "yuv420p", "-preset", "veryfast", str(clip))
    pid = client.post("/api/projects", json={"name": f"Thorough audit ({name})"}).json()["id"]
    video = _upload(client, pid, clip, "reference")
    selection = {"time_s": 0.3, "method": "box", "box": box}
    assert client.patch(f"/api/videos/{video['id']}", json={"dancer_selection": selection}).status_code == 200
    return video


@pytest.mark.parametrize(("name", "inject"), [("solo", False), ("group", False), ("solo", True)],
                         ids=["solo", "group", "solo-perturbed-knee"])
def test_thorough_recovery_labeled_footage(client, sample_videos, tmp_path: Path, monkeypatch, name: str, inject: bool) -> None:
    from app.vision.sam2_guide import sam2_status

    require_model()
    ready, why = sam2_status()
    if not ready:
        pytest.skip(why)
    if inject:
        # Exercise the real SAM mask and both retry crops with a controlled first-pass outlier.
        # Candidate MediaPipe predictions and manual labels are untouched.
        original_init = LegReview.__init__

        def perturb(self, image, present, times, width, height, guide, boxes):
            assert present[18] and image[18, 25, 3] > 0.85
            image[18, 25, [0, 3]] = [width - 45, 0.62]
            original_init(self, image, present, times, width, height, guide, boxes)

        monkeypatch.setattr(LegReview, "__init__", perturb)
    video = upload_audit_clip(client, sample_videos, tmp_path, name)
    video_url = f"/api/videos/{video['id']}"
    res = client.post(f"{video_url}/analyses", json={"mode": "thorough", "variant": "full"})
    assert res.status_code == 201, res.text
    assert wait_for_job(client, res.json()["job_id"], 900)["status"] == "completed"
    aid = res.json()["id"]
    analysis = client.get(f"/api/analyses/{aid}").json()
    summary = analysis["quality"]["recovery"]
    assert summary["guide_used"] == "sam2" and summary["joint_recovery_version"] == 1
    seq = PoseSequence.load(_pose_path(analysis))
    result = audit(seq, name)
    api = client.get(f"/api/analyses/{aid}/poses", params={"include_recovery": "true", "stride": 2})
    assert api.status_code == 200, api.text
    evidence = api.json()["recovery_evidence"]
    body = api.json()
    by_frame = dict(zip(body["frame_indices"], body["kp2d"], strict=True))
    for entry in evidence:
        assert entry["frame_index"] % 2 == 0
        if entry["recovered_joints"]:
            assert entry["attempted"]
            assert entry["retry_model"] and entry["retry_crop"] and len(entry["retry_box"]) == 4
        for joint in entry["uncertain_joints"]:
            assert by_frame[entry["frame_index"]][J(joint)] is None
    if name == "group":
        assert result["identity"][51] == result["identity"][53] == result["identity"][55] == "no_pose"
        assert result["identity"][72] == "target"
        assert "wrong" not in result["identity"].values()
    if inject:
        point = next(entry for entry in evidence if entry["frame_index"] == 18)
        assert "outside_mask" in point["reasons"]["left_knee"]
        assert point["recovered_joints"] == ["left_knee"]
        error = result["errors"][18, 0]
        assert error < 25 and np.isnan(seq.kp3d[18, J("left_knee")]).all()
        print(f"\nControlled knee outlier on solo footage: replacement error {error:.1f} px ({point['retry_crop']}).")
    errors = result.pop("errors")
    result.update(seconds=analysis["processing_time_s"], retry_seconds=summary["recovery_seconds"], sam_device=summary["sam_device"])
    print(f"\n{name} {json.dumps(result)} placement_mean_px={np.mean(list(errors.values())) if errors else None}")
