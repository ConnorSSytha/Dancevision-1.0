#!/usr/bin/env python3
"""Measure MediaPipe (CPU) 2D keypoint accuracy against human annotations + latency.

Ground truth: COCO 2017 val person keypoints, single-person images selected by
scripts/bench_data.py (>= 15 labelled keypoints, person >= 12 % of the image).

Metric: PCK@0.2 — a predicted keypoint is correct when it lies within 0.2 x the torso diameter
(distance between the annotated left shoulder and right hip; standard PCK torso normalisation)
of the annotation. Only the 12 limb/torso keypoints whose definitions are close in both
skeletons are scored (shoulders, elbows, wrists, hips, knees, ankles). Note: MediaPipe's hip
landmarks are defined differently from COCO's hips, so hip error includes a definition offset.

Usage: backend/.venv/bin/python scripts/benchmark_pose.py [--variant full] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.vision.pose.mediapipe_backend import MediaPipePoseBackend  # noqa: E402
from app.vision.pose.skeleton import COCO_17, MEDIAPIPE_33  # noqa: E402

SCORED = ("left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
          "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle")  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="full", choices=["lite", "full", "heavy"])
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    subset_path = ROOT / "data" / "benchmarks" / "coco" / "subset.json"
    if not subset_path.exists():
        print("Run scripts/bench_data.py first to fetch the COCO subset.")
        return 1
    import cv2

    subset = json.loads(subset_path.read_text())
    backend = MediaPipePoseBackend()
    backend.ensure_loaded(args.variant, "cpu")
    correct = {k: 0 for k in SCORED}
    total = {k: 0 for k in SCORED}
    errors = {k: [] for k in SCORED}
    latencies = []
    misses = 0
    for item in subset["items"]:
        img = cv2.cvtColor(cv2.imread(str(subset_path.parent / "images" / item["file"])), cv2.COLOR_BGR2RGB)
        t0 = time.perf_counter()
        poses = backend.detect(img, num_poses=1)
        latencies.append((time.perf_counter() - t0) * 1000)
        gt = np.array(item["keypoints"], float).reshape(17, 3)
        ls, rh = gt[COCO_17.index("left_shoulder")], gt[COCO_17.index("right_hip")]
        if ls[2] == 0 or rh[2] == 0:
            continue
        torso = float(np.hypot(*(ls[:2] - rh[:2])))
        for name in SCORED:
            g = gt[COCO_17.index(name)]
            if g[2] == 0:  # not labelled
                continue
            total[name] += 1
            if not poses:
                continue
            p = poses[0].image[MEDIAPIPE_33.index(name), :2]
            err = float(np.hypot(*(p - g[:2]))) / torso
            errors[name].append(err)
            correct[name] += err <= 0.2
        misses += not poses
    n_img = len(subset["items"])
    all_c, all_t = sum(correct.values()), sum(total.values())
    result = {
        "model": f"MediaPipe pose_landmarker_{args.variant} (CPU)",
        "images": n_img,
        "images_without_detection": misses,
        "pck@0.2_torso": round(all_c / all_t, 4),
        "per_joint_pck@0.2": {k: round(correct[k] / total[k], 3) for k in SCORED if total[k]},
        "median_error_torso_fraction": {k: round(float(np.median(v)), 3) for k, v in errors.items() if v},
        "latency_ms": {
            "median": round(float(np.median(latencies)), 1),
            "p90": round(float(np.percentile(latencies, 90)), 1),
            "note": "full image, IMAGE mode, includes person detection; first call excluded",
        },
    }
    result["latency_ms"]["median"] = round(float(np.median(latencies[1:])), 1)
    print(json.dumps(result, indent=2))
    if args.json:
        args.json.write_text(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
