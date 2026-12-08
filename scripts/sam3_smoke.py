#!/usr/bin/env python
"""SAM 3 smoke test: one real SAM 3 run through DanceVision's own runner, on a labeled sample clip.

Needs the SAM 3 runtime (Linux + NVIDIA GPU, `make sam3-setup`, the gated checkpoint) and the sample
clips (`make samples`). The clip is the hand-labeled Hiplet group crop the Thorough tests use
(tests/test_leg_recovery_footage.py: 5.0-10.9 s, 900x660 crop, 20 fps, selected dancer box at 0.3 s),
with the dancer's exit (frames 51-55) and return (59-72). Writes a mask sheet and, on success, marks
the runtime as verified (data/engines/sam3/runtime.json: smoke_test_passed).

usage: backend/.venv/bin/python scripts/sam3_smoke.py [--out data/benchmarks/sam3/smoke]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

CLIP = {"start_s": 5.0, "duration_s": 5.9, "filters": "crop=900:660:865:300,fps=20", "select_s": 0.3,
        "box": [18.0, 130.0, 315.0, 625.0]}  # fmt: skip
EXIT_FRAMES = range(51, 56)  # the selected dancer is out of view (labels in test_leg_recovery_footage.py)


def main() -> int:
    from app.core.config import get_settings
    from app.services.frames import FrameReader, plan_frames
    from app.services.media import probe
    from app.vision.sam3_engine import follow_dancer_sam3, runtime_record, sam3_paths, sam3_status

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=get_settings().data_dir / "benchmarks" / "sam3" / "smoke")
    args = ap.parse_args()
    st = sam3_status()
    if not st["available"]:
        print(f"{st['reason']}\n{st['hint']}")
        return 2
    src = get_settings().data_dir / "samples" / "hiplet_voa.webm"
    if not src.is_file():
        print("The Hiplet sample is missing: run `make samples` first.")
        return 2
    args.out.mkdir(parents=True, exist_ok=True)
    clip = args.out / "hiplet_group_labeled.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(CLIP["start_s"]), "-i", str(src), "-t", str(CLIP["duration_s"]),
                    "-vf", CLIP["filters"], "-an", "-pix_fmt", "yuv420p", "-preset", "veryfast", str(clip)], check=True)  # fmt: skip
    info = probe(clip)
    fps = float(Fraction(info.avg_frame_rate)) if info.avg_frame_rate else 20.0  # e.g. "20/1"
    n = int(round(info.duration_s * fps))
    frames = plan_frames(fps, n, 0.0, info.duration_s, None)
    i0 = int(np.argmin([abs(f.time_s - CLIP["select_s"]) for f in frames]))
    reader = FrameReader(clip, info.width, info.height, fps)
    res = follow_dancer_sam3(reader, frames, i0, CLIP["box"], fps, info.width, info.height, lambda: None,
                             lambda f, stage: print(f"  {stage} {f:.0%}", flush=True))  # fmt: skip
    keys = sorted(res.samples)
    present = [k for k in keys if res.samples[k] is not None]
    anchor = res.samples.get(i0)
    iou = 0.0
    if anchor is not None:
        a, b = anchor.box, np.asarray(CLIP["box"])
        ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        iou = ix / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix)
    exit_samples = [k for k in keys if k in EXIT_FRAMES]
    exit_seen = [k for k in exit_samples if res.samples[k] is not None and res.samples[k].flag is None]  # type: ignore[union-attr]
    _sheet(reader, frames, res, args.out / "sam3_masks.png")
    summary = {
        "samples": len(keys), "present": len(present), "anchor_box_iou": round(float(iou), 3), "flags": res.flags,
        "exit_samples_still_guiding": exit_seen, "seconds": res.seconds, "runtime": runtime_record(res),
    }
    passed = anchor is not None and iou >= 0.3 and len(present) >= 0.6 * len(keys)
    print(json.dumps(summary, indent=2))
    path = sam3_paths()["runtime"]
    rec = json.loads(path.read_text())
    rec["smoke_test_passed"] = bool(passed)
    rec["smoke_test"] = {"at": datetime.now(UTC).isoformat(timespec="seconds"), "clip": str(clip), **{k: summary[k] for k in ("samples", "present", "anchor_box_iou", "seconds")}}
    path.write_text(json.dumps(rec, indent=2))
    print(("PASS" if passed else "FAIL") + f": SAM 3 followed the selected dancer on {len(present)}/{len(keys)} samples; sheet {args.out / 'sam3_masks.png'}")
    return 0 if passed else 1


def _sheet(reader, frames, res, out: Path) -> None:
    import cv2

    from app.vision.sam2_guide import MASK_DOWNSCALE

    keys = sorted(res.samples)[::3][:12]
    tiles = []
    for k, (_spec, rgb) in zip(keys, reader.iter_frames([frames[i] for i in keys]), strict=False):
        img = rgb.copy()
        s = res.samples[k]
        if s is not None:
            m = np.kron(s.mask, np.ones((MASK_DOWNSCALE, MASK_DOWNSCALE), bool))[: img.shape[0], : img.shape[1]]
            img[m] = (0.55 * img[m] + 0.45 * np.array([0, 200, 255])).astype(np.uint8)
            x1, y1, x2, y2 = (int(v) for v in s.box)
            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 255, 0), 2)
        label = f"{frames[k].time_s:.2f}s " + ("lost" if s is None else (s.flag or "ok"))
        cv2.putText(img, label, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        tiles.append(cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2)))
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i : i + 4]) for i in range(0, len(tiles), 4)]
    cv2.imwrite(str(out), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    sys.exit(main())
