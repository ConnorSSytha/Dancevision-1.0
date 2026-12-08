"""DanceVision SAM 3 worker — runs INSIDE the isolated SAM 3 environment, never in the app's Python.

    <engine python> worker.py --job sam3_job.json --out sam3_track.npz --sam3-root <sam3 checkout> \
        --checkpoint <sam3.pt> [--device cuda]

Upstream: Meta's official SAM 3 (github.com/facebookresearch/sam3 at the commit pinned in
app/vision/sam3_engine.py) with the gated facebook/sam3 checkpoint. The worker drives SAM 3's
tracker the way the upstream example ``examples/sam3_for_sam2_video_task_example.ipynb`` does:
``build_sam3_video_model()``, its ``.tracker`` with the detector's vision backbone, ``init_state`` on
a folder of JPEG frames, ONE box prompt for the selected dancer on the selection frame, then
``propagate_in_video`` forward and in reverse from that frame. Nothing upstream is patched. The
supported upstream runtime is Linux + an NVIDIA GPU with CUDA 12.6+ (the tracker uses CUDA bf16
autocast and ``.cuda()`` calls), so other devices are refused with a clear message.

Input (``dancevision.sam3-job/1`` JSON): ``frames_dir`` (00000.jpg, 00001.jpg, ... in time order —
DanceVision's ~5 Hz mask samples of the working video), ``plan_indices`` (the analysis frame of each
JPEG), ``anchor`` (JPEG position of the selection frame), ``box`` (x1, y1, x2, y2 in working-video
pixels), ``width``/``height``, ``mask_downscale`` and ``expected`` (pinned commit + checkpoint sha256).

Output (npz): plan_index (n,), present (n,) bool, score (n,) SAM object-score logits, box (n, 4),
area (n,), centroid (n, 2), mask (n, ceil(h/s), ceil(w/s)) bool at 1/s resolution, and manifest_json:
what actually ran (upstream commit, package version, checkpoint sha256, torch/CUDA versions, GPU,
dtype, timings). Progress: one JSON object per line on stdout ({"stage", "fraction"}); a failure
prints {"error", "hint"}; the last line of a successful run is {"done": ...}.

This file must stay importable without torch or sam3 (the app's tests import it to check the
orchestration against the upstream API with a stand-in predictor) and Python 3.10-compatible.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from collections.abc import Callable, Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

JOB_FORMAT = "dancevision.sam3-job/1"
OBJ_ID = 1  # the selected dancer
EXIT_UNSUPPORTED = 3
EXIT_MISMATCH = 4


def emit(**kw: Any) -> None:
    print(json.dumps(kw), flush=True)


def sha256_cached(path: Path) -> str:
    """sha256 of a (large) checkpoint, cached next to it by size and mtime."""
    real = path.resolve()
    st = real.stat()
    side = real.with_name(real.name + ".sha256.json")
    try:
        cached = json.loads(side.read_text())
        if cached.get("size") == st.st_size and cached.get("mtime") == st.st_mtime:
            return str(cached["sha256"])
    except (OSError, ValueError, KeyError):
        pass
    h = hashlib.sha256()
    with real.open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    digest = h.hexdigest()
    try:
        side.write_text(json.dumps({"size": st.st_size, "mtime": st.st_mtime, "sha256": digest}))
    except OSError:
        pass
    return digest


def git_commit(root: Path) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=20)
        if out.returncode != 0:
            return None
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def load_job(path: Path) -> dict[str, Any]:
    job = json.loads(Path(path).read_text())
    if job.get("format") != JOB_FORMAT:
        raise ValueError(f"unsupported job format {job.get('format')!r}")
    n = len(job["plan_indices"])
    if not 0 <= int(job["anchor"]) < n:
        raise ValueError("the anchor frame is outside the job's frames")
    if len(job["box"]) != 4 or job["box"][2] <= job["box"][0] or job["box"][3] <= job["box"][1]:
        raise ValueError("the dancer box must be [x1, y1, x2, y2] with x2 > x1 and y2 > y1")
    return job


def to_numpy(x: Any) -> np.ndarray:
    """torch tensor (any device / dtype) or array-like -> numpy."""
    if hasattr(x, "detach"):
        return x.detach().float().cpu().numpy()
    return np.asarray(x)


def summarize(mask: np.ndarray, downscale: int) -> tuple[bool, np.ndarray, float, np.ndarray, np.ndarray]:
    """(present, box, area, centroid, small mask) of one full-resolution boolean mask. The small mask
    is ``mask[::s, ::s]`` — the same sampling the SAM 2.1 guide uses."""
    ys, xs = np.nonzero(mask)
    small = mask[::downscale, ::downscale].copy()
    if len(xs) < 50:
        return False, np.full(4, np.nan, np.float32), 0.0, np.full(2, np.nan, np.float32), small
    box = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], np.float32)
    return True, box, float(len(xs)), np.array([xs.mean(), ys.mean()], np.float32), small


def track(predictor: Any, job: dict[str, Any], progress: Callable[[int, int], None] | None = None) -> dict[int, tuple[np.ndarray, float]]:
    """Run the upstream SAM 3 tracker on the job's frames. Returns {JPEG position: (mask, logit)}.

    The calls and their arguments are the upstream tracker API at the pinned commit
    (sam3/model/sam3_tracking_predictor.py): relative box coordinates, ``propagate_preflight`` to
    consolidate the prompt, and forward then reverse propagation from the prompted frame."""
    n = len(job["plan_indices"])
    anchor = int(job["anchor"])
    w, h = float(job["width"]), float(job["height"])
    x1, y1, x2, y2 = (float(v) for v in job["box"])
    state = predictor.init_state(video_path=str(job["frames_dir"]), offload_video_to_cpu=True)
    rel_box = np.array([[x1 / w, y1 / h, x2 / w, y2 / h]], dtype=np.float32)
    predictor.add_new_points_or_box(inference_state=state, frame_idx=anchor, obj_id=OBJ_ID, box=rel_box)
    out: dict[int, tuple[np.ndarray, float]] = {}

    def consume(results: Iterable[Any]) -> None:
        for frame_idx, obj_ids, _low_res, video_res, scores in results:
            frame_idx = int(frame_idx)
            if frame_idx in out:
                continue  # the prompted frame is yielded by both passes
            ids = [int(i) for i in obj_ids]
            i = ids.index(OBJ_ID)
            m = to_numpy(video_res[i])
            m = m.reshape(m.shape[-2], m.shape[-1]) > 0.0
            logit = float(to_numpy(scores[i]).reshape(-1)[0])
            out[frame_idx] = (m, logit)
            if progress is not None:
                progress(len(out), n)

    consume(predictor.propagate_in_video(state, start_frame_idx=anchor, max_frame_num_to_track=None, reverse=False,
                                         tqdm_disable=True, propagate_preflight=True))  # fmt: skip
    if anchor > 0:
        consume(predictor.propagate_in_video(state, start_frame_idx=anchor, max_frame_num_to_track=None, reverse=True,
                                             tqdm_disable=True, propagate_preflight=True))  # fmt: skip
    missing = sorted(set(range(n)) - set(out))
    if missing:
        raise RuntimeError(f"SAM 3 returned no mask for {len(missing)} of {n} frames (first: {missing[0]})")
    return out


def write_result(path: Path, job: dict[str, Any], masks: dict[int, tuple[np.ndarray, float]], manifest: dict[str, Any]) -> None:
    n = len(job["plan_indices"])
    s = int(job.get("mask_downscale", 4))
    present = np.zeros(n, bool)
    score = np.zeros(n, np.float32)
    box = np.full((n, 4), np.nan, np.float32)
    area = np.zeros(n, np.float32)
    centroid = np.full((n, 2), np.nan, np.float32)
    small = []
    for pos in range(n):
        m, logit = masks[pos]
        present[pos], box[pos], area[pos], centroid[pos], sm = summarize(m, s)
        score[pos] = logit
        small.append(sm)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(
        tmp, plan_index=np.asarray(job["plan_indices"], np.int64), present=present, score=score, box=box, area=area,
        centroid=centroid, mask=np.stack(small), manifest_json=np.frombuffer(json.dumps(manifest).encode(), np.uint8),
    )  # fmt: skip
    os.replace(tmp, path)


def build_predictor(checkpoint: Path, device: str) -> tuple[Any, Any]:
    """The upstream tracker with the detector's vision backbone (upstream example, 'Loading the SAM 3
    tracking predictor')."""
    from sam3.model_builder import build_sam3_video_model

    model = build_sam3_video_model(checkpoint_path=str(checkpoint), load_from_HF=False, device=device)
    predictor = model.tracker
    predictor.backbone = model.detector.backbone
    return model, predictor


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--job", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sam3-root", type=Path, required=True, help="the upstream checkout (for its commit)")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    t0 = time.monotonic()
    try:
        job = load_job(args.job)
    except (OSError, ValueError, KeyError) as e:
        emit(error=f"Invalid SAM 3 job: {e}", hint="This is a DanceVision bug; see the backend log.")
        return 2
    emit(stage="Loading SAM 3", fraction=0.0)

    import torch

    if not args.device.startswith("cuda"):
        emit(error=f"SAM 3's supported runtime needs CUDA; device '{args.device}' was requested.",
             hint="Run SAM 3 on Linux with an NVIDIA GPU (CUDA 12.6+). SAM 2.1 stays available everywhere.")  # fmt: skip
        return EXIT_UNSUPPORTED
    if not torch.cuda.is_available():
        emit(error="No CUDA GPU is visible to PyTorch in the SAM 3 environment.",
             hint="Check `nvidia-smi` and the CUDA 12.8 PyTorch wheels (make sam3-setup).")  # fmt: skip
        return EXIT_UNSUPPORTED

    expected = job.get("expected") or {}
    commit = git_commit(args.sam3_root)
    if expected.get("commit") and commit != expected["commit"]:
        emit(error=f"SAM 3 code is at {commit}, not the pinned commit {expected['commit']}.", hint="Re-run make sam3-setup.")
        return EXIT_MISMATCH
    if not args.checkpoint.is_file():
        emit(error=f"SAM 3 checkpoint missing: {args.checkpoint}", hint="See docs/MODELS.md (SAM 3) for the gated download.")
        return EXIT_MISMATCH
    digest = sha256_cached(args.checkpoint)
    if expected.get("checkpoint_sha256") and digest != expected["checkpoint_sha256"]:
        emit(error="The SAM 3 checkpoint is not the pinned facebook/sam3 sam3.pt (sha256 differs).",
             hint="Download facebook/sam3 sam3.pt at the pinned revision again (docs/MODELS.md).")  # fmt: skip
        return EXIT_MISMATCH

    import sam3

    t_load = time.monotonic()
    _model, predictor = build_predictor(args.checkpoint, args.device)
    load_s = time.monotonic() - t_load
    emit(stage="Tracking the dancer with SAM 3", fraction=0.05)
    t_track = time.monotonic()
    masks = track(predictor, job, lambda done, n: emit(stage="Tracking the dancer with SAM 3", fraction=0.05 + 0.9 * done / n))
    track_s = time.monotonic() - t_track
    gpu = torch.cuda.get_device_name(torch.cuda.current_device())
    manifest = {
        "engine": "sam3",
        "upstream": {"repo": "https://github.com/facebookresearch/sam3", "commit": commit,
                     "package_version": getattr(sam3, "__version__", None),
                     "api": "build_sam3_video_model().tracker + detector backbone; init_state, add_new_points_or_box, propagate_in_video"},
        "checkpoint": {"path": str(args.checkpoint), "sha256": digest, "bytes": args.checkpoint.stat().st_size},
        "runtime": {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
                    "device": f"{args.device} ({gpu})", "gpu": gpu, "dtype": "bfloat16 autocast (upstream tracker default)"},
        "frames": len(job["plan_indices"]), "anchor": int(job["anchor"]), "box": job["box"],
        "timings": {"load_s": round(load_s, 2), "track_s": round(track_s, 2), "total_s": round(time.monotonic() - t0, 2)},
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }  # fmt: skip
    write_result(args.out, job, masks, manifest)
    emit(done=True, frames=len(masks), seconds=round(time.monotonic() - t0, 2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
