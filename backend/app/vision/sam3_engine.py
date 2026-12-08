"""Meta SAM 3 as an opt-in mask tracker for Thorough Analysis, run in its own environment.

Pinned upstream (docs/MODELS.md, "SAM 3"):
* code: github.com/facebookresearch/sam3 at ``SAM3_COMMIT`` (package ``sam3`` 0.1.0), installed by
  ``scripts/setup_sam3.sh`` into ``data/engines/sam3/.venv`` (Python 3.12, torch 2.10.0 CUDA 12.8
  wheels — the upstream install instructions);
* checkpoint: huggingface.co/facebook/sam3 (gated) at revision ``SAM3_HF_REVISION``, file ``sam3.pt``
  (sha256 pinned), placed by the user at ``data/models/sam3/sam3.pt`` — never committed;
* licence: the SAM License (Meta): use, modification and redistribution allowed; redistribution must
  carry the licence; publications must acknowledge SAM; trade-control and use restrictions apply;
* runtime: Linux + an NVIDIA GPU with CUDA 12.6+ (upstream requirement — the tracker hard-codes
  CUDA). A Mac cannot run it; ``sam3_status`` says so and what to do.

The app never imports SAM 3: ``backend/engines/sam3/worker.py`` runs as a subprocess (like the GVHMR
worker) on JPEG copies of the ~5 Hz mask samples, and its masks become a ``GuideResult`` — the same
form the SAM 2.1 guide returns — so identity checks, crops, MediaPipe Heavy and recovery are shared.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from app.core.config import BACKEND_ROOT, get_settings
from app.core.errors import AppError, JobCancelledError
from app.vision.sam2_guide import (
    MASK_DOWNSCALE,
    GuideResult,
    MaskSample,
    flag_changes,
    guide_stride,
    sample_plan,
)

SAM3_REPO = "https://github.com/facebookresearch/sam3"
SAM3_COMMIT = "31cb7e624e4fe95301b1be1d4e809111593d2e45"  # main, 2026-11-17
SAM3_PACKAGE_VERSION = "0.1.0"
SAM3_HF_REPO = "facebook/sam3"
SAM3_HF_REVISION = "3c879f39826c281e95690f02c7821c4de09afae7"
SAM3_CHECKPOINT = "sam3.pt"
SAM3_CHECKPOINT_BYTES = 3_450_062_241
SAM3_CHECKPOINT_SHA256 = "9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e"
SAM3_PYTHON = "3.12"
SAM3_TORCH = "2.10.0 (CUDA 12.8 wheels)"
SAM3_LICENSE = "SAM License (Meta, last updated 2025-11-19)"
SAM3_GUIDE_VERSION = 1  # part of the analysis cache key for SAM 3-guided results
JOB_FORMAT = "dancevision.sam3-job/1"
TIMEOUT_S = 2 * 3600
SETUP_HINT = (
    "SAM 2.1 stays the default tracker. To enable SAM 3: on Linux with an NVIDIA GPU (CUDA 12.6+), run "
    "make sam3-setup, request access to huggingface.co/facebook/sam3 and download sam3.pt into "
    "data/models/sam3/ (docs/MODELS.md → SAM 3), then make sam3-smoke."
)


class Sam3Unavailable(AppError):
    """SAM 3 cannot run on this computer (setup, checkpoint or hardware)."""


def pin() -> dict[str, Any]:
    return {
        "repo": SAM3_REPO, "commit": SAM3_COMMIT, "package_version": SAM3_PACKAGE_VERSION,
        "checkpoint": {"repo": SAM3_HF_REPO, "revision": SAM3_HF_REVISION, "file": SAM3_CHECKPOINT,
                       "bytes": SAM3_CHECKPOINT_BYTES, "sha256": SAM3_CHECKPOINT_SHA256},
        "python": SAM3_PYTHON, "torch": SAM3_TORCH, "license": SAM3_LICENSE,
        "runtime": "Linux + NVIDIA GPU with CUDA 12.6+",
    }  # fmt: skip


def cache_pin() -> dict[str, Any]:
    """What makes SAM 3 results different (stored in the analysis cache key)."""
    return {"guide_version": SAM3_GUIDE_VERSION, "commit": SAM3_COMMIT, "checkpoint_sha256": SAM3_CHECKPOINT_SHA256}


def sam3_paths() -> dict[str, Path]:
    settings = get_settings()
    root = settings.data_dir / "engines" / "sam3"
    return {
        "root": root,
        "python": root / ".venv" / "bin" / "python",
        "checkout": root / "sam3",
        "runtime": root / "runtime.json",  # written by scripts/setup_sam3.sh after probing the environment
        "checkpoint": settings.models_dir / "sam3" / SAM3_CHECKPOINT,
        "worker": BACKEND_ROOT / "engines" / "sam3" / "worker.py",
    }


def _read_runtime(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def sam3_status() -> dict[str, Any]:
    """Whether SAM 3 can run here, and if not, exactly what is missing (an actionable list)."""
    p = sam3_paths()
    runtime = _read_runtime(p["runtime"])
    missing: list[str] = []
    checks = {"cuda": None, "environment": False, "code": False, "checkpoint": False}
    if runtime is None and sys.platform == "darwin":
        checks["cuda"] = False
        missing.append("an NVIDIA GPU with CUDA 12.6+ — SAM 3's supported runtime; this Mac has none")
    elif runtime is not None:
        checks["cuda"] = bool(runtime.get("cuda_available"))
        if not checks["cuda"]:
            missing.append("a CUDA GPU visible to the SAM 3 environment (its probe found none)")
    if not p["python"].is_file():
        missing.append("the SAM 3 environment (data/engines/sam3/.venv — run make sam3-setup)")
    elif runtime is None:
        missing.append("a verified SAM 3 environment (run make sam3-setup to probe it)")
    else:
        checks["environment"] = True
        checks["code"] = runtime.get("commit") == SAM3_COMMIT
        if not checks["code"]:
            missing.append(f"SAM 3 code at the pinned commit {SAM3_COMMIT[:12]} (re-run make sam3-setup)")
    ckpt = p["checkpoint"]
    if not ckpt.is_file():
        missing.append("the gated facebook/sam3 checkpoint at data/models/sam3/sam3.pt")
    else:
        st = ckpt.stat()
        verified = (runtime or {}).get("checkpoint") or {}
        if st.st_size != SAM3_CHECKPOINT_BYTES:
            missing.append(f"the pinned sam3.pt ({SAM3_CHECKPOINT_BYTES} bytes; found {st.st_size})")
        elif verified.get("sha256") != SAM3_CHECKPOINT_SHA256 or verified.get("size") != st.st_size or verified.get("mtime") != st.st_mtime:
            missing.append("a verified checkpoint (run make sam3-setup to check its sha256)")
        else:
            checks["checkpoint"] = True
    if not p["worker"].is_file():
        missing.append("backend/engines/sam3/worker.py")
    available = not missing
    return {
        "available": available,
        "checks": checks,
        "missing": missing,
        "reason": None if available else "SAM 3 is not available on this computer: needs " + "; ".join(missing) + ".",
        "hint": None if available else SETUP_HINT,
        "pin": pin(),
        "runtime": runtime,
        "verified_inference": bool(runtime and runtime.get("smoke_test_passed")),
    }


def _run_worker(cmd: list[str], cwd: Path, progress: Callable[[float, str], None], check_cancelled: Callable[[], None]) -> None:
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    env.pop("PYTHONPATH", None)  # the engine's own packages only
    proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            start_new_session=True)  # fmt: skip
    err_tail: deque[str] = deque(maxlen=40)
    threading.Thread(target=lambda: [err_tail.append(line.rstrip()) for line in proc.stderr], daemon=True).start()  # type: ignore[union-attr]
    cancelled = threading.Event()

    def watch() -> None:
        # Loading the 3.4 GB model prints nothing for a while: notice a cancel without waiting for output.
        while proc.poll() is None:
            try:
                check_cancelled()
            except BaseException:  # noqa: BLE001
                cancelled.set()
                proc.kill()
                return
            time.sleep(0.5)

    threading.Thread(target=watch, daemon=True).start()
    failure: dict[str, Any] | None = None
    done = False
    killer = threading.Timer(TIMEOUT_S, proc.kill)
    killer.start()
    try:
        for line in proc.stdout:  # type: ignore[union-attr]
            try:
                check_cancelled()
            except BaseException:
                proc.kill()
                raise
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if msg.get("error"):
                failure = msg
            elif msg.get("done"):
                done = True
            elif "fraction" in msg:
                progress(float(msg["fraction"]), str(msg.get("stage", "SAM 3")))
        code = proc.wait()
    finally:
        killer.cancel()
        if proc.poll() is None:
            proc.kill()
    if cancelled.is_set():
        raise JobCancelledError()
    if code != 0 or not done:
        if failure is not None:
            raise AppError(f"SAM 3 failed: {failure['error']}", hint=failure.get("hint"))
        tail = [ln for ln in err_tail if ln and "warn" not in ln.lower()][-6:]
        raise AppError(
            f"SAM 3 failed (exit code {code}).",
            hint=("Worker output: " + " | ".join(tail)) if tail else "Run make sam3-smoke to check the setup.",
        )


def _load_samples(path: Path, frames_order: list[int]) -> tuple[dict[int, MaskSample | None], dict[str, Any]]:
    with np.load(path, allow_pickle=False) as z:
        manifest = json.loads(bytes(z["manifest_json"]).decode())
        plan = [int(v) for v in z["plan_index"]]
        if plan != frames_order:
            raise AppError("SAM 3 returned masks for other frames than requested.", hint="Run the analysis again.")
        samples: dict[int, MaskSample | None] = {}
        for pos, k in enumerate(plan):
            score = float(z["score"][pos])
            if not bool(z["present"][pos]) or score <= 0:
                samples[k] = None  # SAM 3 does not see the dancer (same rule as the SAM 2.1 guide)
                continue
            samples[k] = MaskSample(
                box=z["box"][pos].astype(np.float32), area=float(z["area"][pos]),
                centroid=z["centroid"][pos].astype(np.float32), score=score, mask=z["mask"][pos].astype(bool),
            )  # fmt: skip
    return samples, manifest


def follow_dancer_sam3(
    reader: Any, frames: list[Any], i0: int, box: list[float], fps: float, width: int, height: int,
    check: Callable[[], None], progress: Callable[[float, str], None],
) -> GuideResult:
    """Mask samples of the selected dancer from SAM 3 at ~GUIDE_HZ, forward and backward from plan
    index i0 (the selection frame). Raises Sam3Unavailable when SAM 3 cannot run here."""
    status = sam3_status()
    if not status["available"]:
        raise Sam3Unavailable(status["reason"], hint=status["hint"])
    p = sam3_paths()
    t_start = time.monotonic()
    stride = guide_stride(fps)
    fwd, bwd = sample_plan(len(frames), i0, stride)
    order = sorted(set(fwd) | set(bwd))
    work = get_settings().tmp_dir / "sam3" / uuid.uuid4().hex
    frames_dir = work / "frames"
    frames_dir.mkdir(parents=True)
    try:
        import cv2

        written = 0
        for pos, (_spec, rgb) in enumerate(reader.iter_frames([frames[k] for k in order])):
            check()
            cv2.imwrite(str(frames_dir / f"{pos:05d}.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
            written += 1
            if pos % 10 == 0:
                progress(0.1 * written / len(order), "Preparing frames for SAM 3")
        if written != len(order):
            raise AppError(f"Only {written} of {len(order)} frames could be decoded for SAM 3.", hint="Run the analysis again.")
        job = {
            "format": JOB_FORMAT, "frames_dir": str(frames_dir), "plan_indices": order,
            "times_s": [round(float(frames[k].time_s), 6) for k in order], "anchor": order.index(i0),
            "box": [float(v) for v in box], "width": int(width), "height": int(height), "mask_downscale": MASK_DOWNSCALE,
            "expected": {"commit": SAM3_COMMIT, "checkpoint_sha256": SAM3_CHECKPOINT_SHA256},
        }  # fmt: skip
        (work / "job.json").write_text(json.dumps(job))
        out = work / "sam3_track.npz"
        cmd = [str(p["python"]), str(p["worker"]), "--job", str(work / "job.json"), "--out", str(out),
               "--sam3-root", str(p["checkout"]), "--checkpoint", str(p["checkpoint"]), "--device", "cuda"]  # fmt: skip
        _run_worker(cmd, p["root"], lambda f, stage: progress(0.1 + 0.9 * f, stage), check)
        samples, manifest = _load_samples(out, order)
    except JobCancelledError:
        raise
    finally:
        shutil.rmtree(work, ignore_errors=True)
    res = GuideResult(samples=samples, stride=stride, engine="sam3", meta=manifest)
    res.device = str((manifest.get("runtime") or {}).get("device") or "cuda")
    flag_changes(res, frames, "SAM 3")
    res.seconds = round(time.monotonic() - t_start, 2)
    return res


def runtime_record(res: GuideResult) -> dict[str, Any]:
    """The part of a tracker run record that goes into the analysis summary (what actually ran)."""
    if res.engine != "sam3":
        return {"engine": "sam2", "model": "SAM 2.1 Hiera-Tiny (Transformers)", "device": res.device}
    m = res.meta or {}
    return {
        "engine": "sam3",
        "model": f"SAM 3 ({SAM3_HF_REPO} {SAM3_CHECKPOINT})",
        "commit": (m.get("upstream") or {}).get("commit"),
        "package_version": (m.get("upstream") or {}).get("package_version"),
        "checkpoint_sha256": (m.get("checkpoint") or {}).get("sha256"),
        "torch": (m.get("runtime") or {}).get("torch"),
        "cuda": (m.get("runtime") or {}).get("cuda"),
        "device": res.device,
        "dtype": (m.get("runtime") or {}).get("dtype"),
        "timings": m.get("timings"),
    }
