"""Run the GVHMR worker (backend/engines/gvhmr/worker.py) in its isolated environment.

The app never imports GVHMR: the worker runs under data/engines/gvhmr/.venv as a subprocess, reports
progress as JSON lines, and writes an npz whose manifest records what actually ran (code commit,
checkpoint sha256s, the device each stage used). Cancelling the DanceVision job kills the worker.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from app.core.config import get_settings
from app.core.errors import AppError
from app.vision.motion3d import gvhmr_paths, motion3d_status

TIMEOUT_S = 3 * 3600


def run_gvhmr(
    job_path: Path,
    out_path: Path,
    progress: Callable[[float, str], None] | None = None,
    check_cancelled: Callable[[], None] | None = None,
    flip: bool = True,
) -> dict[str, Any]:
    st = {b["id"]: b for b in motion3d_status()}["gvhmr"]
    if not st["available"]:
        raise AppError("GVHMR is not set up on this computer.", hint="Missing: " + "; ".join(st["missing"]))
    p = gvhmr_paths()
    settings = get_settings()
    cmd = [str(p["python"]), str(p["worker"]), "--job", str(job_path), "--data-dir", str(settings.data_dir),
           "--gvhmr-root", str(p["checkout"]), "--out", str(out_path), "--ffmpeg", settings.ffmpeg_binary]  # fmt: skip
    if not flip:
        cmd.append("--no-flip")
    env = {**os.environ, "PYTORCH_ENABLE_MPS_FALLBACK": "1", "PYTHONUNBUFFERED": "1"}
    env.pop("PYTHONPATH", None)  # the engine's own packages only
    proc = subprocess.Popen(cmd, cwd=p["checkout"], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            start_new_session=True)  # fmt: skip
    err_tail: deque[str] = deque(maxlen=40)
    threading.Thread(target=lambda: [err_tail.append(line.rstrip()) for line in proc.stderr], daemon=True).start()  # type: ignore[union-attr]
    done: dict[str, Any] | None = None
    killer = threading.Timer(TIMEOUT_S, proc.kill)
    killer.start()
    try:
        for line in proc.stdout:  # type: ignore[union-attr]
            if check_cancelled is not None:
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
            if msg.get("done"):
                done = msg
            elif progress is not None and "fraction" in msg:
                progress(float(msg["fraction"]), str(msg.get("stage", "GVHMR")))
        code = proc.wait()
    finally:
        killer.cancel()
        if proc.poll() is None:
            proc.kill()
    if code != 0 or done is None or not out_path.is_file():
        tail = [ln for ln in err_tail if ln and "warn" not in ln.lower()][-6:]
        raise AppError(
            f"GVHMR failed (exit code {code}).",
            hint=("Worker output: " + " | ".join(tail)) if tail else "See the backend log; run scripts/setup_gvhmr.sh to check the setup.",
        )
    with np.load(out_path, allow_pickle=False) as z:
        manifest = json.loads(bytes(z["manifest_json"]).decode())
    return manifest
