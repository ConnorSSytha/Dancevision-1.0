"""The app-side GVHMR runner (app/vision/gvhmr_engine.py) with a fake worker: progress is relayed, the
worker's own run record is returned, failures carry the worker's message, cancelling kills it."""

from __future__ import annotations

import json
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import pytest

from app.core.errors import AppError, JobCancelledError
from app.vision import gvhmr_engine

FAKE = textwrap.dedent(
    """
    import json, sys, time
    import numpy as np
    args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
    mode = json.load(open(args["--job"]))["mode"]
    print(json.dumps({"stage": "ViTPose-H 2D keypoints", "fraction": 0.2}), flush=True)
    if mode == "fail":
        print("RuntimeError: out of memory on mps", file=sys.stderr, flush=True)
        sys.exit(3)
    if mode == "slow":
        time.sleep(30)
    man = {"engine": "gvhmr", "id": "gvhmr", "devices": {"gvhmr": "cpu"}}
    np.savez(args["--out"], manifest_json=np.frombuffer(json.dumps(man).encode(), np.uint8))
    print(json.dumps({"done": True}), flush=True)
    """
)


@pytest.fixture
def fake_engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    worker = tmp_path / "worker.py"
    worker.write_text(FAKE)
    paths = {"engine_dir": tmp_path, "python": Path(sys.executable), "checkout": tmp_path, "worker": worker}
    monkeypatch.setattr(gvhmr_engine, "gvhmr_paths", lambda: paths)
    monkeypatch.setattr(gvhmr_engine, "motion3d_status", lambda: [{"id": "gvhmr", "available": True, "missing": []}])
    return tmp_path


def _job(d: Path, mode: str) -> Path:
    p = d / f"{mode}.json"
    p.write_text(json.dumps({"mode": mode}))
    return p


def test_progress_is_relayed_and_the_run_record_returned(fake_engine: Path) -> None:
    seen: list[tuple[float, str]] = []
    man = gvhmr_engine.run_gvhmr(_job(fake_engine, "ok"), fake_engine / "out.npz", progress=lambda f, s: seen.append((f, s)))
    assert man["engine"] == "gvhmr" and man["devices"]["gvhmr"] == "cpu"
    assert seen == [(0.2, "ViTPose-H 2D keypoints")]
    with np.load(fake_engine / "out.npz") as z:
        assert json.loads(bytes(z["manifest_json"]).decode())["id"] == "gvhmr"


def test_a_failing_worker_reports_its_own_error(fake_engine: Path) -> None:
    with pytest.raises(AppError) as e:
        gvhmr_engine.run_gvhmr(_job(fake_engine, "fail"), fake_engine / "out.npz")
    assert "exit code 3" in e.value.message and "out of memory on mps" in (e.value.hint or "")


def test_cancelling_kills_the_worker(fake_engine: Path) -> None:
    calls = {"n": 0}

    def cancel() -> None:
        calls["n"] += 1
        raise JobCancelledError()

    t0 = time.monotonic()
    with pytest.raises(JobCancelledError):
        gvhmr_engine.run_gvhmr(_job(fake_engine, "slow"), fake_engine / "out.npz", check_cancelled=cancel)
    assert time.monotonic() - t0 < 10 and calls["n"] == 1


def test_unavailable_engine_names_what_is_missing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(gvhmr_engine, "motion3d_status", lambda: [{"id": "gvhmr", "available": False, "missing": ["models/body_models/smplx/SMPLX_NEUTRAL.npz"]}])
    with pytest.raises(AppError) as e:
        gvhmr_engine.run_gvhmr(tmp_path / "j.json", tmp_path / "o.npz")
    assert "SMPLX_NEUTRAL.npz" in (e.value.hint or "")
