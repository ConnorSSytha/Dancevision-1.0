"""Shared pytest fixtures.

* ``data_dir``: an isolated DanceVision data directory per test (env var + singleton reset). The
  real ``data/models`` directory is symlinked in so model tests reuse downloaded weights.
* ``client``: FastAPI TestClient on a fresh app (startup model validation disabled).
* ``synthetic_video`` / ``counter_video``: small generated videos (no people) for media tests.
* ``sample_videos``: real CC-licensed dance clips from data/samples (fetched by
  scripts/fetch_samples.py); tests needing them skip when absent.
"""

from __future__ import annotations

import subprocess
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
REAL_MODELS = REPO / "data" / "models"
SAMPLES = REPO / "data" / "samples"

SAMPLE_FILES = {
    "hiplet": "hiplet_voa.webm",  # public domain (VOA); 6 dancers, same choreography, 1080p
    "kathak": "kathak_solo.webm",  # CC BY-SA 4.0; solo dancer on stage, 1080p
    "stanky_leg": "stanky_leg_tutorial.webm",  # CC BY 3.0; portrait 1080x1920, legs only
    "whine_up": "whine_up_choreography.webm",  # CC BY-SA 4.0; group, 512x384 @ 15 fps
}


def _reset_singletons() -> None:
    from app.core.config import reset_settings_cache
    from app.database.session import dispose_engine
    from app.services.jobs import get_job_manager, reset_job_manager
    from app.vision.registry import reset_registry

    try:
        get_job_manager().stop()
    except Exception:  # noqa: BLE001
        pass
    reset_job_manager()
    reset_registry()
    dispose_engine()
    reset_settings_cache()


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    d = tmp_path / "data"
    d.mkdir()
    monkeypatch.setenv("DANCEVISION_DATA_DIR", str(d))
    monkeypatch.setenv("DANCEVISION_VALIDATE_HARDWARE_ON_STARTUP", "false")
    if REAL_MODELS.is_dir():
        (d / "models").symlink_to(REAL_MODELS, target_is_directory=True)
    _reset_singletons()
    yield d
    _reset_singletons()


@pytest.fixture
def db(data_dir: Path):
    """Initialized database (no app/job runner)."""
    from app.database.session import init_db, session_scope

    init_db()
    return session_scope


@pytest.fixture
def client(data_dir: Path):
    from fastapi.testclient import TestClient

    from app.main import create_app

    with TestClient(create_app()) as c:
        yield c


def _ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


@pytest.fixture(scope="session")
def synthetic_video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """3 s, 320x240, 30 fps H.264 + 440 Hz AAC audio test pattern."""
    out = tmp_path_factory.mktemp("media") / "synthetic.mp4"
    _ffmpeg(
        "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=30:duration=3",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(out),
    )  # fmt: skip
    return out


@pytest.fixture(scope="session")
def counter_video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """2 s, 64x64, 30 fps, lossless; frame N is uniformly gray with level (N * 4) % 256.
    Used to verify frame-accurate seeking/decoding."""
    out = tmp_path_factory.mktemp("media") / "counter.mp4"
    _ffmpeg(
        "-f", "lavfi", "-i", "color=c=black:s=64x64:r=30:d=2",
        "-vf", "geq=lum='mod(N*4\\,256)':cb=128:cr=128",
        "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv444p", str(out),
    )  # fmt: skip
    return out


@pytest.fixture(scope="session")
def sample_videos() -> dict[str, Path]:
    return {k: SAMPLES / f for k, f in SAMPLE_FILES.items() if (SAMPLES / f).is_file()}


def require_sample(sample_videos: dict[str, Path], key: str) -> Path:
    if key not in sample_videos:
        pytest.skip(f"sample video '{key}' not present (run scripts/fetch_samples.py)")
    return sample_videos[key]


def require_model(asset_id: str = "mediapipe_pose_full") -> None:
    """Skip a model test when its weights have not been downloaded into data/models."""
    from app.vision.assets import get_asset

    rel = get_asset(asset_id).rel_path
    if not (REAL_MODELS / rel).is_file():
        pytest.skip(f"model weights '{asset_id}' not present (run `make models`)")


def wait_for_job(client, job_id: str, timeout: float = 120.0) -> dict:
    """Poll the jobs API until the job reaches a terminal state."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in {"completed", "failed", "cancelled", "interrupted"}:
            return job
        time.sleep(0.1)
    raise TimeoutError(f"job {job_id} did not finish within {timeout}s")
