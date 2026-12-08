"""Model weight catalog and downloader.

All model weights live under ``Settings.models_dir``. Downloads are the only network access
DanceVision performs and only happen when the user triggers them (Settings page,
``scripts/download_models.py``, or ``make models``). After download, the app runs offline.

Integrity: when ``sha256`` is set, downloads are verified and rejected on mismatch.
"""

from __future__ import annotations

import hashlib
import logging
import shutil
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from app.core.config import get_settings
from app.core.errors import AppError, NotFoundError

log = logging.getLogger("dancevision.assets")

AssetKind = Literal["file", "zip_onnx", "hf_snapshot", "manual"]
ProgressFn = Callable[[float, str], None]
CancelFn = Callable[[], None]

_USER_AGENT = "DanceVision/0.1 (local model download)"


@dataclass(frozen=True)
class ModelAssetSpec:
    id: str
    backend_id: str
    variant: str
    name: str
    kind: AssetKind
    rel_path: str  # file path (kind=file) or directory (other kinds), relative to models_dir
    license: str
    url: str | None = None
    size_bytes: int | None = None
    sha256: str | None = None  # kind=file: the file; zip_onnx: the extracted primary file
    primary_file: str | None = None  # for directory kinds: file that must exist when complete
    hf_repo: str | None = None
    hf_allow_patterns: tuple[str, ...] | None = None
    gated: bool = False
    auto_download: bool = True
    notes: str | None = None


_MP = "https://storage.googleapis.com/mediapipe-models/pose_landmarker"
_MMPOSE = "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk"

MODEL_ASSETS: tuple[ModelAssetSpec, ...] = (
    ModelAssetSpec(
        id="mediapipe_pose_lite",
        backend_id="mediapipe_pose",
        variant="lite",
        name="MediaPipe Pose Landmarker (lite, float16, v1)",
        kind="file",
        rel_path="mediapipe/pose_landmarker_lite.task",
        sha256="59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a",
        url=f"{_MP}/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
        size_bytes=5777746,
        license="Apache-2.0",
    ),
    ModelAssetSpec(
        id="mediapipe_pose_full",
        backend_id="mediapipe_pose",
        variant="full",
        name="MediaPipe Pose Landmarker (full, float16, v1)",
        kind="file",
        rel_path="mediapipe/pose_landmarker_full.task",
        sha256="5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1",
        url=f"{_MP}/pose_landmarker_full/float16/1/pose_landmarker_full.task",
        size_bytes=9398198,
        license="Apache-2.0",
    ),
    ModelAssetSpec(
        id="mediapipe_pose_heavy",
        backend_id="mediapipe_pose",
        variant="heavy",
        name="MediaPipe Pose Landmarker (heavy, float16, v1)",
        kind="file",
        rel_path="mediapipe/pose_landmarker_heavy.task",
        sha256="64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b",
        url=f"{_MP}/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task",
        size_bytes=30664242,
        license="Apache-2.0",
    ),
    ModelAssetSpec(
        id="rtmpose_m_halpe26",
        backend_id="rtmpose",
        variant="rtmpose-m-halpe26",
        name="RTMPose-m Body7 Halpe-26 (body + feet), 256x192, ONNX",
        kind="zip_onnx",
        rel_path="rtmpose/rtmpose-m-halpe26",
        sha256="26f3a19e61304a600dfb82d1001d41d24343b89fc70a33ffc84657e0b0bf2ecf",
        url=f"{_MMPOSE}/rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.zip",
        size_bytes=52089522,
        primary_file="end2end.onnx",
        license="Apache-2.0",
        notes="Halpe-26 includes heels and big/small toes; input 192x256 (w x h).",
        auto_download=False,  # used by a later release (not by this one)
    ),
    ModelAssetSpec(
        id="yolox_tiny_humanart",
        backend_id="yolox_detector",
        variant="yolox-tiny-humanart",
        name="YOLOX-tiny person detector (Human-Art), ONNX",
        kind="zip_onnx",
        rel_path="detectors/yolox-tiny-humanart",
        sha256="ceb11c07298f95c50d7c5abeb906d03340c85f23aa79e3e66966e7fb6c307250",
        url=f"{_MMPOSE}/yolox_tiny_8xb8-300e_humanart-6f3252f9.zip",
        size_bytes=18887737,
        primary_file="end2end.onnx",
        license="Apache-2.0",
        notes="Input 416x416. Used to find dancer boxes for top-down RTMPose.",
        auto_download=False,  # used by a later release (not by this one)
    ),
    ModelAssetSpec(
        id="yolox_m_humanart",
        backend_id="yolox_detector",
        variant="yolox-m-humanart",
        name="YOLOX-m person detector (Human-Art), ONNX",
        kind="zip_onnx",
        rel_path="detectors/yolox-m-humanart",
        url=f"{_MMPOSE}/yolox_m_8xb8-300e_humanart-c2c7a14a.zip",
        size_bytes=94223081,
        primary_file="end2end.onnx",
        license="Apache-2.0",
        auto_download=False,
        notes="Input 640x640. More accurate, slower than tiny.",
    ),
    ModelAssetSpec(
        id="sam2_1_hiera_tiny",
        backend_id="sam2",
        variant="sam2.1-hiera-tiny",
        name="Meta SAM 2.1 Hiera-Tiny (Hugging Face Transformers format)",
        kind="hf_snapshot",
        rel_path="sam2/sam2.1-hiera-tiny",
        hf_repo="facebook/sam2.1-hiera-tiny",
        hf_allow_patterns=("*.json", "*.safetensors", "*.txt", "*.md"),
        size_bytes=155908064,
        primary_file="model.safetensors",
        license="Apache-2.0",
        notes="Official Meta weights (facebook/ org on Hugging Face).",
        auto_download=False,  # used by a later release (not by this one)
    ),
    ModelAssetSpec(
        id="sam2_1_hiera_small",
        backend_id="sam2",
        variant="sam2.1-hiera-small",
        name="Meta SAM 2.1 Hiera-Small (Hugging Face Transformers format)",
        kind="hf_snapshot",
        rel_path="sam2/sam2.1-hiera-small",
        hf_repo="facebook/sam2.1-hiera-small",
        hf_allow_patterns=("*.json", "*.safetensors", "*.txt", "*.md"),
        size_bytes=184305280,
        primary_file="model.safetensors",
        license="Apache-2.0",
        auto_download=False,
    ),
    ModelAssetSpec(
        id="sam3d_body_dinov3",
        backend_id="sam3d_body",
        variant="sam-3d-body-dinov3",
        name="Meta SAM 3D Body (DINOv3-H+ backbone, 840M params)",
        kind="manual",
        rel_path="sam3d_body/sam-3d-body-dinov3",
        hf_repo="facebook/sam-3d-body-dinov3",
        primary_file="model.ckpt",
        license="SAM License (gated; request access on Hugging Face)",
        gated=True,
        auto_download=False,
        notes=(
            "Gated checkpoint. Request access at huggingface.co/facebook/sam-3d-body-dinov3, then "
            "place model.ckpt, model_config.yaml and assets/mhr_model.pt in this directory. "
            "Upstream inference requires an NVIDIA CUDA GPU."
        ),
    ),
    ModelAssetSpec(
        id="sam3d_body_vith",
        backend_id="sam3d_body",
        variant="sam-3d-body-vith",
        name="Meta SAM 3D Body (ViT-H backbone, 631M params)",
        kind="manual",
        rel_path="sam3d_body/sam-3d-body-vith",
        hf_repo="facebook/sam-3d-body-vith",
        primary_file="model.ckpt",
        license="SAM License (gated; request access on Hugging Face)",
        gated=True,
        auto_download=False,
        notes="As sam-3d-body-dinov3, with the ViT-H backbone.",
    ),
)

_BY_ID = {a.id: a for a in MODEL_ASSETS}


def get_asset(asset_id: str) -> ModelAssetSpec:
    try:
        return _BY_ID[asset_id]
    except KeyError:
        raise NotFoundError(f"Unknown model asset '{asset_id}'") from None


def assets_for_backend(backend_id: str) -> list[ModelAssetSpec]:
    return [a for a in MODEL_ASSETS if a.backend_id == backend_id]


def asset_for(backend_id: str, variant: str) -> ModelAssetSpec:
    for a in MODEL_ASSETS:
        if a.backend_id == backend_id and a.variant == variant:
            return a
    raise NotFoundError(f"No model asset for backend '{backend_id}' variant '{variant}'")


def asset_root(spec: ModelAssetSpec) -> Path:
    return get_settings().models_dir / spec.rel_path


def asset_local_path(spec: ModelAssetSpec) -> Path:
    """Path of the file a backend should load (the .task / end2end.onnx / snapshot dir)."""
    root = asset_root(spec)
    if spec.kind == "file":
        return root
    if spec.kind == "hf_snapshot":
        return root
    return root / (spec.primary_file or "")


def is_downloaded(spec: ModelAssetSpec) -> bool:
    root = asset_root(spec)
    if spec.kind == "file":
        return root.is_file() and root.stat().st_size > 0
    if spec.primary_file:
        return (root / spec.primary_file).is_file()
    return root.is_dir() and any(root.iterdir())


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _stream_download(
    url: str, dest: Path, expected_size: int | None, progress: ProgressFn, check: CancelFn
) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    tmp = dest.with_name(dest.name + ".part")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as out:
            total = int(resp.headers.get("Content-Length") or expected_size or 0)
            done = 0
            while True:
                check()
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                if total:
                    progress(min(done / total, 1.0), f"{done / 1e6:.1f} / {total / 1e6:.1f} MB")
        if expected_size and tmp.stat().st_size != expected_size:
            raise AppError(
                f"Downloaded size {tmp.stat().st_size} does not match expected {expected_size}.",
                hint="The download may have been truncated; retry.",
            )
        tmp.replace(dest)
    finally:
        if tmp.exists():
            tmp.unlink()


def _safe_extract(zf: zipfile.ZipFile, target: Path) -> None:
    target = target.resolve()
    for member in zf.infolist():
        out = (target / member.filename).resolve()
        if not str(out).startswith(str(target)):
            raise AppError(f"Refusing to extract unsafe path from archive: {member.filename}")
    zf.extractall(target)


def download_asset(
    spec: ModelAssetSpec,
    progress: ProgressFn | None = None,
    check_cancelled: CancelFn | None = None,
) -> Path:
    """Download (and verify/extract) a model asset. Idempotent."""
    progress = progress or (lambda f, m: None)
    check = check_cancelled or (lambda: None)
    if is_downloaded(spec):
        return asset_local_path(spec)
    if spec.kind == "manual" or spec.gated:
        raise AppError(
            f"{spec.name} cannot be downloaded automatically.",
            hint=spec.notes,
            status_code=409,
        )
    root = asset_root(spec)
    settings = get_settings()
    if spec.kind == "file":
        assert spec.url
        _stream_download(spec.url, root, spec.size_bytes, progress, check)
        if spec.sha256 and _sha256(root) != spec.sha256:
            root.unlink(missing_ok=True)
            raise AppError(f"Checksum mismatch for {spec.name}; file removed.", hint="Retry the download.")
        return root
    if spec.kind == "zip_onnx":
        assert spec.url
        settings.tmp_dir.mkdir(parents=True, exist_ok=True)
        archive = settings.tmp_dir / f"{spec.id}.zip"
        _stream_download(spec.url, archive, spec.size_bytes, lambda f, m: progress(f * 0.9, m), check)
        staging = settings.tmp_dir / f"{spec.id}_extract"
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True)
        try:
            with zipfile.ZipFile(archive) as zf:
                _safe_extract(zf, staging)
            primary = spec.primary_file or "end2end.onnx"
            found = sorted(staging.rglob(primary))
            if not found:
                raise AppError(f"{primary} not found inside {spec.url}")
            if spec.sha256 and _sha256(found[0]) != spec.sha256:
                raise AppError(f"Checksum mismatch for {spec.name}.", hint="Retry the download.")
            src_dir = found[0].parent
            shutil.rmtree(root, ignore_errors=True)
            root.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(src_dir, root)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
            archive.unlink(missing_ok=True)
        progress(1.0, "Extracted")
        return asset_local_path(spec)
    if spec.kind == "hf_snapshot":
        try:
            from huggingface_hub import snapshot_download
        except ImportError as e:
            raise AppError(
                "huggingface_hub is not installed.",
                hint="Install the advanced requirements: pip install -r backend/requirements-advanced.txt",
            ) from e
        progress(0.05, f"Downloading {spec.hf_repo} from Hugging Face")
        check()
        snapshot_download(
            repo_id=spec.hf_repo,
            local_dir=str(root),
            allow_patterns=list(spec.hf_allow_patterns) if spec.hf_allow_patterns else None,
        )
        if not is_downloaded(spec):
            raise AppError(f"Download of {spec.hf_repo} finished but {spec.primary_file} is missing.")
        progress(1.0, "Downloaded")
        return root
    raise AppError(f"Unsupported asset kind {spec.kind}")


def delete_asset(spec: ModelAssetSpec) -> None:
    root = asset_root(spec)
    if root.is_dir():
        shutil.rmtree(root)
    elif root.exists():
        root.unlink()


def dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
