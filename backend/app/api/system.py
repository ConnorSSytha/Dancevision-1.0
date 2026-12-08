"""System status, hardware, model management.

* ``GET /api/health``: liveness (no DB/model access).
* ``GET /api/system/status``: cached hardware detection (``None`` while detecting), every model
  backend's status (including backends that failed to register), model files, storage usage,
  privacy facts and the latest model-validation job.
* ``POST /api/system/validate``: queue a ``validate_models`` job (real warm-up inference per device).
* ``POST /api/system/models/{asset_id}/download``: queue a ``download_model`` job (403 when
  downloads are turned off in preferences, 409 for gated/manual models).
* ``DELETE /api/system/data?confirm=DELETE``: delete every project (rows + files) and caches;
  keeps downloaded models and preferences.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import db_session
from app.core import hardware
from app.core.config import APP_VERSION, get_settings
from app.core.errors import AppError, ConflictError, ValidationError
from app.database import models as m
from app.schemas.common import OkResponse
from app.schemas.jobs import Job
from app.schemas.system import BackendStatus, HardwareInfo, ModelAsset, PrivacyInfo, SystemStatus
from app.services import storage
from app.services.jobs import get_job_manager
from app.services.preferences import get_preferences
from app.vision import assets
from app.vision.registry import get_registry
from app.vision.sam2_guide import sam2_status
from app.vision.sam3_engine import SAM3_COMMIT, SAM3_HF_REPO, SAM3_HF_REVISION, sam3_status

router = APIRouter(prefix="/api", tags=["system"])

PRIVACY_NOTES = [
    "The MediaPipe library contains Google usage-logging code paths (play.googleapis.com/log). "
    "DanceVision itself sends no video, pose or usage data anywhere; see docs/PRIVACY.md.",
]


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": APP_VERSION}


_BACKEND_NAMES = {
    "rtmpose": "RTMPose",
    "yolox_detector": "YOLOX person detector",
    "sam2": "Meta SAM 2",
    "sam3": "Meta SAM 3",
    "sam3d_body": "Meta SAM 3D Body",
}
_BACKEND_KINDS = {
    "rtmpose": "pose2d",
    "yolox_detector": "detector",
    "sam2": "segmentation",
    "sam3d_body": "reconstruction3d",
}


def _tracker_statuses() -> list[BackendStatus]:
    """The Thorough Analysis mask trackers: SAM 2.1 (default) and SAM 3 (opt-in, own environment)."""
    sam2_ok, sam2_why = sam2_status()
    sam3 = sam3_status()
    runtime = sam3.get("runtime") or {}
    checks = sam3["checks"]
    return [
        BackendStatus(
            id="sam2", name="Meta SAM 2.1 Hiera-Tiny — Thorough dancer tracker (default)", kind="segmentation",
            provides=["dancer_tracking"], installed=sam2_ok, weights_available=sam2_ok, available=sam2_ok,
            unavailable_reason=sam2_why, candidate_devices=["mps", "cpu"],
        ),
        BackendStatus(
            id="sam3", name="Meta SAM 3 — Thorough dancer tracker (opt-in)", kind="segmentation",
            provides=["dancer_tracking"],
            installed=bool(checks["environment"] and checks["code"]),
            weights_available=bool(checks["checkpoint"]),
            available=bool(sam3["available"]),
            unavailable_reason=None if sam3["available"] else f"{sam3['reason']} {sam3['hint']}",
            candidate_devices=["cuda"],
            active_device=runtime.get("gpu") if sam3["available"] else None,
            warnings=[] if sam3["verified_inference"] or not sam3["available"] else
            ["Set up but not yet verified by `make sam3-smoke` on this computer."],
            variants=[f"{SAM3_HF_REPO}@{SAM3_HF_REVISION[:12]} · code {SAM3_COMMIT[:12]}"],
        ),
    ]  # fmt: skip


def _backend_statuses() -> list[BackendStatus]:
    registry = get_registry()
    statuses = registry.statuses() + _tracker_statuses()
    known = {s.id for s in statuses}
    for backend_id, err in registry.registration_errors.items():
        if backend_id in known:
            continue
        statuses.append(
            BackendStatus(
                id=backend_id,
                name=_BACKEND_NAMES.get(backend_id, backend_id),
                kind=_BACKEND_KINDS.get(backend_id, "pose2d"),  # type: ignore[arg-type]
                installed=False,
                weights_available=False,
                available=False,
                unavailable_reason=err,
            )
        )
    return statuses


def _model_assets() -> list[ModelAsset]:
    manager = get_job_manager()
    out = []
    for spec in assets.MODEL_ASSETS:
        active = manager.list(active_only=True, target_id=spec.id, limit=1)
        downloaded = assets.is_downloaded(spec)
        out.append(
            ModelAsset(
                id=spec.id,
                backend_id=spec.backend_id,
                name=spec.name,
                variant=spec.variant,
                url=spec.url,
                filename=spec.rel_path,
                size_bytes=spec.size_bytes,
                downloaded=downloaded,
                path=spec.rel_path if downloaded else None,
                license=spec.license,
                gated=spec.gated,
                auto_download=spec.auto_download,
                notes=spec.notes,
                download_job_id=active[0].id if active else None,
            )
        )
    return out


@router.get("/system/status", response_model=SystemStatus)
def system_status(db: Session = Depends(db_session)) -> SystemStatus:
    settings = get_settings()
    latest_validation = db.scalars(
        select(m.Job).where(m.Job.type == "validate_models").order_by(m.Job.created_at.desc()).limit(1)
    ).first()
    in_progress = latest_validation is not None and latest_validation.status in ("queued", "running")
    return SystemStatus(
        app_version=APP_VERSION,
        hardware=hardware.get_cached_hardware(),
        backends=_backend_statuses(),
        models=_model_assets(),
        storage=storage.storage_usage(),
        privacy=PrivacyInfo(
            local_only=settings.host in ("127.0.0.1", "localhost", "::1"),
            bind_host=settings.host,
            network_features=["Model downloads — only when you start one (System page or `make models`)."],
            third_party_notes=PRIVACY_NOTES,
        ),
        validation_job_id=latest_validation.id if latest_validation else None,
        validation_in_progress=in_progress,
    )


@router.get("/system/hardware", response_model=HardwareInfo)
def hardware_info(refresh: bool = False) -> HardwareInfo:
    if refresh:
        return hardware.refresh()
    return hardware.get_cached_hardware() or hardware.refresh()


@router.post("/system/validate", response_model=Job)
def validate_models() -> Job:
    manager = get_job_manager()
    if not manager.has_handler("validate_models"):
        raise AppError(
            "Model validation is not available in this build.",
            hint="Check the backend log for module import errors.",
            status_code=503,
        )
    return manager.submit("validate_models", {"reason": "user"}, message="Validating models")


@router.post("/system/models/{asset_id}/download", response_model=Job)
def download_model(asset_id: str, db: Session = Depends(db_session)) -> Job:
    spec = assets.get_asset(asset_id)
    if not get_preferences(db).allow_model_downloads:
        raise AppError(
            "Model downloads are turned off in your preferences.",
            hint="Run `make models` in the DanceVision folder, or set allow_model_downloads back to true (PUT /api/settings).",
            status_code=403,
            code="forbidden",
        )
    if spec.gated or spec.kind == "manual":
        raise ConflictError(f"{spec.name} must be installed manually.", hint=spec.notes)
    manager = get_job_manager()
    active = manager.list(active_only=True, target_id=asset_id, limit=1)
    if active:
        return active[0]
    if not manager.has_handler("download_model"):
        raise AppError(
            "Model downloads are not available in this build.",
            hint="Download from a terminal instead: make models",
            status_code=503,
        )
    return manager.submit("download_model", {"asset_id": asset_id}, target_id=asset_id, message=f"Downloading {spec.name}")


@router.delete("/system/models/{asset_id}", response_model=OkResponse)
def delete_model(asset_id: str) -> OkResponse:
    spec = assets.get_asset(asset_id)
    backend = get_registry().maybe_get(spec.backend_id)
    if backend is not None and backend.loaded_variant == spec.variant:
        backend.unload()
    assets.delete_asset(spec)
    storage.invalidate_usage_cache()
    return OkResponse(message=f"Deleted {spec.name}.")


@router.post("/system/backends/{backend_id}/unload", response_model=BackendStatus)
def unload_backend(backend_id: str) -> BackendStatus:
    backend = get_registry().get(backend_id)
    backend.unload()
    return backend.status()


@router.delete("/system/data", response_model=OkResponse)
def delete_all_data(
    confirm: str = Query(..., description="Must be the string DELETE"),
    db: Session = Depends(db_session),
) -> OkResponse:
    if confirm != "DELETE":
        raise ValidationError("Confirmation text did not match.", hint="Pass confirm=DELETE to proceed.")
    manager = get_job_manager()
    for job in manager.list(active_only=True, limit=1000):
        manager.cancel(job.id)
    projects = list(db.scalars(select(m.Project)))
    for p in projects:
        db.delete(p)
    db.commit()
    settings = get_settings()
    storage.remove_paths([settings.project_dir(p.id) for p in projects])
    for d in (settings.tmp_dir, settings.cache_dir):
        if d.exists():
            for child in d.iterdir():
                storage.remove_paths([child])
    storage.invalidate_usage_cache()
    return OkResponse(message=f"Deleted {len(projects)} project(s) and all their videos and results.")
