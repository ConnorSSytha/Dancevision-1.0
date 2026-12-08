"""Job handlers for the vision module: pose_analysis, validate_models, download_model."""

from __future__ import annotations

from app.services.jobs import JobContext, JobManager
from app.vision import assets
from app.vision.pipeline import on_pose_job_finished, on_pose_job_retried, run_pose_analysis
from app.vision.registry import get_registry


def _validate_models(ctx: JobContext, payload: dict) -> dict:
    return {
        "validations": get_registry().validate_all(
            progress=lambda f, msg: ctx.progress(f, msg), check_cancelled=ctx.check_cancelled
        )
    }


def _download_model(ctx: JobContext, payload: dict) -> dict:
    spec = assets.get_asset(payload["asset_id"])
    path = assets.download_asset(
        spec,
        progress=lambda f, msg: ctx.progress(f, f"Downloading {spec.name}", msg),
        check_cancelled=ctx.check_cancelled,
    )
    return {"asset_id": spec.id, "path": str(path)}


def register(manager: JobManager) -> None:
    manager.register(
        "pose_analysis",
        run_pose_analysis,
        lane="compute",
        on_finish=on_pose_job_finished,
        on_retry=on_pose_job_retried,
    )
    manager.register("validate_models", _validate_models, lane="compute")
    manager.register("download_model", _download_model, lane="light")
