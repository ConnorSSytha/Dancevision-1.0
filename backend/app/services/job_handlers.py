"""Wires every module's job handlers into the JobManager.

Each module exposes ``register(manager: JobManager) -> None``. Import failures are recorded and
surfaced (the affected job types then report "not available" with a hint) rather than crashing
the whole app — basic functionality must keep working if an optional module breaks.
"""

from __future__ import annotations

import importlib
import logging

from app.services.jobs import JobManager

log = logging.getLogger("dancevision.jobs")

HANDLER_MODULES: tuple[str, ...] = (
    "app.services.ingest",  # ingest_video
    "app.vision.jobs",  # pose_analysis, validate_models, download_model
    "app.analysis.jobs",  # comparison
    "app.analysis.precision3d",  # precision3d
)

registration_errors: dict[str, str] = {}


def register_all(manager: JobManager) -> dict[str, str]:
    registration_errors.clear()
    for module_path in HANDLER_MODULES:
        try:
            module = importlib.import_module(module_path)
            module.register(manager)
        except Exception as e:  # noqa: BLE001
            log.exception("failed to register job handlers from %s", module_path)
            registration_errors[module_path] = f"{type(e).__name__}: {e}"
    return dict(registration_errors)
