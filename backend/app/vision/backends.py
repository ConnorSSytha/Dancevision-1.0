"""Registers every model backend with the registry.

Each entry is imported defensively: if a module fails to import (bug or missing optional
package at import time), the failure is recorded in ``registry.registration_errors`` and shown
on the System page instead of crashing the app. Backend modules should import heavy
dependencies lazily so this rarely triggers.
"""

from __future__ import annotations

import importlib
import logging

from app.vision.registry import BackendRegistry

log = logging.getLogger("dancevision.backends")

# (backend id, module path, class name) of backends shipped in this release.
BACKEND_CLASSES: tuple[tuple[str, str, str], ...] = (
    ("mediapipe_pose", "app.vision.pose.mediapipe_backend", "MediaPipePoseBackend"),
)

# Planned backends that are not part of this release (shown as unavailable with this reason). The
# Thorough mask trackers (SAM 2.1, SAM 3) are reported by app/api/system.py from their own checks.
DEFERRED_BACKENDS: dict[str, str] = {
    "rtmpose": "RTMPose top-down pose is planned for a later release.",
    "yolox_detector": "The YOLOX person detector (used with RTMPose) is planned for a later release.",
    "sam3d_body": "SAM 3D Body mesh reconstruction is planned for a later release (needs an NVIDIA GPU).",
}


def register_backends(registry: BackendRegistry) -> None:
    for backend_id, reason in DEFERRED_BACKENDS.items():
        registry.registration_errors[backend_id] = reason
    for backend_id, module_path, cls_name in BACKEND_CLASSES:
        try:
            module = importlib.import_module(module_path)
            cls = getattr(module, cls_name)
            registry.register(cls())
        except Exception as e:  # noqa: BLE001
            log.error("could not register backend %s (%s.%s): %s", backend_id, module_path, cls_name, e)
            registry.registration_errors[backend_id] = f"{type(e).__name__}: {e}"
