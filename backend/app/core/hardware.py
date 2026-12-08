"""Hardware detection (informational).

Detection runs once in a background thread at startup and is cached. It never imports heavy ML
frameworks just to look: library versions come from package metadata. Detecting an accelerator
is NOT the same as using it — which device each model actually runs on is decided by validation
in app.vision.registry and shown per backend. In this release pose inference runs on the CPU.
"""

from __future__ import annotations

import importlib.metadata as md
import importlib.util
import logging
import os
import platform
import subprocess
import sys
import threading

import psutil

from app.database.models import utcnow
from app.schemas.system import AcceleratorInfo, HardwareInfo

log = logging.getLogger("dancevision.hardware")

_LIBS = (
    "mediapipe",
    "numpy",
    "scipy",
    "opencv-contrib-python",
    "onnxruntime",
    "torch",
    "transformers",
    "rtmlib",
    "fastapi",
)

_cache: HardwareInfo | None = None
_lock = threading.Lock()
_thread: threading.Thread | None = None


def _version(dist: str) -> str | None:
    try:
        return md.version(dist)
    except md.PackageNotFoundError:
        return None


def _cpu_name() -> str:
    if sys.platform == "darwin":
        try:
            out = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=5
            )
            if out.returncode == 0 and out.stdout.strip():
                return out.stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            pass
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def _os_version() -> str:
    if sys.platform == "darwin":
        return f"macOS {platform.mac_ver()[0]}"
    return f"{platform.system()} {platform.release()}"


def detect_hardware() -> HardwareInfo:
    vm = psutil.virtual_memory()
    accelerators = [
        AcceleratorInfo(
            kind="cpu",
            name=_cpu_name(),
            available=True,
            details={"logical_cores": os.cpu_count()},
            notes=["Used for MediaPipe pose inference in this release."],
        )
    ]
    if sys.platform == "darwin" and platform.machine() == "arm64":
        accelerators.append(
            AcceleratorInfo(
                kind="metal",
                name="Apple GPU (unified memory)",
                available=True,
                memory_total_bytes=vm.total,
                notes=[
                    "Detected, not used in this release: GPU inference (MPS / Core ML / MediaPipe "
                    "GPU delegate) is not enabled until it is validated per model.",
                    "Unified memory is shared with the CPU.",
                ],
            )
        )
    providers: list[str] = []
    if importlib.util.find_spec("onnxruntime") is not None:
        try:
            import onnxruntime as ort  # light import

            providers = list(ort.get_available_providers())
        except Exception as e:  # noqa: BLE001
            log.warning("onnxruntime providers unavailable: %s", e)
    return HardwareInfo(
        platform=sys.platform,
        os_version=_os_version(),
        machine=platform.machine(),
        cpu_name=_cpu_name(),
        cpu_count=os.cpu_count() or 1,
        ram_total_bytes=vm.total,
        ram_available_bytes=vm.available,
        python_version=platform.python_version(),
        library_versions={lib: _version(lib) for lib in _LIBS},
        onnxruntime_providers=providers,
        accelerators=accelerators,
        detected_at=utcnow(),
    )


def _detect_into_cache() -> None:
    global _cache
    try:
        info = detect_hardware()
    except Exception:  # noqa: BLE001 - detection must never break the app
        log.exception("hardware detection failed")
        return
    with _lock:
        _cache = info


def start_background_detection() -> None:
    global _thread
    if _thread is not None and _thread.is_alive():
        return
    _thread = threading.Thread(target=_detect_into_cache, name="hardware-detect", daemon=True)
    _thread.start()


def get_cached_hardware() -> HardwareInfo | None:
    with _lock:
        return _cache


def refresh() -> HardwareInfo:
    _detect_into_cache()
    info = get_cached_hardware()
    return info if info is not None else detect_hardware()
