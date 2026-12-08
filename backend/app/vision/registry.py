"""Model backend registry: lazy loading, unloading, per-device validation, device resolution.

Every ML backend (MediaPipe, RTMPose, YOLOX, SAM 2, SAM 3D Body) subclasses
``ManagedBackend``. Rules enforced here:

* A device is only used after ``validate(device)`` actually ran a warm-up inference on it and
  succeeded. GPU presence alone never counts (requirement: "never assume a model supports a GPU
  simply because the GPU exists").
* Heavy imports happen lazily inside backend methods so that a missing optional package only
  marks that backend unavailable (``check_installed``) instead of breaking the app.
* ``ensure_loaded`` is thread-safe; ``unload`` frees accelerator memory.
* ``run_with_oom_fallback`` retries on CPU after an accelerator out-of-memory error, and
  records a warning (never silently).
"""

from __future__ import annotations

import gc
import logging
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, TypeVar

from app.core.errors import ModelUnavailableError, NotFoundError
from app.database.models import utcnow
from app.schemas.system import BackendStatus, DeviceValidation
from app.vision.assets import assets_for_backend, is_downloaded

log = logging.getLogger("dancevision.registry")

T = TypeVar("T")

VALIDATION_NOTE = (
    "Warm-up inference on a synthetic frame: confirms the runtime executes on this device; "
    "it does not measure accuracy."
)


class ManagedBackend(ABC):
    id: str = ""
    name: str = ""
    kind: str = "pose2d"  # pose2d | pose3d | segmentation | reconstruction3d | detector
    provides: tuple[str, ...] = ()
    optional: bool = True

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._validations: dict[str, DeviceValidation] = {}
        self._loaded_variant: str | None = None
        self._active_device: str | None = None
        self._warnings: list[str] = []
        self.last_inference_ms: float | None = None
        self.last_processing_fps: float | None = None

    # ------------------------------------------------------------------ to implement
    @abstractmethod
    def check_installed(self) -> tuple[bool, str | None]:
        """(ok, reason-if-not). Must not raise; import lazily inside."""

    @abstractmethod
    def candidate_devices(self) -> list[str]:
        """Devices worth trying, best first (e.g. ['gpu', 'cpu'], ['coreml', 'cpu'],
        ['mps', 'cpu'], ['cuda:0', 'cpu']). Only include devices the runtime could plausibly
        use on this machine; validation decides."""

    @abstractmethod
    def _validate_on(self, device: str, variant: str) -> None:
        """Load a model instance for ``variant`` on ``device`` and run one warm-up inference on a
        synthetic input. Raise on any failure. May reuse/keep the loaded model."""

    @abstractmethod
    def _load(self, variant: str, device: str) -> None:
        """Load weights for inference. Called under lock."""

    @abstractmethod
    def _unload(self) -> None:
        """Release the model and its memory. Called under lock."""

    # ------------------------------------------------------------------ variants / weights
    def variants(self) -> list[str]:
        return [a.variant for a in assets_for_backend(self.id)]

    def default_variant(self) -> str | None:
        v = self.variants()
        return v[0] if v else None

    def check_weights(self, variant: str | None = None) -> tuple[bool, str | None]:
        assets = assets_for_backend(self.id)
        if variant is not None:
            assets = [a for a in assets if a.variant == variant]
        if not assets:
            return False, f"No model files are defined for variant '{variant}'."
        if any(is_downloaded(a) for a in assets):
            return True, None
        a = assets[0]
        if a.gated or a.kind == "manual":
            return False, f"Model weights not present. {a.notes or ''}".strip()
        return False, f"Model weights not downloaded ({a.name}). Download them on the System page or run `make models`."

    def downloaded_variants(self) -> list[str]:
        return [a.variant for a in assets_for_backend(self.id) if is_downloaded(a)]

    # ------------------------------------------------------------------ validation
    def validate(self, device: str, variant: str | None = None) -> DeviceValidation:
        variant = variant or self.preferred_downloaded_variant()
        t0 = time.perf_counter()
        try:
            if variant is None:
                raise ModelUnavailableError("No downloaded model variant to validate with.")
            with self._lock:
                self._validate_on(device, variant)
            v = DeviceValidation(
                device=device,
                ok=True,
                latency_ms=round((time.perf_counter() - t0) * 1000, 1),
                validated_at=utcnow(),
                note=VALIDATION_NOTE,
            )
        except Exception as e:  # noqa: BLE001 - every failure is reported, none hidden
            log.warning("validation of %s on %s failed: %s", self.id, device, e)
            v = DeviceValidation(
                device=device,
                ok=False,
                error=f"{type(e).__name__}: {e}"[:500],
                validated_at=utcnow(),
                note=VALIDATION_NOTE,
            )
            free_accelerator_memory()
        self._validations[device] = v
        return v

    def validate_all(self) -> list[DeviceValidation]:
        ok, _ = self.check_installed()
        wok, _ = self.check_weights()
        if not (ok and wok):
            return []
        return [self.validate(d) for d in self.candidate_devices()]

    def validations(self) -> list[DeviceValidation]:
        return list(self._validations.values())

    def preferred_downloaded_variant(self) -> str | None:
        dl = self.downloaded_variants()
        dv = self.default_variant()
        if dv in dl:
            return dv
        return dl[0] if dl else None

    # ------------------------------------------------------------------ device resolution
    def resolve_device(self, preference: str = "auto") -> str:
        """Pick a *validated* device according to preference ('auto' | 'cpu' | 'accelerator').
        Validates lazily if needed. Raises ModelUnavailableError when nothing works."""
        candidates = self.candidate_devices()
        accel = [d for d in candidates if d != "cpu"]
        order: list[str]
        if preference == "cpu":
            order = ["cpu"] if "cpu" in candidates else []
        elif preference == "accelerator":
            order = accel
        else:
            order = accel + (["cpu"] if "cpu" in candidates else [])
        errors: list[str] = []
        for d in order:
            v = self._validations.get(d) or self.validate(d)
            if v.ok:
                return d
            errors.append(f"{d}: {v.error}")
        what = {"cpu": "CPU", "accelerator": "a hardware accelerator"}.get(preference, "any device")
        raise ModelUnavailableError(
            f"{self.name} could not run on {what}.",
            hint="; ".join(errors) or "No compatible device found. Check the Hardware section of the System page.",
        )

    # ------------------------------------------------------------------ load / unload
    def ensure_loaded(self, variant: str, device: str) -> None:
        with self._lock:
            if self._loaded_variant == variant and self._active_device == device:
                return
            if self._loaded_variant is not None:
                self._unload_locked()
            ok, reason = self.check_installed()
            if not ok:
                raise ModelUnavailableError(f"{self.name} is not installed.", hint=reason)
            wok, wreason = self.check_weights(variant)
            if not wok:
                raise ModelUnavailableError(f"{self.name} ({variant}) is not available.", hint=wreason)
            t0 = time.perf_counter()
            self._load(variant, device)
            self._loaded_variant = variant
            self._active_device = device
            log.info("loaded %s/%s on %s in %.2fs", self.id, variant, device, time.perf_counter() - t0)

    def unload(self) -> None:
        with self._lock:
            self._unload_locked()

    def _unload_locked(self) -> None:
        if self._loaded_variant is None:
            return
        try:
            self._unload()
        finally:
            self._loaded_variant = None
            self._active_device = None
            free_accelerator_memory()

    @property
    def loaded(self) -> bool:
        return self._loaded_variant is not None

    @property
    def loaded_variant(self) -> str | None:
        return self._loaded_variant

    @property
    def active_device(self) -> str | None:
        return self._active_device

    def add_warning(self, message: str) -> None:
        if message not in self._warnings:
            self._warnings.append(message)

    def record_inference(self, ms: float | None = None, fps: float | None = None) -> None:
        if ms is not None:
            self.last_inference_ms = round(ms, 2)
        if fps is not None:
            self.last_processing_fps = round(fps, 2)

    # ------------------------------------------------------------------ OOM fallback
    def run_with_oom_fallback(
        self,
        fn: Callable[[], T],
        *,
        variant: str,
        on_warning: Callable[[str], None] | None = None,
    ) -> T:
        """Run ``fn``; if it fails with an out-of-memory error on an accelerator, reload the
        model on CPU and retry once. The fallback is reported via ``on_warning``."""
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            if not is_oom_error(e) or self._active_device in (None, "cpu"):
                raise
            msg = (
                f"{self.name} ran out of memory on {self._active_device}; "
                "falling back to CPU (slower)."
            )
            log.warning(msg)
            if on_warning:
                on_warning(msg)
            self.add_warning(msg)
            self.unload()
            self.ensure_loaded(variant, "cpu")
            return fn()

    # ------------------------------------------------------------------ status
    def status(self) -> BackendStatus:
        installed, ireason = self.check_installed()
        weights, wreason = self.check_weights() if installed else (False, None)
        vals = self.validations()
        any_ok = any(v.ok for v in vals)
        all_failed = bool(vals) and not any_ok
        available = installed and weights and not all_failed
        reason = None
        if not installed:
            reason = ireason
        elif not weights:
            reason = wreason
        elif all_failed:
            reason = "Validation failed on every device: " + "; ".join(
                f"{v.device}: {v.error}" for v in vals
            )
        return BackendStatus(
            id=self.id,
            name=self.name,
            kind=self.kind,  # type: ignore[arg-type]
            provides=list(self.provides),
            optional=self.optional,
            installed=installed,
            weights_available=weights,
            available=available,
            unavailable_reason=reason,
            loaded=self.loaded,
            active_device=self._active_device,
            candidate_devices=self.candidate_devices() if installed else [],
            validations=vals,
            warnings=list(self._warnings),
            variants=self.variants(),
            default_variant=self.default_variant(),
            loaded_variant=self._loaded_variant,
            last_inference_ms=self.last_inference_ms,
            last_processing_fps=self.last_processing_fps,
        )


# ====================================================================== helpers
def is_oom_error(e: BaseException) -> bool:
    text = f"{type(e).__name__}: {e}".lower()
    return any(
        s in text
        for s in (
            "out of memory",
            "outofmemoryerror",
            "mps backend out of memory",
            "failed to allocate",
            "cudnn_status_alloc_failed",
            "insufficient memory",
        )
    )


def free_accelerator_memory() -> None:
    gc.collect()
    try:
        import torch  # noqa: PLC0415

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if hasattr(torch, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:  # noqa: BLE001 - torch is optional
        pass


class BackendRegistry:
    def __init__(self) -> None:
        self._backends: dict[str, ManagedBackend] = {}
        self.registration_errors: dict[str, str] = {}

    def register(self, backend: ManagedBackend) -> None:
        self._backends[backend.id] = backend

    def get(self, backend_id: str) -> ManagedBackend:
        try:
            return self._backends[backend_id]
        except KeyError:
            raise NotFoundError(
                f"Model backend '{backend_id}' is not registered.",
                hint=self.registration_errors.get(backend_id),
            ) from None

    def maybe_get(self, backend_id: str) -> ManagedBackend | None:
        return self._backends.get(backend_id)

    def all(self) -> list[ManagedBackend]:
        return list(self._backends.values())

    def statuses(self) -> list[BackendStatus]:
        return [b.status() for b in self._backends.values()]

    def unload_all(self) -> None:
        for b in self._backends.values():
            try:
                b.unload()
            except Exception:  # noqa: BLE001
                log.exception("failed to unload %s", b.id)

    def validate_all(
        self,
        progress: Callable[[float, str], None] | None = None,
        check_cancelled: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        out: dict[str, Any] = {}
        backends = self.all()
        for i, b in enumerate(backends):
            if check_cancelled:
                check_cancelled()
            if progress:
                progress(i / max(len(backends), 1), f"Validating {b.name}")
            vals = b.validate_all()
            out[b.id] = [v.model_dump(mode="json") for v in vals]
            # Validation loads models; free them so startup does not pin memory.
            b.unload()
        if progress:
            progress(1.0, "Validation complete")
        return out


_registry: BackendRegistry | None = None


def get_registry() -> BackendRegistry:
    global _registry
    if _registry is None:
        _registry = BackendRegistry()
        from app.vision.backends import register_backends  # noqa: PLC0415

        register_backends(_registry)
    return _registry


def reset_registry() -> None:
    global _registry
    if _registry is not None:
        _registry.unload_all()
    _registry = None
