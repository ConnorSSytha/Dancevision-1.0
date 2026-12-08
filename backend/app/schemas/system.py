"""Hardware, model-backend, storage and privacy status schemas."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from app.schemas.common import APIModel, UTCDateTime

AcceleratorKind = Literal["cuda", "mps", "coreml", "metal", "cpu"]
BackendKind = Literal["pose2d", "pose3d", "segmentation", "reconstruction3d", "detector"]


class AcceleratorInfo(APIModel):
    kind: AcceleratorKind
    name: str
    available: bool
    index: int | None = None
    memory_total_bytes: int | None = None
    memory_free_bytes: int | None = None
    details: dict[str, Any] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)


class HardwareInfo(APIModel):
    platform: str
    os_version: str
    machine: str
    cpu_name: str
    cpu_count: int
    ram_total_bytes: int
    ram_available_bytes: int
    python_version: str
    library_versions: dict[str, str | None] = Field(default_factory=dict)
    onnxruntime_providers: list[str] = Field(default_factory=list)
    accelerators: list[AcceleratorInfo] = Field(default_factory=list)
    detected_at: UTCDateTime


class DeviceValidation(APIModel):
    """Result of actually running a warm-up inference of a backend on a device.

    A device is only reported as active after this succeeds — the presence of a GPU is never
    taken as proof that a model can use it."""

    device: str
    ok: bool
    latency_ms: float | None = None
    error: str | None = None
    validated_at: UTCDateTime
    note: str | None = None


class BackendStatus(APIModel):
    id: str = Field(..., description="mediapipe_pose | rtmpose | yolox_detector | sam2 | sam3 | sam3d_body")
    name: str
    kind: BackendKind
    provides: list[str] = Field(default_factory=list)
    optional: bool = True
    installed: bool
    weights_available: bool
    available: bool
    unavailable_reason: str | None = None
    loaded: bool = False
    active_device: str | None = None
    candidate_devices: list[str] = Field(default_factory=list)
    validations: list[DeviceValidation] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    variants: list[str] = Field(default_factory=list)
    default_variant: str | None = None
    loaded_variant: str | None = None
    last_inference_ms: float | None = None
    last_processing_fps: float | None = None


class ModelAsset(APIModel):
    id: str
    backend_id: str
    name: str
    variant: str
    url: str | None = None
    filename: str
    size_bytes: int | None = None
    downloaded: bool
    path: str | None = None
    license: str
    gated: bool = False
    auto_download: bool = True
    notes: str | None = None
    download_job_id: str | None = None


class StorageInfo(APIModel):
    data_dir: str
    total_bytes: int
    videos_bytes: int
    analysis_bytes: int
    models_bytes: int
    cache_bytes: int
    disk_free_bytes: int


class PrivacyInfo(APIModel):
    local_only: bool = True
    bind_host: str
    network_features: list[str] = Field(default_factory=list)
    third_party_notes: list[str] = Field(default_factory=list)


class SystemStatus(APIModel):
    app_version: str
    hardware: HardwareInfo | None = None
    backends: list[BackendStatus] = Field(default_factory=list)
    models: list[ModelAsset] = Field(default_factory=list)
    storage: StorageInfo
    privacy: PrivacyInfo
    validation_job_id: str | None = None
    validation_in_progress: bool = False
