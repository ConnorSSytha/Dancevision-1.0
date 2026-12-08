"""User preferences (persisted in the app_settings table under key 'preferences')."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from app.schemas.common import APIModel, BBoxSource, DevicePreference, PoseBackendId, Recon3DBackendId


class UserPreferences(APIModel):
    # ---- models ----
    pose_backend: PoseBackendId = "mediapipe"
    mediapipe_variant: Literal["lite", "full", "heavy"] = "full"
    rtmpose_variant: str = "rtmpose-m-halpe26"
    rtmpose_bbox_source: BBoxSource = "detector"
    recon3d_backend: Recon3DBackendId = "mediapipe_world"
    segmentation_variant: str = "sam2.1-hiera-tiny"
    # ---- hardware ----
    device_preferences: dict[str, DevicePreference] = Field(
        default_factory=dict,
        description="Per-backend device preference keyed by backend id (default 'auto').",
    )
    cuda_device_index: int = Field(0, ge=0)
    # ---- inference quality ----
    processing_fps: float | None = Field(
        None, gt=0, le=120, description="Analyze at this frame rate (None = every frame)"
    )
    max_processing_resolution: int = Field(1280, ge=256, le=3840)
    segmentation_sample_fps: float = Field(10.0, ge=1, le=30)
    reliability_threshold: float = Field(0.5, ge=0, le=1)
    # ---- capture ----
    camera_device_id: str | None = None
    microphone_device_id: str | None = None
    mirror_webcam_preview: bool = True
    countdown_seconds: int = Field(3, ge=0, le=10)
    recording_resolution: Literal["480p", "720p", "1080p"] = "720p"
    # ---- storage / memory ----
    unload_models_after_job: bool = False
    keep_original_uploads: bool = True
    # ---- privacy ----
    allow_model_downloads: bool = Field(
        True, description="The only network access DanceVision performs; user-triggered."
    )
