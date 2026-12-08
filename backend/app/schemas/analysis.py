"""Pose analysis schemas.

Coordinate conventions (see docs/DATA_FORMATS.md):
  * kp2d: working-video pixels, x right / y down, origin top-left.
  * kp3d: *estimated* metric-scale coordinates, camera-aligned axes (X = image right, Y = up,
    Z = toward the camera), origin at the hip midpoint. Single-camera depth is an estimate, not
    a measurement.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from app.schemas.common import (
    APIModel,
    BBoxSource,
    CameraView,
    DevicePreference,
    PoseBackendId,
    Recon3DBackendId,
    TaskStatus,
    UTCDateTime,
)


class AnalysisCreate(APIModel):
    """Every field is optional; unset fields fall back to the user's preferences."""

    backend: PoseBackendId | None = None
    variant: str | None = Field(None, description="MediaPipe variant override. Thorough defaults to Heavy and Standard uses the model preference.")
    recon3d: Recon3DBackendId | None = None
    segmentation_id: str | None = Field(None, description="Use a completed SAM 2 track")
    bbox_source: BBoxSource | None = Field(
        None, description="RTMPose top-down box source (default from preferences)"
    )
    start_s: float | None = Field(None, ge=0, description="Default: video trim start")
    end_s: float | None = Field(None, ge=0, description="Default: video trim end")
    processing_fps: float | None = Field(None, gt=0, le=120)
    mode: Literal["standard", "thorough"] | None = Field(
        None,
        description="'thorough' (opt-in, slower): MediaPipe Heavy by default at the working video's native frame rate, "
        "a full-body track box, and a recovery stage that retries weak spans with a wider crop or the "
        "full frame. Default: 'standard'.",
    )
    tracker: Literal["sam2", "sam3"] | None = Field(
        None,
        description="Thorough only: the mask tracker that follows the selected dancer. 'sam2' (SAM 2.1, the default) or "
        "'sam3' (opt-in Meta SAM 3 in its own CUDA environment, with identity verification before a track resumes; "
        "MediaPipe Heavy only). A SAM 3 job that cannot run SAM 3 falls back to SAM 2.1 and records why.",
    )
    max_resolution: int | None = Field(None, ge=256, le=3840)
    device: DevicePreference | None = None
    force: bool = Field(False, description="Ignore cached results and re-run inference")


class CameraViewEstimate(APIModel):
    dominant: CameraView = "unknown"
    yaw_median_deg: float | None = None
    yaw_iqr_deg: float | None = None
    fractions: dict[str, float] = Field(default_factory=dict)


class CoverageGap(APIModel):
    """A stretch of frames without a usable pose for the selected dancer."""

    start_s: float
    end_s: float
    reason: Literal["lost", "ambiguous", "low_confidence"]
    detail: str | None = None


class IdentityBreak(APIModel):
    """Where verification of the selected dancer stopped (SAM 3 tracker mode)."""

    direction: Literal["forward", "backward"] = Field(..., description="Walk direction away from the selection frame")
    kind: Literal["lost", "position", "size", "look"]
    time_s: float
    reappeared_s: float | None = Field(None, description="First mask sample after the break (may be someone else)")
    look_distance: float | None = None


class IdentityReacquisition(APIModel):
    direction: Literal["forward", "backward"]
    break_kind: Literal["lost", "position", "size", "look"]
    break_s: float
    reappeared_s: float | None = None
    verified_s: float = Field(..., description="First sample verified as the selected dancer again")
    confirmed_s: float
    delay_s: float | None = Field(None, description="From the mask reappearing to verification")
    gap_s: float = Field(..., description="From the break to verification")


class AnchorRequest(APIModel):
    """A stretch where the mask shows somebody the gate could not verify: draw the dancer again here."""

    start_s: float
    end_s: float
    reason: str


class IdentityGateSummary(APIModel):
    """Identity verification of mask samples against the user's selection: the full gate (SAM 3
    tracker mode) or only its jump handling (``mode: "jumps"``, the default SAM 2.1 mode)."""

    version: int = 1
    mode: Literal["gate", "jumps"] = "gate"
    anchor_ok: bool = True
    reason: str | None = None
    verified_samples: int = 0
    unverified_samples: int = 0
    lost_samples: int = 0
    blocked_frames: int = Field(0, description="Frames kept as gaps because no verified mask covered them")
    tracker_flags_replaced: int = Field(
        0, description="The mask tracker's own position/size flags, re-judged against the last verified sample"
    )
    held_frames: int = Field(0, description="Frames next to a break guided by the nearest verified sample's box")
    breaks: list[IdentityBreak] = Field(default_factory=list)
    reacquisitions: list[IdentityReacquisition] = Field(default_factory=list)
    anchor_requests: list[AnchorRequest] = Field(default_factory=list)
    look_distance_median: float | None = None
    settings: dict[str, Any] = Field(default_factory=dict)


class RecoverySummary(APIModel):
    """What Thorough Analysis did beyond the standard tracking pass."""

    mode: Literal["thorough"] = "thorough"
    running_mode: Literal["IMAGE", "VIDEO"] = "IMAGE"
    frames_analyzed: int = 0
    weak_frames: int = Field(
        0, description="Frames without the dancer, or with unreliable knees/ankles, after tracking"
    )
    frames_retried: int = 0
    recovered_frames: int = Field(0, description="Frames where a retry found the selected dancer again")
    recovered_leg_frames: int = Field(
        0, description="Frames where a retry supplied better-supported leg annotations"
    )
    retry_outcomes: dict[str, int] = Field(default_factory=dict)
    unresolved_gaps: list[CoverageGap] = Field(default_factory=list)
    detector_calls: int = 0
    detector_calls_tracking: int = 0
    video_resets: int = 0
    tracking_seconds: float | None = None
    recovery_seconds: float | None = None
    guide_used: Literal["sam3", "sam2", "tracker"] = Field("tracker", description="Which method actually followed the dancer")
    guide_reason: str | None = Field(None, description="Why no mask tracker was used (when none was)")
    tracker_requested: Literal["sam2", "sam3"] | None = Field(None, description="The mask tracker the request asked for")
    tracker_fallback_reason: str | None = Field(None, description="Why the requested tracker (SAM 3) did not run")
    tracker_runtime: dict[str, Any] | None = Field(None, description="What the mask tracker that ran reported (engine, versions, device)")
    pose_model: str | None = Field(None, description="Pose model of the first pass and the retries")
    identity_gate: IdentityGateSummary | None = Field(None, description="SAM 3 tracker mode: identity verification")
    jump_check: IdentityGateSummary | None = Field(
        None, description="Default SAM 2.1 mode: mask jumps judged against the last trusted mask; a jumped mask is "
        "trusted again after a stable run that looks like the selected dancer",
    )
    guided_frames: int = Field(0, description="Frames whose MediaPipe crop was guided by the mask")
    sam_samples: int = 0
    sam_stride: int | None = None
    sam_seconds: float | None = None
    sam_device: str | None = None
    sam_flags: list[dict[str, Any]] = Field(default_factory=list, description="Sudden mask changes: position, size, lost")
    heavy_retries: int = 0
    heavy_recovered: int = 0
    joint_recovery_version: int | None = None
    recovered_joints: dict[str, int] = Field(default_factory=dict, description="Accepted retry annotations by joint")
    uncertain_joints: dict[str, int] = Field(default_factory=dict, description="Withheld annotations by joint")
    repair: dict[str, Any] | None = Field(None, description="'Fix tracking here': the re-tracked interval and its effect")


class AnalysisQuality(APIModel):
    frames_total: int
    frames_detected: int
    detection_rate: float
    mean_confidence: float
    per_joint_confidence: dict[str, float] = Field(default_factory=dict)
    low_confidence_joints: list[str] = Field(default_factory=list)
    missing_joints: list[str] = Field(
        default_factory=list, description="Joints the backend's skeleton does not provide"
    )
    jitter_index: float | None = Field(
        None, description="Median frame-to-frame acceleration / body scale (lower = steadier)"
    )
    outlier_frames: int = 0
    camera_view: CameraViewEstimate = Field(default_factory=CameraViewEstimate)
    body_scale_px_median: float | None = None
    identity_switch_suspects_s: list[float] = Field(default_factory=list)
    mask_consistency: float | None = Field(
        None, description="Fraction of confident joints inside/near the SAM 2 mask"
    )
    frame_status_counts: dict[str, int] = Field(default_factory=dict)
    gaps: list[CoverageGap] = Field(default_factory=list)
    recovery: RecoverySummary | None = Field(None, description="Thorough Analysis only")
    warnings: list[str] = Field(default_factory=list)


class PoseAnalysis(APIModel):
    id: str
    video_id: str
    project_id: str
    status: TaskStatus
    backend: str
    model_name: str
    recon3d_backend: str | None = None
    segmentation_id: str | None = None
    config: dict[str, Any] = Field(default_factory=dict)
    segment_start_s: float
    segment_end_s: float
    device: str | None = None
    processing_time_s: float | None = None
    frames_processed: int | None = None
    quality: AnalysisQuality | None = None
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None
    error_hint: str | None = None
    job_id: str | None = None
    cached: bool = False
    has_mesh: bool = False
    created_at: UTCDateTime
    completed_at: UTCDateTime | None = None


class JointRecoveryEvidence(APIModel):
    frame_index: int
    attempted: bool
    reasons: dict[str, list[str]]
    recovered_joints: list[str]
    uncertain_joints: list[str]
    retry_model: str | None = None
    retry_crop: str | None = None
    retry_box: list[int] | None = Field(None, description="Accepted crop [x1, y1, x2, y2] in working-video pixels")


class PoseData(APIModel):
    """Pose time series for playback overlays and the 3D viewer. Missing joints are null."""

    analysis_id: str
    video_id: str
    joint_names: list[str]
    bones: list[list[int]]
    image_width: int
    image_height: int
    timestamps: list[float]
    frame_indices: list[int]
    kp2d: list[list[list[float] | None]]
    conf2d: list[list[float]]
    kp3d: list[list[list[float] | None]] | None = None
    conf3d: list[list[float]] | None = None
    detected: list[bool]
    bbox: list[list[float] | None]
    frame_status: list[str] | None = Field(
        None, description="Per frame: tracked | low_confidence | lost | ambiguous | not_processed"
    )
    source_2d: str
    source_3d: str | None = None
    recovery_evidence: list[JointRecoveryEvidence] | None = None
    depth_is_estimated: bool = True
    coordinate_notes: str = (
        "kp2d: working-video pixels (x right, y down). kp3d: estimated coordinates in metres, "
        "X right, Y up, Z toward camera, origin at hip midpoint. Depth (Z) is a single-camera "
        "estimate, not a measurement."
    )


class MeshFaces(APIModel):
    analysis_id: str
    available: bool
    reason: str | None = None
    source: str | None = None
    faces: list[list[int]] = Field(default_factory=list)
    vertex_count: int = 0
    timestamps: list[float] = Field(default_factory=list)


class MeshFrame(APIModel):
    analysis_id: str
    time_s: float
    frame_index: int
    vertices: list[list[float]] = Field(default_factory=list, description="Same axes/origin as PoseData.kp3d")
