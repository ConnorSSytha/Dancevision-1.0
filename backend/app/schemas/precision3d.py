"""Precision 3D (opt-in): estimated single-camera 3D comparison on the confirmed music clock.

Every value here is an *estimate* from one camera per video. ``reliability`` says what may be shown:
``numeric`` (a number, labelled estimated), ``direction`` (only which way to change) or ``hidden``.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from app.schemas.common import APIModel, UTCDateTime
from app.schemas.comparison import MotionDifference, MotionMeasurement
from app.schemas.jobs import Job

Reliability3D = Literal["numeric", "direction", "hidden"]


class Motion3DBackend(APIModel):
    """A single-camera 3D backend and exactly what it still needs on this machine."""

    id: str
    name: str
    available: bool
    missing: list[str] = Field(default_factory=list)
    blocker: str | None = None


class Metric3D(APIModel):
    key: str
    label: str
    unit: Literal["deg", "leg", "arm"]
    kind: Literal["plane", "depth"] = Field(..., description="plane: mostly in the image plane; depth: mostly toward/away from the camera")
    reliability: Reliability3D
    why: str
    coverage: float = Field(..., description="Fraction of compared moments measured in both videos")
    noise: float | None = Field(None, description="Frame-to-frame noise (same unit), the larger of the two videos")
    uncertainty: float | None = Field(
        None, description="Flip test: median disagreement between the model's estimates from the original and the mirrored image (both videos combined)"
    )
    mean_diff: float | None = Field(None, description="Mean (yours - reference); only meaningful when reliability is numeric")
    mean_abs_diff: float | None = None


class Correction3D(APIModel):
    section: int = Field(..., description="0-based 8-count section (-1 = no 8-count layout)")
    count: int = Field(..., description="Count 1-8 inside the section (0 = no 8-count layout)")
    where: str
    ref_start_s: float
    ref_end_s: float
    loop_start_s: float
    loop_end_s: float
    metric: str
    label: str
    body_part: str
    side: Literal["left", "right"] | None = Field(None, description="The performer's own side")
    direction: Literal["less", "more"] = Field(..., description="Yours compared with the reference")
    action: str
    text: str
    difference: float | None = Field(None, description="Mean difference at that count; only for numeric metrics")
    unit: str
    reliability: Literal["numeric", "direction"]
    consistency: float
    coverage: float
    score: float
    uncertainty: float | None = Field(None, description="Flip-test disagreement at that count (both videos combined)")


class Replay3D(APIModel):
    """Both dancers on the reference grid paired by the music clock, each turned to face the virtual
    camera by their own median facing direction and scaled to a common body height (Y up)."""

    times_s: list[float]
    perf_times_s: list[float]
    reference: list[list[list[float] | None] | None]
    performance: list[list[list[float] | None] | None]
    bones: list[list[int]]
    joint_names: list[str]


class Floor3D(APIModel):
    reference_travel_m: float | None = None
    performance_travel_m: float | None = None
    note: str = ""


class Side3D(APIModel):
    analysis_id: str
    video_id: str
    label: str
    model: str
    guide: str | None = Field(None, description="How the dancer was followed: sam3 | sam2 | tracker (the tracker that ran)")
    view: str = "unknown"
    view_2d: str | None = None
    view_3d: str | None = None
    frames: int = Field(0, description="Frames of the compared stretch")
    pose_fraction: float = Field(0.0, description="Frames with a pose of the selected dancer")
    full_limbs_fraction: float = Field(0.0, description="Frames with all 12 limb joints reliable")
    occluded_fraction: float = 0.0
    identity_uncertain_fraction: float = 0.0
    recovered_fraction: float = 0.0
    joint_coverage: dict[str, float] = Field(default_factory=dict)
    analysis_seconds: float | None = None
    motion_cached: bool = False
    flip_matched_fraction: float = Field(0.0, description="Tracked frames with a second (mirrored) estimate")
    flip_seconds: float | None = None


class Counts3D(APIModel):
    count1_s: float | None = None
    period_s: float | None = None
    source: str = "default"
    beats: list[float] = Field(default_factory=list)
    practice: dict[str, Any] = Field(default_factory=dict, description="The saved 8-count layout these counts came from")


Engine3D = Literal["mediapipe", "gvhmr"]


class Precision3DRequest(APIModel):
    engine: Engine3D = Field("mediapipe", description="mediapipe: Heavy world landmarks (fast); gvhmr: GVHMR (slow, isolated environment)")


class EventOrientation(APIModel):
    event_index: int = Field(ge=0)
    torso_turn: MotionMeasurement
    pelvis_turn: MotionMeasurement
    flip_disagreement_deg: dict[str, float] = Field(default_factory=dict)


class EventOrientationPair(APIModel):
    reference_index: int = Field(ge=0)
    performance_index: int = Field(ge=0)
    torso_turn: MotionDifference
    pelvis_turn: MotionDifference


class EventRotations(APIModel):
    """Estimated yaw relative to each clip's typical facing, sampled at each dancer's own event."""

    comparison_generated_at: UTCDateTime
    reference: list[EventOrientation]
    performance: list[EventOrientation]
    pairs: list[EventOrientationPair] = Field(default_factory=list)
    coaching_validated: bool = False


class Precision3DResult(APIModel):
    format: str
    generated_at: UTCDateTime
    engine: Engine3D = "mediapipe"
    estimated: bool = True
    model: dict[str, Any]
    clock: dict[str, Any] = Field(default_factory=dict, description="How the music clock was set (offset source, confirmation)")
    alignment_key: str
    mirror_used: bool = False
    views: dict[str, str] = Field(default_factory=dict)
    sides: dict[str, Side3D]
    metrics: list[Metric3D]
    correction: Correction3D | None = None
    corrections: list[Correction3D] = Field(default_factory=list)
    no_correction_reason: str | None = None
    replay: Replay3D
    floor: Floor3D
    event_rotations: EventRotations | None = None
    coverage: dict[str, float] = Field(default_factory=dict)
    counts: Counts3D
    runtime_s: dict[str, float] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class Precision3DState(APIModel):
    """What the Studio needs for one engine: can it run, is it running, and the saved result."""

    engine: Engine3D = "mediapipe"
    ready: bool = Field(..., description="The music clock is confirmed or independently reliable")
    blocked_reason: str | None = None
    job: Job | None = None
    analysis_jobs: dict[str, str | None] = Field(default_factory=dict, description="side -> pose-analysis job id")
    result: Precision3DResult | None = None
    stale: bool = Field(False, description="The comparison was re-aligned after this 3D result was made")
    counts_changed: bool = Field(False, description="The 8-count layout changed after this 3D result was made")
    backends: list[Motion3DBackend] = Field(default_factory=list)
