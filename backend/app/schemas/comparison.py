"""Choreography comparison schemas.

Times prefixed ``ref_`` are on the reference video's timeline; ``perf_`` on the performance
video's timeline (both absolute working-video seconds, not segment-relative).
Differences are reported in physical/geometric units (degrees, seconds, body-relative lengths)
— never as an arbitrary accuracy percentage.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from app.schemas.analysis import AnalysisCreate
from app.schemas.common import (
    APIModel,
    BodyRegion,
    CameraView,
    ReliabilityLevel,
    TaskStatus,
    UTCDateTime,
)


class SyncAnchor(APIModel):
    ref_time_s: float = Field(..., ge=0)
    perf_time_s: float = Field(..., ge=0)


class BaselineLink(APIModel):
    """Another take compared against the same reference: the earlier comparison it is measured
    against, and the feature/moment that was practised (the "Try this next" tip)."""

    comparison_id: str
    feature: str | None = None
    ref_start_s: float | None = Field(None, ge=0)
    ref_end_s: float | None = Field(None, ge=0)


class ComparisonOptions(APIModel):
    mirror: Literal["auto", "on", "off"] = Field(
        "auto",
        description="Compare the performance mirrored (left<->right). 'auto' tests both and keeps "
        "the better-matching one, recording the evidence.",
    )
    sync_offset_s: float | None = Field(
        None,
        description="Manual sync: performance time corresponding to the reference segment start, "
        "minus the performance segment start. None = estimate (audio/motion/recording metadata).",
    )
    use_audio_sync: bool = True
    anchors: list[SyncAnchor] = Field(default_factory=list)
    section_start_s: float | None = Field(None, ge=0, description="Reference sub-range start")
    section_end_s: float | None = Field(None, ge=0, description="Reference sub-range end")
    expected_tempo_ratio: float | None = Field(
        None,
        gt=0,
        description="Performance seconds per reference second if executed on tempo "
        "(e.g. 2.0 when practicing at 0.5x). None = from the take's practice playback rate, else 1.",
    )
    reliability_threshold: float | None = Field(None, ge=0, le=1)
    max_warp_s: float | None = Field(None, gt=0, description="DTW band half-width (seconds)")
    regions: list[BodyRegion] | None = None
    sync_confirmation: Literal["candidate", "beat"] | None = Field(
        None, description="How a manual offset (anchors) was confirmed: an audio candidate or a beat marked in both clips"
    )
    baseline: BaselineLink | None = Field(None, description="Set when this comparison is another take of a baseline comparison")


class ComparisonCreate(APIModel):
    """Either give two completed/queued analysis ids, or two video ids (+ optional analysis
    config); in the latter case missing analyses are created and the comparison job waits for
    them."""

    reference_analysis_id: str | None = None
    performance_analysis_id: str | None = None
    reference_video_id: str | None = None
    performance_video_id: str | None = None
    analysis: AnalysisCreate | None = None
    options: ComparisonOptions = Field(default_factory=ComparisonOptions)
    label: str = ""


class ComparisonRealign(APIModel):
    options: ComparisonOptions


class ComparisonUpdate(APIModel):
    label: str | None = None
    notes: str | None = None


class RegionScore(APIModel):
    region: BodyRegion
    mean_diff_deg: float | None = None
    p90_diff_deg: float | None = None
    reliable_fraction: float = 0.0
    n_frames: int = 0


class AudioPreview(APIModel):
    """Peak amplitudes of the same short interval on the two aligned audio tracks."""

    reference: list[float]
    performance: list[float]


class AudioCandidate(APIModel):
    """A candidate music offset from audio cross-correlation: perf_time = ref_time + offset_s."""

    offset_s: float
    correlation: float
    overlap_s: float = Field(..., description="Seconds of audio that overlap at this offset")


class TimingSummary(APIModel):
    available: bool = Field(
        False,
        description="False when there is no defensible shared timing reference (no reliable audio "
        "match, recording metadata or manual sync); timing feedback is then omitted.",
    )
    omitted_reason: str | None = None
    global_offset_s: float = Field(
        0.0, description="perf_time = ref_time + global_offset_s at the same musical moment (working-video seconds)"
    )
    offset_source: Literal["trim", "audio", "manual", "motion", "recording", "source"] = Field(
        "trim",
        description="source = the same recording uploaded twice (identical original SHA-256 and working timeline): "
        "exact by source timestamps; manual = beats marked by the user; audio = music cross-correlation",
    )
    offset_confidence: float | None = None
    audio_correlation: float | None = None
    audio_peak_ratio: float | None = None
    audio_candidates: list[AudioCandidate] = Field(
        default_factory=list, description="Strongest distinct audio offsets (best first), also when not confident"
    )
    needs_confirmation: bool = Field(
        False, description="The music match is ambiguous: the strongest candidate should be confirmed by the user"
    )
    confirmation: Literal["candidate", "beat"] | None = Field(None, description="How the offset was confirmed (manual offsets)")
    expected_tempo_ratio: float = 1.0
    observed_tempo_ratio: float | None = None
    mean_abs_timing_error_s: float | None = None
    median_timing_error_s: float | None = Field(
        None, description="Signed; positive = performance late relative to expected timing"
    )
    p90_abs_timing_error_s: float | None = None
    within_100ms_fraction: float | None = None


class AlignmentQuality(APIModel):
    method: str
    band_s: float
    slope_limits: list[float] = Field(default_factory=lambda: [0.5, 2.0])
    mean_cost: float | None = None
    unreliable_fraction: float = 0.0


class ComparisonSummary(APIModel):
    frames_compared: int
    reference_duration_s: float
    performance_duration_s: float
    overall_pose_difference_deg: float | None = Field(
        None, description="Mean angular difference of limb/torso directions over reliable frames"
    )
    pose_match_fraction: float | None = Field(
        None,
        description="Fraction of reliable aligned frames where every compared limb is within "
        "pose_match_threshold_deg of the reference",
    )
    pose_match_threshold_deg: float = 20.0
    region_scores: list[RegionScore] = Field(default_factory=list)
    timing: TimingSummary = Field(default_factory=TimingSummary)
    alignment: AlignmentQuality
    reliable_fraction: float = 0.0
    mirror_used: bool = False
    mirror_evidence: str | None = None
    camera_views: dict[str, CameraView] = Field(default_factory=dict)
    n_findings: int = 0
    n_suppressed: int = 0
    backends: dict[str, str] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class Measurement(APIModel):
    statistic: Literal["mean", "peak", "range", "lag", "ratio", "count", "order"]
    reference_value: float | None = None
    performance_value: float | None = None
    difference: float | None = None
    unit: str = ""


class PracticeSuggestion(APIModel):
    ref_start_s: float
    ref_end_s: float
    playback_rate: float = 0.75
    focus_joints: list[str] = Field(default_factory=list)
    tip: str = ""


FindingKind = Literal[
    "angle", "position", "amplitude", "timing", "isolation", "sequence", "orientation", "footwork"
]


class Finding(APIModel):
    id: str
    kind: FindingKind
    feature: str
    region: BodyRegion
    side: Literal["left", "right", "both", "center"] | None = None
    severity: Literal["minor", "moderate", "major"]
    ref_start_s: float
    ref_end_s: float
    perf_start_s: float
    perf_end_s: float
    count_label: str | None = None
    measurement: Measurement
    confidence: float = Field(..., ge=0, le=1)
    reliability: ReliabilityLevel
    reliability_reasons: list[str] = Field(default_factory=list)
    estimated_depth: bool = False
    message: str
    detail: str = ""
    practice: PracticeSuggestion
    joints: list[str] = Field(default_factory=list)
    suppressed: bool = False


class UnreliableSection(APIModel):
    start_s: float
    end_s: float
    reason: str


class CountMark(APIModel):
    time_s: float
    count: int = Field(..., ge=1, le=8)
    phrase: int = Field(..., ge=1)


class AlignmentData(APIModel):
    """Monotonic mapping between timelines, sampled on the reference timeline."""

    ref_times_s: list[float]
    perf_times_s: list[float]
    expected_perf_times_s: list[float] = Field(
        default_factory=list, description="Where the performance *should* be if on tempo"
    )
    local_tempo_ratio: list[float] = Field(default_factory=list)
    cost: list[float] = Field(default_factory=list)
    unreliable_sections: list[UnreliableSection] = Field(default_factory=list)
    anchors: list[SyncAnchor] = Field(default_factory=list)
    global_offset_s: float = 0.0
    beats_ref_s: list[float] | None = None
    beats_perf_s: list[float] | None = None
    counts: list[CountMark] | None = None


class FeaturePair(APIModel):
    label: str
    unit: str
    region: BodyRegion
    ref: list[float | None]
    perf: list[float | None]
    estimated_depth: bool = False
    valid: list[bool] | None = Field(
        None,
        description="Per sample: the feature is reliable in both videos (both values measured with confident "
        "joints, reliable pose, not in an unreliable alignment section). Older results: derived.",
    )


class TimeSeriesData(APIModel):
    """Per-frame series on the reference timeline (aligned performance values)."""

    times_s: list[float]
    region_diff_deg: dict[str, list[float | None]] = Field(default_factory=dict)
    timing_error_s: list[float | None] = Field(default_factory=list)
    reliability: list[float] = Field(default_factory=list)
    features: dict[str, FeaturePair] = Field(default_factory=dict)


class TakeMeasure(APIModel):
    comparison_id: str
    mirror_used: bool
    mean_abs_difference: float | None = Field(None, description="Mean |yours - reference| on the common samples")
    mean_signed_difference: float | None = None
    valid_samples: int = Field(0, description="Samples of the interval where this take is reliable for the feature")


class TakeComparison(APIModel):
    """The same feature, side, units and reference interval measured in two takes, on the reference
    samples where the reference and both takes are reliable for that feature."""

    feature: str
    label: str
    unit: str
    side: Literal["left", "right", "both", "center"] | None = None
    ref_start_s: float
    ref_end_s: float
    interval_samples: int
    common_samples: int
    common_coverage: float
    baseline: TakeMeasure
    take: TakeMeasure
    change: float | None = Field(None, description="take - baseline mean |difference| (negative = closer to the reference)")
    judgement: Literal["closer", "similar", "further", "withheld"]
    reason: str


class RepairRequest(APIModel):
    """'Fix tracking here': the dancer marked on a nearby frame, and the interval to track again."""

    side: Literal["reference", "performance"]
    time_s: float = Field(..., ge=0, description="Frame (working-video time of that side) where the box was drawn")
    box: list[float] = Field(..., min_length=4, max_length=4, description="x1, y1, x2, y2 in working-video pixels")
    start_s: float = Field(..., ge=0)
    end_s: float = Field(..., ge=0)


class UseAnalysisRequest(APIModel):
    side: Literal["reference", "performance"]
    analysis_id: str


class ReferenceWaveform(APIModel):
    start_s: float
    end_s: float
    peaks: list[float]


class BeatSuggestion(APIModel):
    """Beat positions suggested from the reference audio (reference working-video seconds)."""

    available: bool
    reliable: bool
    tempo_bpm: float | None = None
    beats_s: list[float] = Field(default_factory=list)
    confidence: float | None = None
    reason: str | None = None
    waveform: ReferenceWaveform | None = None


class ChoreoMarker(APIModel):
    id: str = Field(..., min_length=1, max_length=40)
    time_s: float = Field(..., ge=0, description="Reference time")
    label: str = Field("", max_length=80)


class PracticeData(APIModel):
    """8-count layout and choreography markers saved with a comparison (reference time). Sections are
    built from eight beats each, starting at Count 1: the suggested audio beats (follow tempo changes)
    or, after a second beat was marked, an even spacing derived from it."""

    count1_s: float | None = Field(None, ge=0)
    spacing_marker_s: float | None = Field(None, ge=0, description="A later beat marked by the user; sets the beat spacing")
    spacing_beats: int | None = Field(None, ge=1, le=64, description="How many beats after Count 1 the second marker is")
    beat_source: Literal["audio", "manual"] = "audio"
    markers: list[ChoreoMarker] = Field(default_factory=list, max_length=200)
    updated_at: UTCDateTime | None = None


MotionUnit = Literal["deg", "torso_lengths", "s"]
MotionFrame = Literal["image_plane", "body_relative_2d", "working_video_time", "estimated_3d_orientation"]
MotionUnavailable = Literal[
    "clipped_joints", "uncertain_dancer_identity", "unreliable_joints", "insufficient_support",
    "no_clear_low_point", "no_clear_straightening", "indeterminate_peak", "unconfirmed_music_sync",
    "ambiguous_music_sync", "incomparable_views", "unreliable_depth", "no_3d_estimate",
]


class MotionSupport(APIModel):
    """Endpoints and size of a contiguous run of pose samples on the working-video timeline."""

    first_frame: int = Field(ge=0)
    last_frame: int = Field(ge=0)
    first_time_s: float = Field(ge=0)
    last_time_s: float = Field(ge=0)
    samples: int = Field(ge=1)


class MotionMeasurement(APIModel):
    value: float | None = None
    unit: MotionUnit
    coordinate_frame: MotionFrame
    unavailable_reason: MotionUnavailable | None = None
    support: MotionSupport | None = None


class MotionCount(APIModel):
    reference_time_s: float = Field(ge=0)
    phrase: int = Field(ge=1)
    count: int = Field(ge=1, le=8)


class MotionEvent(APIModel):
    """Candidate event on the clip's unwarped working-video clock."""

    kind: Literal["possible_foot_plant", "landing_low_point", "peak_elbow_extension"]
    side: Literal["left", "right"]
    time_s: float = Field(ge=0)
    support_start_s: float | None = Field(default=None, ge=0)
    support_end_s: float | None = Field(default=None, ge=0)
    value: float | None = None
    unit: MotionUnit | None = None
    frame: int | None = Field(default=None, ge=0)
    support: MotionSupport | None = None
    coordinate_frame: MotionFrame = "image_plane"
    model_version: str | None = Field(None, description="Configured pose model and pipeline, with known mixed-model recovery.")
    view_ratio: float | None = Field(None, description="Observed shoulder width divided by torso length at this event.")
    validity: Literal["candidate", "indeterminate_time"] = "candidate"
    unavailable_reason: MotionUnavailable | None = None
    anchor_index: int | None = Field(default=None, ge=0, description="Index of the plant supporting a landing low point.")
    label: MotionCount | None = None
    match_status: Literal["paired", "ambiguous", "unmatched", "outside_phrase", "unreliable_mapping"] | None = None
    measurements: dict[str, MotionMeasurement] = Field(default_factory=dict)


class MotionDifference(APIModel):
    delta: float | None = None
    unit: MotionUnit
    coordinate_frame: MotionFrame
    unavailable_reason: MotionUnavailable | None = None


class MotionPathPoint(APIModel):
    frame: int = Field(ge=0)
    time_s: float = Field(ge=0)
    lateral: float
    up: float


class MotionPath(APIModel):
    """Wrist or foot-midpoint trajectory relative to the dancer's pelvis in the image projection."""

    start_index: int = Field(ge=0)
    end_index: int = Field(ge=0)
    joint: Literal["wrist", "foot_midpoint"]
    points: list[MotionPathPoint] = Field(default_factory=list)
    length: MotionMeasurement
    net_displacement: MotionMeasurement


class MotionPathPair(APIModel):
    reference_index: int = Field(ge=0)
    performance_index: int = Field(ge=0)
    length: MotionDifference
    net_displacement: MotionDifference
    shape_error: MotionMeasurement


class MotionCoverage(APIModel):
    total_samples: int = Field(ge=0)
    measurable_samples: int = Field(ge=0)
    unavailable_samples: dict[MotionUnavailable, int] = Field(default_factory=dict)


class MotionEventPair(APIModel):
    reference_index: int = Field(ge=0)
    performance_index: int = Field(ge=0)
    mapped_performance_time_s: float = Field(ge=0)
    timing_delta_s: float | None = Field(default=None, description="Actual minus expected performance time in seconds.")
    value_delta: float | None = Field(default=None, description="Performance minus reference in the event unit.")
    timing_unavailable_reason: MotionUnavailable | None = None
    differences: dict[str, MotionDifference] = Field(default_factory=dict)


class MotionClock(APIModel):
    """The confirmed affine music mapping across the overlap of the analyzed clips."""

    ref_start_s: float = Field(ge=0)
    ref_end_s: float = Field(ge=0)
    expected_perf_start_s: float = Field(ge=0)
    expected_perf_end_s: float = Field(ge=0)


class MotionEvents(APIModel):
    version: int = 1
    basis: Literal["image_plane"] = "image_plane"
    reference: list[MotionEvent]
    performance: list[MotionEvent]
    pairs: list[MotionEventPair]
    reference_coverage: dict[str, MotionCoverage] = Field(default_factory=dict)
    performance_coverage: dict[str, MotionCoverage] = Field(default_factory=dict)
    reference_paths: list[MotionPath] = Field(default_factory=list)
    performance_paths: list[MotionPath] = Field(default_factory=list)
    path_pairs: list[MotionPathPair] = Field(default_factory=list)
    timing_clock: MotionClock | None = None
    phrase_source: Literal["audio", "manual", "default"] | None = None
    pairing_unavailable_reason: Literal["no_reference_clock"] | None = None
    timing_unavailable_reason: MotionUnavailable | None = None
    comparable_views: bool | None = None
    floor_travel_unavailable_reason: Literal["no_calibrated_floor_track"] | None = None
    coaching_validated: bool = False


class ComparisonResult(APIModel):
    summary: ComparisonSummary
    alignment: AlignmentData
    findings: list[Finding]
    series: TimeSeriesData
    motion_events: MotionEvents | None = None
    engine_version: str
    generated_at: UTCDateTime


class PendingRealign(APIModel):
    """A re-alignment (e.g. a saved beat offset) that has not replaced the saved result (yet). While it
    runs — and if it fails — the previous result stays available at the same link."""

    status: TaskStatus
    options: ComparisonOptions
    job_id: str
    analyses: dict[str, str] = Field(default_factory=dict, description="Analyses swapped in by this re-computation (side -> id)")
    error: str | None = None
    error_hint: str | None = None


class Comparison(APIModel):
    id: str
    project_id: str
    reference_analysis_id: str
    performance_analysis_id: str
    reference_video_id: str | None = None
    performance_video_id: str | None = None
    status: TaskStatus
    label: str = ""
    notes: str = ""
    options: ComparisonOptions = Field(default_factory=ComparisonOptions)
    summary: ComparisonSummary | None = None
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None
    error_hint: str | None = None
    job_id: str | None = None
    pending_realign: PendingRealign | None = None
    created_at: UTCDateTime
    completed_at: UTCDateTime | None = None


class ComparisonDetail(Comparison):
    result: ComparisonResult | None = None
