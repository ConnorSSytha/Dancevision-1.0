"""Video schemas. All times are seconds on the *working video* timeline (identical to the
original's presentation timeline; see docs/DATA_FORMATS.md). All pixel coordinates are in the
working video's upright frame (rotation metadata already applied)."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from app.schemas.common import APIModel, UTCDateTime, VideoRole, VideoSource, VideoStatus


class DancerSelection(APIModel):
    """Which dancer to analyze when several people are visible."""

    time_s: float = Field(..., ge=0)
    method: Literal["box", "point", "detected_person"]
    box: list[float] | None = Field(None, description="[x1, y1, x2, y2] in working-video pixels")
    point: list[float] | None = Field(None, description="[x, y] in working-video pixels")
    person_index: int | None = Field(None, description="Index into PeopleDetection.people")

    @model_validator(mode="after")
    def _check(self) -> DancerSelection:
        if self.box is not None and len(self.box) != 4:
            raise ValueError("box must have 4 values [x1, y1, x2, y2]")
        if self.point is not None and len(self.point) != 2:
            raise ValueError("point must have 2 values [x, y]")
        if self.method == "box" and self.box is None:
            raise ValueError("method 'box' requires box")
        if self.method == "point" and self.point is None:
            raise ValueError("method 'point' requires point")
        if self.method == "detected_person" and self.box is None:
            raise ValueError("method 'detected_person' requires the detected person's box")
        return self


class Video(APIModel):
    id: str
    project_id: str
    role: VideoRole
    source: VideoSource
    label: str
    status: VideoStatus
    error: str | None = None
    error_hint: str | None = None
    original_filename: str
    size_bytes: int = 0
    sha256: str | None = Field(
        None, description="SHA-256 of the original upload; equal hashes = the same source recording"
    )
    duration_s: float | None = None
    fps: float | None = None
    frame_count: int | None = None
    width: int | None = None
    height: int | None = None
    has_audio: bool = False
    codec: str | None = None
    rotation: int = 0
    trim_start_s: float | None = None
    trim_end_s: float | None = None
    mirrored: bool = False
    dancer_selection: DancerSelection | None = None
    reference_video_id: str | None = None
    practice_playback_rate: float | None = None
    practice_section_start_s: float | None = None
    practice_section_end_s: float | None = None
    recording_offset_s: float | None = Field(
        None,
        description="Webcam takes: reference-video time (s) at which this recording started, "
        "if recorded in the Practice Studio alongside reference playback.",
    )
    created_at: UTCDateTime
    updated_at: UTCDateTime
    # Derived convenience fields (filled by the API layer)
    media_url: str | None = None
    thumbnail_url: str | None = None
    original_url: str | None = None
    ingest_job_id: str | None = None
    effective_start_s: float = 0.0
    effective_end_s: float | None = None


class VideoUpdate(APIModel):
    label: str | None = None
    role: VideoRole | None = None
    trim_start_s: float | None = Field(None, ge=0)
    trim_end_s: float | None = Field(None, ge=0)
    clear_trim: bool = False
    mirrored: bool | None = None
    dancer_selection: DancerSelection | None = None
    clear_dancer_selection: bool = False
    reference_video_id: str | None = None


class BeatInfo(APIModel):
    """Audio beat analysis (optional; used to label 'counts' and to support sync)."""

    video_id: str
    available: bool
    reason: str | None = None
    tempo_bpm: float | None = None
    beat_times_s: list[float] = Field(default_factory=list)
    confidence: float = 0.0
    method: str = ""


class DetectedPerson(APIModel):
    index: int
    box: list[float]
    score: float
    keypoints: list[list[float] | None] = Field(
        default_factory=list, description="Canonical joints, [x, y] px or null"
    )
    keypoint_conf: list[float] = Field(default_factory=list)


class PeopleDetection(APIModel):
    video_id: str
    time_s: float
    frame_index: int
    image_width: int
    image_height: int
    backend: str
    people: list[DetectedPerson]
