"""SAM 2 dancer segmentation schemas.

Mask encoding (MaskFrame.counts): row-major run-length encoding of a binary mask of size
mask_height x mask_width (mask resolution may be lower than the video's; scale by
video_width/mask_width). Runs alternate starting with a run of 0s (which may be length 0).
"""

from __future__ import annotations

from pydantic import Field, model_validator

from app.schemas.common import APIModel, TaskStatus, TimeRange, UTCDateTime


class SegmentationPrompt(APIModel):
    time_s: float = Field(..., ge=0)
    box: list[float] | None = Field(None, description="[x1, y1, x2, y2] working-video px")
    points: list[list[float]] | None = Field(None, description="[[x, y], ...] working-video px")
    labels: list[int] | None = Field(None, description="1 = include (positive), 0 = exclude")

    @model_validator(mode="after")
    def _check(self) -> SegmentationPrompt:
        if self.box is None and not self.points:
            raise ValueError("A prompt needs a box and/or at least one point")
        if self.box is not None and len(self.box) != 4:
            raise ValueError("box must be [x1, y1, x2, y2]")
        if self.points:
            if any(len(p) != 2 for p in self.points):
                raise ValueError("each point must be [x, y]")
            if self.labels is None:
                self.labels = [1] * len(self.points)
            if len(self.labels) != len(self.points):
                raise ValueError("labels must match points")
        return self


class SegmentationCreate(APIModel):
    prompt: SegmentationPrompt
    start_s: float | None = Field(None, ge=0, description="Default: video trim start")
    end_s: float | None = Field(None, ge=0, description="Default: video trim end")
    variant: str | None = None
    sample_fps: float | None = Field(None, ge=1, le=30)


class SegmentationCorrection(APIModel):
    prompt: SegmentationPrompt


class SegmentationQuality(APIModel):
    frames: int
    tracked_fraction: float
    mean_score: float | None = None
    lost_segments: list[TimeRange] = Field(default_factory=list)
    area_jump_times_s: list[float] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class SegmentationTrack(APIModel):
    id: str
    video_id: str
    project_id: str
    status: TaskStatus
    model_name: str
    device: str | None = None
    segment_start_s: float
    segment_end_s: float
    sample_fps: float
    prompts: list[SegmentationPrompt] = Field(default_factory=list)
    quality: SegmentationQuality | None = None
    warnings: list[str] = Field(default_factory=list)
    processing_time_s: float | None = None
    error: str | None = None
    error_hint: str | None = None
    job_id: str | None = None
    created_at: UTCDateTime
    completed_at: UTCDateTime | None = None


class MaskFrame(APIModel):
    time_s: float
    frame_index: int
    counts: list[int]
    box: list[float] | None = None
    area_fraction: float = 0.0
    score: float | None = None
    lost: bool = False


class MaskFrames(APIModel):
    segmentation_id: str
    mask_width: int
    mask_height: int
    video_width: int
    video_height: int
    frames: list[MaskFrame]
