"""Project schemas."""

from __future__ import annotations

from typing import Any

from pydantic import Field

from app.schemas.common import APIModel, UTCDateTime
from app.schemas.comparison import Comparison
from app.schemas.videos import Video


class ProjectCreate(APIModel):
    name: str = Field(..., min_length=1, max_length=200)
    description: str = Field("", max_length=5000)


class ProjectUpdate(APIModel):
    name: str | None = Field(None, min_length=1, max_length=200)
    description: str | None = Field(None, max_length=5000)
    settings: dict[str, Any] | None = None


class ProjectStats(APIModel):
    reference_count: int = 0
    performance_count: int = 0
    analysis_count: int = 0
    comparison_count: int = 0
    last_activity_at: UTCDateTime | None = None
    latest_pose_difference_deg: float | None = None
    best_pose_difference_deg: float | None = None
    latest_timing_error_s: float | None = None


class Project(APIModel):
    id: str
    name: str
    description: str
    created_at: UTCDateTime
    updated_at: UTCDateTime
    thumbnail_url: str | None = None
    stats: ProjectStats = Field(default_factory=ProjectStats)


class ProjectDetail(Project):
    settings: dict[str, Any] = Field(default_factory=dict)
    videos: list[Video] = Field(default_factory=list)
    comparisons: list[Comparison] = Field(default_factory=list)
