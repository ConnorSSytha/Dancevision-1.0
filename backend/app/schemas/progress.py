"""Progress history and dashboard schemas."""

from __future__ import annotations

from pydantic import Field

from app.schemas.common import APIModel, BodyRegion, TaskStatus, UTCDateTime
from app.schemas.projects import Project


class ProgressPoint(APIModel):
    comparison_id: str
    performance_video_id: str | None = None
    label: str = ""
    created_at: UTCDateTime
    section_start_s: float | None = None
    section_end_s: float | None = None
    overall_pose_difference_deg: float | None = None
    pose_match_fraction: float | None = None
    mean_abs_timing_error_s: float | None = None
    region_diff_deg: dict[str, float | None] = Field(default_factory=dict)
    n_findings: int = 0
    reliable_fraction: float = 0.0


class FeatureTrendPoint(APIModel):
    comparison_id: str
    created_at: UTCDateTime
    value: float | None


class FeatureTrend(APIModel):
    feature: str
    label: str
    unit: str
    region: BodyRegion
    points: list[FeatureTrendPoint]


class RecurringFinding(APIModel):
    feature: str
    region: BodyRegion
    kind: str
    example_message: str
    occurrences: int
    comparisons: int
    last_seen: UTCDateTime


class ProgressHistory(APIModel):
    project_id: str
    reference_video_id: str | None = None
    points: list[ProgressPoint] = Field(default_factory=list)
    feature_trends: list[FeatureTrend] = Field(default_factory=list)
    recurring_findings: list[RecurringFinding] = Field(default_factory=list)


class RecentSession(APIModel):
    comparison_id: str
    project_id: str
    project_name: str
    label: str = ""
    status: TaskStatus
    created_at: UTCDateTime
    overall_pose_difference_deg: float | None = None
    mean_abs_timing_error_s: float | None = None
    n_findings: int = 0


class DashboardTotals(APIModel):
    projects: int = 0
    videos: int = 0
    analyses: int = 0
    comparisons: int = 0


class DashboardData(APIModel):
    projects: list[Project] = Field(default_factory=list)
    recent_sessions: list[RecentSession] = Field(default_factory=list)
    totals: DashboardTotals = Field(default_factory=DashboardTotals)
