"""Background job schemas (progress is pushed over the /api/ws WebSocket)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from app.schemas.common import APIModel, TaskStatus, UTCDateTime

JobType = Literal[
    "ingest_video",
    "segmentation",
    "pose_analysis",
    "comparison",
    "validate_models",
    "download_model",
    "beat_analysis",
    "precision3d",
]
JobLane = Literal["compute", "light"]


class Job(APIModel):
    id: str
    type: JobType
    lane: JobLane = "compute"
    status: TaskStatus
    progress: float = Field(0.0, ge=0.0, le=1.0)
    stage: str | None = None
    message: str | None = None
    error: str | None = None
    error_hint: str | None = None
    warnings: list[str] = Field(default_factory=list)
    project_id: str | None = None
    target_id: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
    result: dict[str, Any] | None = None
    depends_on: list[str] = Field(default_factory=list)
    created_at: UTCDateTime
    started_at: UTCDateTime | None = None
    finished_at: UTCDateTime | None = None


class JobEvent(APIModel):
    """Message sent on the WebSocket. ``snapshot`` on connect (all active + recent jobs),
    then one ``job`` message per update."""

    kind: Literal["snapshot", "job"]
    jobs: list[Job]
