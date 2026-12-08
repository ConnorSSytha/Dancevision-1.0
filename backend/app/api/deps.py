"""FastAPI dependencies shared by routers."""

from __future__ import annotations

from collections.abc import Iterator

from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.errors import NotFoundError
from app.database import models as m
from app.database.session import get_db
from app.services.jobs import JobManager, get_job_manager
from app.vision.registry import BackendRegistry, get_registry

__all__ = [
    "db_session",
    "settings_dep",
    "jobs_dep",
    "registry_dep",
    "get_project_or_404",
    "get_video_or_404",
    "get_analysis_or_404",
    "get_segmentation_or_404",
    "get_comparison_or_404",
]


def db_session() -> Iterator[Session]:
    yield from get_db()


def settings_dep() -> Settings:
    return get_settings()


def jobs_dep() -> JobManager:
    return get_job_manager()


def registry_dep() -> BackendRegistry:
    return get_registry()


def get_project_or_404(db: Session, project_id: str) -> m.Project:
    row = db.get(m.Project, project_id)
    if row is None:
        raise NotFoundError(f"Project {project_id} not found")
    return row


def get_video_or_404(db: Session, video_id: str) -> m.Video:
    row = db.get(m.Video, video_id)
    if row is None:
        raise NotFoundError(f"Video {video_id} not found")
    return row


def get_analysis_or_404(db: Session, analysis_id: str) -> m.PoseAnalysis:
    row = db.get(m.PoseAnalysis, analysis_id)
    if row is None:
        raise NotFoundError(f"Analysis {analysis_id} not found")
    return row


def get_segmentation_or_404(db: Session, segmentation_id: str) -> m.SegmentationTrack:
    row = db.get(m.SegmentationTrack, segmentation_id)
    if row is None:
        raise NotFoundError(f"Segmentation {segmentation_id} not found")
    return row


def get_comparison_or_404(db: Session, comparison_id: str) -> m.Comparison:
    row = db.get(m.Comparison, comparison_id)
    if row is None:
        raise NotFoundError(
            "This comparison does not exist (it may have been deleted).",
            hint="Open the project to see its saved comparisons or start a new one.",
            details={"comparison_id": comparison_id},
        )
    return row
