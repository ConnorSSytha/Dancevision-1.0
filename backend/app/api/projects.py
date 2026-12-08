"""Project endpoints + dashboard.

* ``GET /api/dashboard``: all projects (with stats) newest-activity first, the 10 most recent
  comparisons across projects, totals.
* ``POST /api/projects``: create (its directory is created lazily on first upload).
* ``GET /api/projects/{id}``: ProjectDetail with videos and comparisons (newest first).
* ``DELETE /api/projects/{id}``: cancels the project's active jobs, deletes DB rows (cascade) and
  the project directory with all videos and derived data.
* ``DELETE /api/projects/{id}/derived``: deletes analyses, segmentations and comparisons (rows +
  files) but keeps the videos.
"""

from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Depends, Response, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.deps import db_session, get_project_or_404
from app.database import models as m
from app.schemas.common import OkResponse
from app.schemas.progress import DashboardData, DashboardTotals, RecentSession
from app.schemas.projects import Project, ProjectCreate, ProjectDetail, ProjectStats, ProjectUpdate
from app.services import storage
from app.services.jobs import get_job_manager
from app.services.serializers import comparison_to_schema, project_to_schema, video_to_schema

router = APIRouter(prefix="/api", tags=["projects"])


# ============================================================================== helpers
def latest_ingest_jobs(db: Session, video_ids: list[str]) -> dict[str, str]:
    if not video_ids:
        return {}
    rows = db.execute(
        select(m.Job.target_id, m.Job.id, m.Job.created_at)
        .where(m.Job.type == "ingest_video", m.Job.target_id.in_(video_ids))
        .order_by(m.Job.created_at)
    ).all()
    out: dict[str, str] = {}
    for target, job_id, _ in rows:
        out[target] = job_id  # later rows overwrite -> latest wins
    return out


def _as_dt(v: datetime | None) -> datetime | None:
    from app.schemas.common import _ensure_utc

    return _ensure_utc(v) if v is not None else None


def _stats_for(db: Session, projects: list[m.Project]) -> dict[str, tuple[ProjectStats, str | None]]:
    ids = [p.id for p in projects]
    out: dict[str, tuple[ProjectStats, str | None]] = {}
    if not ids:
        return out
    role_counts = db.execute(
        select(m.Video.project_id, m.Video.role, func.count())
        .where(m.Video.project_id.in_(ids))
        .group_by(m.Video.project_id, m.Video.role)
    ).all()
    analysis_counts = dict(
        db.execute(
            select(m.PoseAnalysis.project_id, func.count())
            .where(m.PoseAnalysis.project_id.in_(ids))
            .group_by(m.PoseAnalysis.project_id)
        ).all()
    )
    video_activity = dict(
        db.execute(
            select(m.Video.project_id, func.max(m.Video.updated_at))
            .where(m.Video.project_id.in_(ids))
            .group_by(m.Video.project_id)
        ).all()
    )
    comps = list(
        db.scalars(
            select(m.Comparison).where(m.Comparison.project_id.in_(ids)).order_by(m.Comparison.created_at)
        )
    )
    thumbs: dict[str, str] = {}
    for v in db.scalars(
        select(m.Video)
        .where(m.Video.project_id.in_(ids), m.Video.thumbnail_path.is_not(None))
        .order_by(m.Video.created_at)
    ):
        # Prefer the first reference video's thumbnail.
        if v.project_id not in thumbs or (v.role == "reference" and thumbs[v.project_id][0] != "r"):
            thumbs[v.project_id] = ("r" if v.role == "reference" else "p") + f"/api/videos/{v.id}/thumbnail"
    for p in projects:
        st = ProjectStats()
        for pid, role, n in role_counts:
            if pid != p.id:
                continue
            if role == "reference":
                st.reference_count = n
            else:
                st.performance_count = n
        st.analysis_count = analysis_counts.get(p.id, 0)
        pcomps = [c for c in comps if c.project_id == p.id]
        st.comparison_count = len(pcomps)
        diffs = []
        for c in pcomps:
            summ = c.summary or {}
            d = summ.get("overall_pose_difference_deg")
            if c.status == "completed" and d is not None:
                diffs.append(d)
                st.latest_pose_difference_deg = d
                st.latest_timing_error_s = (summ.get("timing") or {}).get("mean_abs_timing_error_s")
        st.best_pose_difference_deg = min(diffs) if diffs else None
        times = [t for t in (p.updated_at, video_activity.get(p.id), *(c.created_at for c in pcomps)) if t]
        st.last_activity_at = max((_as_dt(t) for t in times), default=None)
        thumb = thumbs.get(p.id)
        out[p.id] = (st, thumb[1:] if thumb else None)
    return out


def _project_schemas(db: Session, projects: list[m.Project]) -> list[Project]:
    stats = _stats_for(db, projects)
    items = [project_to_schema(p, *stats.get(p.id, (ProjectStats(), None))) for p in projects]
    items.sort(key=lambda p: p.stats.last_activity_at or p.updated_at, reverse=True)
    return items


def build_project_detail(db: Session, project: m.Project) -> ProjectDetail:
    base = _project_schemas(db, [project])[0]
    videos = sorted(project.videos, key=lambda v: v.created_at, reverse=True)
    jobs = latest_ingest_jobs(db, [v.id for v in videos])
    comparisons = sorted(project.comparisons, key=lambda c: c.created_at, reverse=True)
    return ProjectDetail(
        **base.model_dump(),
        settings=project.settings or {},
        videos=[video_to_schema(v, jobs.get(v.id)) for v in videos],
        comparisons=[comparison_to_schema(c, db) for c in comparisons],
    )


def cancel_jobs_for(target_ids: list[str] | None = None, project_id: str | None = None) -> None:
    manager = get_job_manager()
    jobs = []
    if project_id is not None:
        jobs += manager.list(active_only=True, project_id=project_id, limit=1000)
    for t in target_ids or []:
        jobs += manager.list(active_only=True, target_id=t, limit=100)
    for job in {j.id: j for j in jobs}.values():
        manager.cancel(job.id)


# ============================================================================== routes
@router.get("/dashboard", response_model=DashboardData)
def get_dashboard(db: Session = Depends(db_session)) -> DashboardData:
    projects = list(db.scalars(select(m.Project)))
    names = {p.id: p.name for p in projects}
    recent = list(db.scalars(select(m.Comparison).order_by(m.Comparison.created_at.desc()).limit(10)))
    sessions = []
    for c in recent:
        summ = c.summary or {}
        sessions.append(
            RecentSession(
                comparison_id=c.id,
                project_id=c.project_id,
                project_name=names.get(c.project_id, ""),
                label=c.label or "",
                status=c.status,  # type: ignore[arg-type]
                created_at=c.created_at,
                overall_pose_difference_deg=summ.get("overall_pose_difference_deg"),
                mean_abs_timing_error_s=(summ.get("timing") or {}).get("mean_abs_timing_error_s"),
                n_findings=int(summ.get("n_findings") or 0),
            )
        )
    totals = DashboardTotals(
        projects=len(projects),
        videos=db.scalar(select(func.count()).select_from(m.Video)) or 0,
        analyses=db.scalar(select(func.count()).select_from(m.PoseAnalysis)) or 0,
        comparisons=db.scalar(select(func.count()).select_from(m.Comparison)) or 0,
    )
    return DashboardData(projects=_project_schemas(db, projects), recent_sessions=sessions, totals=totals)


@router.get("/projects", response_model=list[Project])
def list_projects(db: Session = Depends(db_session)) -> list[Project]:
    return _project_schemas(db, list(db.scalars(select(m.Project))))


@router.post("/projects", response_model=ProjectDetail, status_code=status.HTTP_201_CREATED)
def create_project(body: ProjectCreate, db: Session = Depends(db_session)) -> ProjectDetail:
    project = m.Project(name=body.name.strip(), description=body.description.strip())
    if not project.name:
        from app.core.errors import ValidationError

        raise ValidationError("Project name cannot be empty.", hint="Enter a name for the project.")
    db.add(project)
    db.commit()
    db.refresh(project)
    return build_project_detail(db, project)


@router.get("/projects/{project_id}", response_model=ProjectDetail)
def get_project(project_id: str, db: Session = Depends(db_session)) -> ProjectDetail:
    return build_project_detail(db, get_project_or_404(db, project_id))


@router.patch("/projects/{project_id}", response_model=ProjectDetail)
def update_project(project_id: str, body: ProjectUpdate, db: Session = Depends(db_session)) -> ProjectDetail:
    project = get_project_or_404(db, project_id)
    if body.name is not None:
        project.name = body.name.strip() or project.name
    if body.description is not None:
        project.description = body.description.strip()
    if body.settings is not None:
        project.settings = body.settings
    db.commit()
    db.refresh(project)
    return build_project_detail(db, project)


@router.delete("/projects/{project_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_project(project_id: str, db: Session = Depends(db_session)) -> Response:
    project = get_project_or_404(db, project_id)
    cancel_jobs_for(project_id=project_id)
    db.delete(project)
    db.commit()
    storage.delete_project_files(project_id)
    storage.invalidate_usage_cache()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.delete("/projects/{project_id}/derived", response_model=OkResponse)
def delete_project_derived_data(project_id: str, db: Session = Depends(db_session)) -> OkResponse:
    project = get_project_or_404(db, project_id)
    analyses = list(db.scalars(select(m.PoseAnalysis).where(m.PoseAnalysis.project_id == project_id)))
    segs = list(db.scalars(select(m.SegmentationTrack).where(m.SegmentationTrack.project_id == project_id)))
    comps = list(project.comparisons)
    cancel_jobs_for(target_ids=[*(a.id for a in analyses), *(s.id for s in segs), *(c.id for c in comps)])
    for c in comps:
        storage.delete_comparison_files(c)
        db.delete(c)
    for a in analyses:
        storage.remove_path(storage.analysis_dir(a))
        db.delete(a)
    for sgm in segs:
        storage.remove_path(storage.segmentation_dir(sgm))
        db.delete(sgm)
    db.commit()
    storage.invalidate_usage_cache()
    return OkResponse(
        message=f"Deleted {len(analyses)} analyses, {len(segs)} segmentations and {len(comps)} comparisons."
    )
