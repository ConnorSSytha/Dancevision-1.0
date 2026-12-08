"""Job endpoints (REST) — progress is also pushed on the /api/ws WebSocket."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from app.api.deps import jobs_dep
from app.schemas.jobs import Job
from app.services.jobs import JobManager

router = APIRouter(prefix="/api", tags=["jobs"])


@router.get("/jobs", response_model=list[Job])
def list_jobs(
    active: bool = Query(False, description="Only queued/running jobs"),
    project_id: str | None = None,
    target_id: str | None = None,
    limit: int = Query(100, ge=1, le=1000),
    jobs: JobManager = Depends(jobs_dep),
) -> list[Job]:
    return jobs.list(active_only=active, project_id=project_id, target_id=target_id, limit=limit)


@router.get("/jobs/{job_id}", response_model=Job)
def get_job(job_id: str, jobs: JobManager = Depends(jobs_dep)) -> Job:
    return jobs.get(job_id)


@router.post("/jobs/{job_id}/cancel", response_model=Job)
def cancel_job(job_id: str, jobs: JobManager = Depends(jobs_dep)) -> Job:
    return jobs.cancel(job_id)


@router.post("/jobs/{job_id}/retry", response_model=Job)
def retry_job(job_id: str, jobs: JobManager = Depends(jobs_dep)) -> Job:
    return jobs.retry(job_id)
