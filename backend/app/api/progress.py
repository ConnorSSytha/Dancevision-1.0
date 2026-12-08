"""Progress history + recent sessions + audio beats.

* ``GET /api/projects/{id}/progress``: one point per completed comparison (oldest first) with the
  headline metrics, plus findings that recur across comparisons.
* ``GET /api/sessions/recent``: the most recent comparisons across all projects.
* ``GET /api/videos/{id}/beats``: beat tracking is not part of this release; the endpoint answers
  honestly with ``available=false`` and the reason (no fabricated beats).
"""

from __future__ import annotations

import json
from collections import defaultdict

from fastapi import APIRouter, Depends, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import db_session, get_project_or_404, get_video_or_404
from app.core.config import get_settings
from app.database import models as m
from app.schemas.progress import ProgressHistory, ProgressPoint, RecentSession, RecurringFinding
from app.schemas.videos import BeatInfo

router = APIRouter(prefix="/api", tags=["progress"])


@router.get("/projects/{project_id}/progress", response_model=ProgressHistory)
def get_progress(
    project_id: str,
    reference_video_id: str | None = None,
    db: Session = Depends(db_session),
) -> ProgressHistory:
    get_project_or_404(db, project_id)
    rows = list(
        db.scalars(
            select(m.Comparison)
            .where(m.Comparison.project_id == project_id, m.Comparison.status == "completed")
            .order_by(m.Comparison.created_at)
        )
    )
    points: list[ProgressPoint] = []
    recurring: dict[tuple[str, str, str], dict] = defaultdict(lambda: {"n": 0, "comparisons": set(), "example": "", "last": None})
    settings = get_settings()
    for c in rows:
        ref = db.get(m.PoseAnalysis, c.reference_analysis_id)
        perf = db.get(m.PoseAnalysis, c.performance_analysis_id)
        if reference_video_id and (ref is None or ref.video_id != reference_video_id):
            continue
        s = c.summary or {}
        opts = c.options or {}
        points.append(
            ProgressPoint(
                comparison_id=c.id,
                performance_video_id=perf.video_id if perf else None,
                label=c.label or "",
                created_at=c.created_at,
                section_start_s=opts.get("section_start_s"),
                section_end_s=opts.get("section_end_s"),
                overall_pose_difference_deg=s.get("overall_pose_difference_deg"),
                pose_match_fraction=s.get("pose_match_fraction"),
                mean_abs_timing_error_s=(s.get("timing") or {}).get("mean_abs_timing_error_s"),
                region_diff_deg={r["region"]: r.get("mean_diff_deg") for r in s.get("region_scores", [])},
                n_findings=int(s.get("n_findings") or 0),
                reliable_fraction=float(s.get("reliable_fraction") or 0.0),
            )
        )
        path = settings.to_absolute(c.result_path) if c.result_path else None
        if path is not None and path.is_file():
            for f in json.loads(path.read_text()).get("findings", []):
                if f.get("suppressed"):
                    continue
                key = (f["feature"], f["region"], f["kind"])
                rec = recurring[key]
                rec["n"] += 1
                rec["comparisons"].add(c.id)
                rec["example"] = f["message"]
                rec["last"] = c.created_at
    findings = [
        RecurringFinding(
            feature=k[0], region=k[1], kind=k[2], example_message=v["example"], occurrences=v["n"],
            comparisons=len(v["comparisons"]), last_seen=v["last"],
        )  # type: ignore[arg-type]
        for k, v in recurring.items()
        if len(v["comparisons"]) >= 2
    ]
    findings.sort(key=lambda r: (r.comparisons, r.occurrences), reverse=True)
    return ProgressHistory(project_id=project_id, reference_video_id=reference_video_id, points=points, recurring_findings=findings)


@router.get("/sessions/recent", response_model=list[RecentSession])
def recent_sessions(limit: int = Query(10, ge=1, le=100), db: Session = Depends(db_session)) -> list[RecentSession]:
    rows = list(db.scalars(select(m.Comparison).order_by(m.Comparison.created_at.desc()).limit(limit)))
    names = {p.id: p.name for p in db.scalars(select(m.Project).where(m.Project.id.in_({r.project_id for r in rows})))}
    out = []
    for c in rows:
        s = c.summary or {}
        out.append(
            RecentSession(
                comparison_id=c.id,
                project_id=c.project_id,
                project_name=names.get(c.project_id, ""),
                label=c.label or "",
                status=c.status,  # type: ignore[arg-type]
                created_at=c.created_at,
                overall_pose_difference_deg=s.get("overall_pose_difference_deg"),
                mean_abs_timing_error_s=(s.get("timing") or {}).get("mean_abs_timing_error_s"),
                n_findings=int(s.get("n_findings") or 0),
            )
        )
    return out


@router.get("/videos/{video_id}/beats", response_model=BeatInfo)
def get_beats(video_id: str, db: Session = Depends(db_session)) -> BeatInfo:
    video = get_video_or_404(db, video_id)
    return BeatInfo(
        video_id=video.id,
        available=False,
        reason="Beat tracking is not part of this release. Timing feedback uses audio matching between the two videos instead.",
        method="none",
    )
