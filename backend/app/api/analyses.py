"""Pose analysis endpoints.

* ``POST /api/videos/{id}/detect-people?time_s=``: MediaPipe (IMAGE mode, up to 6 people) on one
  frame; returns boxes + canonical keypoints. Small people are often missed — drawing a box is the
  reliable way to choose a dancer.
* ``POST /api/videos/{id}/analyses``: create or reuse (cache) an analysis; 201 when a new job was
  queued, 200 when an identical completed/in-flight analysis is returned.
* ``GET /api/analyses/{id}/poses``: pose time series (NaN -> null) incl. per-frame status.
* ``DELETE /api/analyses/{id}``: cancels its job, deletes the row (comparisons using it cascade)
  and the files.
"""

from __future__ import annotations

import numpy as np
from fastapi import APIRouter, Depends, Query, Response, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import db_session, get_analysis_or_404, get_video_or_404
from app.api.projects import cancel_jobs_for
from app.core.config import get_settings
from app.core.errors import ConflictError, ModelUnavailableError, NotFoundError
from app.database import models as m
from app.schemas.analysis import (
    AnalysisCreate,
    JointRecoveryEvidence,
    MeshFaces,
    MeshFrame,
    PoseAnalysis,
    PoseData,
)
from app.schemas.videos import DetectedPerson, PeopleDetection
from app.services import storage
from app.services.frames import FrameReader, frame_index_at
from app.services.preferences import get_preferences
from app.services.serializers import analysis_to_schema
from app.vision.analysis_service import request_analysis
from app.vision.leg_recovery import LEG_NAMES, RETRY_CROPS, RETRY_MODELS, Concern
from app.vision.pose.sequence import FRAME_STATUS_NAMES, PoseSequence
from app.vision.pose.skeleton import bones_as_index_lists, map_to_canonical
from app.vision.registry import get_registry

router = APIRouter(prefix="/api", tags=["analyses"])


@router.post("/videos/{video_id}/detect-people", response_model=PeopleDetection)
def detect_people(
    video_id: str, time_s: float = Query(..., ge=0), db: Session = Depends(db_session)
) -> PeopleDetection:
    video = get_video_or_404(db, video_id)
    if video.status != "ready":
        raise ConflictError("The video is not ready yet.", hint="Wait for processing to finish.")
    backend = get_registry().maybe_get("mediapipe_pose")
    if backend is None:
        raise ModelUnavailableError(
            "MediaPipe is not available.",
            hint="Open the System page to see why; if the model files are missing, run `make models`.",
        )
    variant = get_preferences(db).mediapipe_variant
    backend.ensure_loaded(variant, backend.resolve_device("cpu"))
    path = get_settings().to_absolute(video.working_path)
    fps = float(video.fps or 30.0)
    t = min(time_s, max(0.0, ((video.frame_count or 1) - 1) / fps))
    rgb = FrameReader(path, video.width or 0, video.height or 0, fps).read_frame(t)
    people = []
    for i, pose in enumerate(backend.detect(rgb, num_poses=6, variant=variant)):  # type: ignore[attr-defined]
        kp, conf, _ = map_to_canonical(pose.image[:, :2], pose.image[:, 3], "mediapipe_33")
        people.append(
            DetectedPerson(
                index=i,
                box=[round(float(v), 1) for v in pose.box()],
                score=round(float(pose.image[:, 3].mean()), 3),
                keypoints=[None if not np.isfinite(p).all() else [round(float(p[0]), 1), round(float(p[1]), 1)] for p in kp],
                keypoint_conf=[round(float(c), 3) for c in conf],
            )
        )
    return PeopleDetection(
        video_id=video.id,
        time_s=t,
        frame_index=frame_index_at(t, fps),
        image_width=video.width or 0,
        image_height=video.height or 0,
        backend="mediapipe_pose",
        people=people,
    )


@router.post(
    "/videos/{video_id}/analyses",
    response_model=PoseAnalysis,
    status_code=status.HTTP_201_CREATED,
    responses={200: {"model": PoseAnalysis, "description": "Existing (cached or in-progress) analysis"}},
)
def create_analysis(
    video_id: str, body: AnalysisCreate, response: Response, db: Session = Depends(db_session)
) -> PoseAnalysis:
    video = get_video_or_404(db, video_id)
    row, created = request_analysis(db, video, body, get_preferences(db))
    if not created:
        response.status_code = status.HTTP_200_OK
    return analysis_to_schema(row, cached=not created and row.status == "completed")


@router.get("/videos/{video_id}/analyses", response_model=list[PoseAnalysis])
def list_analyses(video_id: str, db: Session = Depends(db_session)) -> list[PoseAnalysis]:
    get_video_or_404(db, video_id)
    rows = db.scalars(
        select(m.PoseAnalysis).where(m.PoseAnalysis.video_id == video_id).order_by(m.PoseAnalysis.created_at.desc())
    )
    return [analysis_to_schema(r) for r in rows]


@router.get("/analyses/{analysis_id}", response_model=PoseAnalysis)
def get_analysis(analysis_id: str, db: Session = Depends(db_session)) -> PoseAnalysis:
    return analysis_to_schema(get_analysis_or_404(db, analysis_id))


def _round_points(arr: np.ndarray, digits: int) -> list[list[list[float] | None]]:
    out = []
    finite = np.isfinite(arr).all(axis=-1)
    rounded = np.round(arr.astype(np.float64), digits)
    for t in range(arr.shape[0]):
        out.append([rounded[t, j].tolist() if finite[t, j] else None for j in range(arr.shape[1])])
    return out


def load_pose_sequence(row: m.PoseAnalysis) -> PoseSequence:
    if row.status != "completed" or not row.pose_path:
        raise ConflictError("This analysis has not completed yet.", hint="Wait for it to finish.")
    path = get_settings().to_absolute(row.pose_path)
    if path is None or not path.is_file():
        raise NotFoundError("The pose data file is missing.", hint="Delete this analysis and run it again.")
    return PoseSequence.load(path)


@router.get("/analyses/{analysis_id}/poses", response_model=PoseData)
def get_poses(
    analysis_id: str,
    start_s: float | None = Query(None, ge=0),
    end_s: float | None = Query(None, ge=0),
    stride: int = Query(1, ge=1, le=100),
    include_3d: bool = True,
    include_recovery: bool = False,
    db: Session = Depends(db_session),
) -> PoseData:
    row = get_analysis_or_404(db, analysis_id)
    seq = load_pose_sequence(row)
    if start_s is not None or end_s is not None:
        seq = seq.slice_time(start_s, end_s)
    idx = np.arange(0, seq.n_frames, stride)
    conf2d = np.round(seq.conf2d[idx].astype(np.float64), 3)
    has3d = include_3d and seq.kp3d is not None
    bbox = [
        None if not np.isfinite(b).all() else [round(float(v), 1) for v in b] for b in seq.bbox[idx]
    ]
    recovery = None
    if include_recovery and "leg_retry_reasons" in seq.raw:
        recovery = []
        raw = seq.raw
        flags = raw["leg_retry_reasons"]
        attempted = raw.get("leg_retry_attempted")
        for i in idx[flags[idx].any(axis=1)]:
            model, crop = int(raw["leg_retry_model"][i]), int(raw["leg_retry_crop"][i])
            recovery.append(JointRecoveryEvidence(
                frame_index=int(seq.frame_indices[i]),
                attempted=bool(attempted[i]) if attempted is not None else bool(model),
                reasons={name: [reason.name.lower() for reason in Concern if int(bits) & reason]
                         for name, bits in zip(LEG_NAMES, flags[i], strict=True) if bits},
                recovered_joints=[name for j, name in enumerate(LEG_NAMES) if raw["leg_retry_recovered"][i, j]],
                uncertain_joints=[name for j, name in enumerate(LEG_NAMES) if raw["leg_retry_uncertain"][i, j]],
                retry_model=f"pose_landmarker_{RETRY_MODELS[model]}.task" if model else None,
                retry_crop=RETRY_CROPS[crop] if crop else None,
                retry_box=raw["leg_retry_box"][i].tolist() if crop else None,
            ))
    return PoseData(
        analysis_id=row.id,
        video_id=row.video_id,
        joint_names=list(seq.joint_names),
        bones=bones_as_index_lists(),
        image_width=int(seq.image_size[0]),
        image_height=int(seq.image_size[1]),
        timestamps=[round(float(t), 6) for t in seq.timestamps[idx]],
        frame_indices=[int(i) for i in seq.frame_indices[idx]],
        kp2d=_round_points(seq.kp2d[idx], 2),
        conf2d=conf2d.tolist(),
        kp3d=_round_points(seq.kp3d[idx], 4) if has3d else None,  # type: ignore[index]
        conf3d=np.round(seq.conf3d[idx].astype(np.float64), 3).tolist() if has3d else None,  # type: ignore[index]
        detected=[bool(d) for d in seq.detected[idx]],
        bbox=bbox,
        frame_status=[FRAME_STATUS_NAMES[int(c)] for c in seq.frame_status[idx]] if seq.frame_status is not None else None,
        source_2d=seq.source_2d,
        source_3d=seq.source_3d if has3d else None,
        recovery_evidence=recovery,
        depth_is_estimated=True,
    )


@router.get("/analyses/{analysis_id}/mesh", response_model=MeshFaces)
def get_mesh_faces(analysis_id: str, db: Session = Depends(db_session)) -> MeshFaces:
    get_analysis_or_404(db, analysis_id)
    return MeshFaces(
        analysis_id=analysis_id,
        available=False,
        reason="Body meshes require SAM 3D Body, which is not part of this release.",
    )


@router.get("/analyses/{analysis_id}/mesh/frame", response_model=MeshFrame)
def get_mesh_frame(
    analysis_id: str, time_s: float = Query(..., ge=0), db: Session = Depends(db_session)
) -> MeshFrame:
    get_analysis_or_404(db, analysis_id)
    raise NotFoundError("This analysis has no body mesh.", hint="Meshes require SAM 3D Body (not in this release).")


@router.delete("/analyses/{analysis_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_analysis(analysis_id: str, db: Session = Depends(db_session)) -> Response:
    row = get_analysis_or_404(db, analysis_id)
    comps = storage.comparisons_using_analyses(db, [row.id])
    cancel_jobs_for(target_ids=[row.id, *(c.id for c in comps)])
    paths = [storage.comparison_dir(c) for c in comps] + [storage.analysis_dir(row)]
    for c in comps:
        db.delete(c)
    db.delete(row)
    db.commit()
    storage.remove_paths(paths)
    storage.invalidate_usage_cache()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
