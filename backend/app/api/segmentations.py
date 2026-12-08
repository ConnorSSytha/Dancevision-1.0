"""SAM 2 segmentation endpoints — planned for a later release.

The routes keep the published API contract (and therefore the generated TypeScript types)
stable, but SAM 2 is not shipped in release 0.1:

* starting work (mask preview, tracking, corrections) answers 503 ``model_unavailable`` with a
  hint that explains the supported alternative;
* listing a video's tracks returns an empty list, because no track can exist;
* reading or deleting a specific track answers 404.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, Response, status
from sqlalchemy.orm import Session

from app.api.deps import db_session, get_segmentation_or_404, get_video_or_404
from app.core.errors import ModelUnavailableError
from app.schemas.segmentation import (
    MaskFrames,
    SegmentationCorrection,
    SegmentationCreate,
    SegmentationPrompt,
    SegmentationTrack,
)

router = APIRouter(prefix="/api", tags=["segmentation"])


def _sam2_unavailable() -> ModelUnavailableError:
    return ModelUnavailableError(
        "SAM 2 dancer segmentation is planned for a later release.",
        hint=(
            "Choose the dancer with 'Detect people' or by drawing a box. The pose analysis tracks "
            "that dancer and marks frames where it is lost or overlapped by someone else."
        ),
        details={"backend": "sam2"},
    )


@router.post("/videos/{video_id}/segment-preview", response_model=MaskFrames)
def segment_preview(
    video_id: str, prompt: SegmentationPrompt, db: Session = Depends(db_session)
) -> MaskFrames:
    get_video_or_404(db, video_id)
    raise _sam2_unavailable()


@router.post(
    "/videos/{video_id}/segmentations",
    response_model=SegmentationTrack,
    status_code=status.HTTP_201_CREATED,
)
def create_segmentation(
    video_id: str, body: SegmentationCreate, db: Session = Depends(db_session)
) -> SegmentationTrack:
    get_video_or_404(db, video_id)
    raise _sam2_unavailable()


@router.get("/videos/{video_id}/segmentations", response_model=list[SegmentationTrack])
def list_segmentations(video_id: str, db: Session = Depends(db_session)) -> list[SegmentationTrack]:
    get_video_or_404(db, video_id)
    return []


@router.get("/segmentations/{segmentation_id}", response_model=SegmentationTrack)
def get_segmentation(segmentation_id: str, db: Session = Depends(db_session)) -> SegmentationTrack:
    get_segmentation_or_404(db, segmentation_id)
    raise _sam2_unavailable()


@router.get("/segmentations/{segmentation_id}/masks", response_model=MaskFrames)
def get_masks(
    segmentation_id: str,
    start_s: float | None = Query(None, ge=0),
    end_s: float | None = Query(None, ge=0),
    max_frames: int = Query(2000, ge=1, le=20000),
    db: Session = Depends(db_session),
) -> MaskFrames:
    get_segmentation_or_404(db, segmentation_id)
    raise _sam2_unavailable()


@router.post("/segmentations/{segmentation_id}/corrections", response_model=SegmentationTrack)
def add_correction(
    segmentation_id: str, body: SegmentationCorrection, db: Session = Depends(db_session)
) -> SegmentationTrack:
    get_segmentation_or_404(db, segmentation_id)
    raise _sam2_unavailable()


@router.delete("/segmentations/{segmentation_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_segmentation(segmentation_id: str, db: Session = Depends(db_session)) -> Response:
    get_segmentation_or_404(db, segmentation_id)
    raise _sam2_unavailable()
