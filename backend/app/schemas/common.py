"""Shared schema primitives and vocabularies."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field


def _ensure_utc(v: datetime) -> datetime:
    # SQLite drops tzinfo; everything we store is UTC.
    return v.replace(tzinfo=UTC) if v.tzinfo is None else v.astimezone(UTC)


UTCDateTime = Annotated[datetime, AfterValidator(_ensure_utc)]


class APIModel(BaseModel):
    # Response schemas mark fields with defaults as required (they are always serialized), so
    # generated TypeScript types don't make every defaulted field optional.
    model_config = ConfigDict(
        from_attributes=True,
        populate_by_name=True,
        json_schema_serialization_defaults_required=True,
    )


TaskStatus = Literal["queued", "running", "completed", "failed", "cancelled", "interrupted"]
VideoStatus = Literal["processing", "ready", "failed"]
VideoRole = Literal["reference", "performance"]
VideoSource = Literal["upload", "webcam"]

PoseBackendId = Literal["mediapipe", "rtmpose"]
Recon3DBackendId = Literal["mediapipe_world", "sam3d_body", "none"]
BBoxSource = Literal["segmentation", "detector", "mediapipe", "dancer_selection"]
DevicePreference = Literal["auto", "cpu", "accelerator"]

BodyRegion = Literal[
    "head",
    "chest",
    "torso",
    "pelvis",
    "left_arm",
    "right_arm",
    "left_leg",
    "right_leg",
    "left_foot",
    "right_foot",
    "whole_body",
]
CameraView = Literal["frontal", "back", "three_quarter", "side", "unknown"]
ReliabilityLevel = Literal["high", "medium", "low"]


class ErrorBody(APIModel):
    code: str
    message: str
    hint: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class ErrorResponse(APIModel):
    error: ErrorBody


class TimeRange(APIModel):
    start_s: float
    end_s: float


class OkResponse(APIModel):
    ok: bool = True
    message: str | None = None
