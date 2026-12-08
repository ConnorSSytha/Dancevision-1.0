"""User preferences endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import db_session
from app.schemas.settings import UserPreferences
from app.services.preferences import get_preferences, save_preferences

router = APIRouter(prefix="/api", tags=["settings"])


@router.get("/settings", response_model=UserPreferences)
def read_settings(db: Session = Depends(db_session)) -> UserPreferences:
    return get_preferences(db)


@router.put("/settings", response_model=UserPreferences)
def update_settings(prefs: UserPreferences, db: Session = Depends(db_session)) -> UserPreferences:
    saved = save_preferences(prefs, db)
    db.commit()
    return saved
