"""User preferences persisted in the app_settings table."""

from __future__ import annotations

from sqlalchemy.orm import Session

from app.database import models as m
from app.database.session import session_scope
from app.schemas.settings import UserPreferences

_KEY = "preferences"


def get_preferences(session: Session | None = None) -> UserPreferences:
    if session is None:
        with session_scope() as s:
            return get_preferences(s)
    row = session.get(m.AppSetting, _KEY)
    if row is None or not isinstance(row.value, dict):
        return UserPreferences()
    # Unknown/invalid stored keys fall back to defaults instead of failing the app.
    try:
        return UserPreferences.model_validate(row.value)
    except Exception:  # noqa: BLE001
        return UserPreferences()


def save_preferences(prefs: UserPreferences, session: Session | None = None) -> UserPreferences:
    if session is None:
        with session_scope() as s:
            return save_preferences(prefs, s)
    row = session.get(m.AppSetting, _KEY)
    data = prefs.model_dump(mode="json")
    if row is None:
        session.add(m.AppSetting(key=_KEY, value=data))
    else:
        row.value = data
    session.flush()
    return prefs
