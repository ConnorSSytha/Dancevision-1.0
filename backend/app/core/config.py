"""Application configuration.

Static, process-level configuration comes from environment variables prefixed with
``DANCEVISION_`` (or a ``.env`` file in ``backend/``). User-editable preferences (model choice,
quality, privacy toggles...) live in the database instead — see ``app.services.preferences``.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = BACKEND_ROOT.parent

APP_VERSION = "0.1.0"

# Bump when pose post-processing changes in a way that invalidates cached analyses.
POSE_PIPELINE_VERSION = "1"
# Bump when feature extraction / alignment / feedback changes invalidate cached comparisons.
ANALYSIS_ENGINE_VERSION = "1"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="DANCEVISION_", env_file=str(BACKEND_ROOT / ".env"), extra="ignore"
    )

    data_dir: Path = Field(default=REPO_ROOT / "data", description="Root for all local data")
    host: str = "127.0.0.1"
    port: int = 8000
    cors_origins: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ]
    max_upload_mb: int = 4096
    frontend_dist: Path = REPO_ROOT / "frontend" / "dist"
    ffmpeg_binary: str = "ffmpeg"
    ffprobe_binary: str = "ffprobe"
    # Hardware validation runs a tiny warm-up inference per backend/device at startup.
    validate_hardware_on_startup: bool = True
    log_level: str = "INFO"

    # ---- derived paths -------------------------------------------------------------
    @property
    def db_path(self) -> Path:
        return self.data_dir / "dancevision.db"

    @property
    def database_url(self) -> str:
        return f"sqlite:///{self.db_path}"

    @property
    def projects_dir(self) -> Path:
        return self.data_dir / "projects"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def tmp_dir(self) -> Path:
        return self.data_dir / "tmp"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.projects_dir, self.models_dir, self.tmp_dir, self.cache_dir):
            d.mkdir(parents=True, exist_ok=True)

    # ---- per-entity storage layout ---------------------------------------------------
    def project_dir(self, project_id: str) -> Path:
        return self.projects_dir / project_id

    def video_dir(self, project_id: str, video_id: str) -> Path:
        return self.project_dir(project_id) / "videos" / video_id

    def segmentation_dir(self, project_id: str, segmentation_id: str) -> Path:
        return self.project_dir(project_id) / "segmentations" / segmentation_id

    def analysis_dir(self, project_id: str, analysis_id: str) -> Path:
        return self.project_dir(project_id) / "analyses" / analysis_id

    def comparison_dir(self, project_id: str, comparison_id: str) -> Path:
        return self.project_dir(project_id) / "comparisons" / comparison_id

    def to_relative(self, path: Path) -> str:
        """Store paths in the DB relative to data_dir so the data folder can be moved."""
        return str(Path(path).resolve().relative_to(self.data_dir.resolve()))

    def to_absolute(self, rel: str | None) -> Path | None:
        if rel is None:
            return None
        return self.data_dir / rel


@lru_cache
def get_settings() -> Settings:
    return Settings()


def reset_settings_cache() -> None:
    """Used by tests that point DANCEVISION_DATA_DIR at a temp dir."""
    get_settings.cache_clear()
