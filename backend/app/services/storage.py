"""File-system helpers: entity directories, safe deletion, storage accounting.

All deletions go through ``remove_path`` which refuses to touch anything outside the data
directory, so a corrupted DB path can never delete user files elsewhere.
"""

from __future__ import annotations

import logging
import shutil
import threading
import time
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.errors import AppError
from app.database import models as m
from app.schemas.system import StorageInfo

log = logging.getLogger("dancevision.storage")


def _inside_data_dir(path: Path) -> bool:
    root = get_settings().data_dir.resolve()
    try:
        Path(path).resolve().relative_to(root)
    except ValueError:
        return False
    return True


def remove_path(path: Path | None) -> None:
    """Delete a file or directory tree inside the data dir (no-op if missing)."""
    if path is None:
        return
    path = Path(path)
    if not path.exists() and not path.is_symlink():
        return
    if not _inside_data_dir(path) or path.resolve() == get_settings().data_dir.resolve():
        raise AppError(f"Refusing to delete a path outside the data directory: {path}", status_code=500)
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path, ignore_errors=False)
    else:
        path.unlink(missing_ok=True)


def video_dir(video: m.Video) -> Path:
    return get_settings().video_dir(video.project_id, video.id)


def analysis_dir(analysis: m.PoseAnalysis) -> Path:
    return get_settings().analysis_dir(analysis.project_id, analysis.id)


def segmentation_dir(seg: m.SegmentationTrack) -> Path:
    return get_settings().segmentation_dir(seg.project_id, seg.id)


def comparison_dir(comparison: m.Comparison) -> Path:
    return get_settings().comparison_dir(comparison.project_id, comparison.id)


def comparisons_using_analyses(db: Session, analysis_ids: list[str]) -> list[m.Comparison]:
    if not analysis_ids:
        return []
    q = select(m.Comparison).where(
        m.Comparison.reference_analysis_id.in_(analysis_ids)
        | m.Comparison.performance_analysis_id.in_(analysis_ids)
    )
    return list(db.scalars(q))


def delete_comparison_files(comparison: m.Comparison) -> None:
    remove_path(comparison_dir(comparison))


def delete_analysis_files(db: Session, analysis: m.PoseAnalysis) -> None:
    for c in comparisons_using_analyses(db, [analysis.id]):
        delete_comparison_files(c)
    remove_path(analysis_dir(analysis))


def video_artifact_paths(db: Session, video: m.Video) -> list[Path]:
    """Every directory holding the video or data derived from it (collect *before* deleting rows,
    then delete the rows, then the files: a failed file removal can leave orphan files but never
    rows that point at missing files)."""
    analyses = list(video.analyses)
    paths = [comparison_dir(c) for c in comparisons_using_analyses(db, [a.id for a in analyses])]
    paths += [analysis_dir(a) for a in analyses]
    paths += [segmentation_dir(s) for s in video.segmentations]
    paths.append(video_dir(video))
    return paths


def delete_video_files(db: Session, video: m.Video) -> None:
    """Remove a video's directory and every derived artefact that depends on it."""
    for path in video_artifact_paths(db, video):
        remove_path(path)


def remove_paths(paths: list[Path]) -> None:
    for path in paths:
        try:
            remove_path(path)
        except OSError:
            log.exception("could not remove %s", path)


def delete_project_files(project_id: str) -> None:
    remove_path(get_settings().project_dir(project_id))


def dependent_target_ids(db: Session, video: m.Video) -> list[str]:
    """Ids of every entity whose jobs must stop before ``video`` is deleted."""
    analysis_ids = [a.id for a in video.analyses]
    ids = [video.id, *analysis_ids, *(s.id for s in video.segmentations)]
    ids += [c.id for c in comparisons_using_analyses(db, analysis_ids)]
    return ids


# ============================================================================== accounting
def dir_size(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for p in path.rglob("*"):
        try:
            if p.is_file() and not p.is_symlink():
                total += p.stat().st_size
        except OSError:
            continue
    return total


_usage_lock = threading.Lock()
_usage_cache: tuple[float, StorageInfo] | None = None


def storage_usage(max_age_s: float = 30.0) -> StorageInfo:
    global _usage_cache
    with _usage_lock:
        now = time.monotonic()
        if _usage_cache is not None and now - _usage_cache[0] < max_age_s:
            return _usage_cache[1]
        s = get_settings()
        videos = analysis = 0
        if s.projects_dir.exists():
            for proj in s.projects_dir.iterdir():
                if not proj.is_dir():
                    continue
                videos += dir_size(proj / "videos")
                analysis += sum(dir_size(proj / d) for d in ("analyses", "segmentations", "comparisons"))
        models = dir_size(s.models_dir.resolve()) if s.models_dir.exists() else 0
        cache = dir_size(s.cache_dir) + dir_size(s.tmp_dir)
        db_size = s.db_path.stat().st_size if s.db_path.exists() else 0
        free = shutil.disk_usage(s.data_dir).free
        info = StorageInfo(
            data_dir=str(s.data_dir),
            total_bytes=videos + analysis + models + cache + db_size,
            videos_bytes=videos,
            analysis_bytes=analysis,
            models_bytes=models,
            cache_bytes=cache,
            disk_free_bytes=free,
        )
        _usage_cache = (now, info)
        return info


def invalidate_usage_cache() -> None:
    global _usage_cache
    with _usage_lock:
        _usage_cache = None
