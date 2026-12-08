"""MediaPipe Pose Landmarker backend (Tasks API, IMAGE running mode, CPU).

This release runs MediaPipe on the CPU only: the GPU delegate has not been validated on this
platform, and the registry never uses a device without a successful warm-up inference.

Each detection returns, per person, the 33 MediaPipe landmarks:
  * image (33, 5): x_px, y_px (pixels of the *input* image), z_rel (MediaPipe's relative depth,
    same scale as x, hip-centred), visibility, presence
  * world (33, 5): x, y, z in metres (MediaPipe world axes: x right, y DOWN, z AWAY from the
    camera... as documented by MediaPipe: origin at the hip midpoint), visibility, presence
Raw values are preserved untouched; conversion to the canonical axes happens in
``world_to_canonical``.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app.core.errors import ModelUnavailableError
from app.vision.assets import asset_for, asset_local_path, is_downloaded
from app.vision.registry import ManagedBackend

CORE_LANDMARKS = (11, 12, 23, 24)  # shoulders + hips (MediaPipe 33 indices)


@dataclass
class MPPose:
    image: np.ndarray  # (33, 5) float32
    world: np.ndarray | None  # (33, 5) float32

    def box(self, min_visibility: float = 0.3, pad: float = 0.04) -> np.ndarray:
        """Bounding box of visible landmarks (input-image px), padded by a fraction of its size."""
        pts = self.image[:, :2]
        vis = self.image[:, 3] >= min_visibility
        if vis.sum() < 4:
            vis = np.ones(len(pts), bool)
        x1, y1 = pts[vis].min(axis=0)
        x2, y2 = pts[vis].max(axis=0)
        w, h = x2 - x1, y2 - y1
        return np.array([x1 - pad * w, y1 - pad * h, x2 + pad * w, y2 + pad * h], np.float32)

    def core_visibility(self) -> float:
        return float(np.mean(self.image[list(CORE_LANDMARKS), 3]))

    def shifted(self, dx: float, dy: float) -> MPPose:
        img = self.image.copy()
        img[:, 0] += dx
        img[:, 1] += dy
        return MPPose(image=img, world=self.world)


def world_to_canonical(world_xyz: np.ndarray) -> np.ndarray:
    """MediaPipe world axes (x right, y down, z away from the camera) -> canonical camera axes
    (X right, Y up, Z toward the camera). Metres, hip-midpoint origin, *estimated*."""
    out = np.asarray(world_xyz, np.float32).copy()
    out[..., 1] *= -1.0
    out[..., 2] *= -1.0
    return out


class MediaPipePoseBackend(ManagedBackend):
    id = "mediapipe_pose"
    name = "MediaPipe Pose Landmarker"
    kind = "pose2d"
    provides = ("pose2d", "pose3d_world")
    optional = False

    def __init__(self) -> None:
        super().__init__()
        self._model_path: Path | None = None
        self._landmarkers: dict[tuple[str, int], Any] = {}
        self._infer_lock = threading.Lock()

    # ---------------------------------------------------------------- registry hooks
    def check_installed(self) -> tuple[bool, str | None]:
        try:
            from mediapipe.tasks.python import vision  # noqa: F401
        except Exception as e:  # noqa: BLE001
            return False, (
                f"MediaPipe is not installed ({e}). Run: backend/.venv/bin/pip install -r backend/requirements.txt"
            )
        return True, None

    def default_variant(self) -> str | None:
        return "full"

    def candidate_devices(self) -> list[str]:
        # GPU delegate deliberately not offered until it is validated on this platform.
        return ["cpu"]

    def _path(self, variant: str) -> Path:
        spec = asset_for(self.id, variant)
        if not is_downloaded(spec):
            raise ModelUnavailableError(
                f"The MediaPipe '{variant}' model is not downloaded.",
                hint="Run `make models` (or backend/.venv/bin/python scripts/download_models.py).",
            )
        return asset_local_path(spec)

    def _create(self, model_path: Path, num_poses: int, running_mode: str = "IMAGE") -> Any:
        from mediapipe.tasks.python import BaseOptions, vision

        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path), delegate=BaseOptions.Delegate.CPU),
            running_mode=vision.RunningMode.VIDEO if running_mode == "VIDEO" else vision.RunningMode.IMAGE,
            num_poses=num_poses,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_segmentation_masks=False,
        )
        return vision.PoseLandmarker.create_from_options(options)

    def _validate_on(self, device: str, variant: str) -> None:
        if device != "cpu":
            raise ModelUnavailableError(f"Device {device} is not supported by this backend in this release.")
        import mediapipe as mp

        lm = self._create(self._path(variant), 1)
        try:
            img = np.full((256, 256, 3), 127, np.uint8)
            lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=img))
        finally:
            lm.close()

    def _load(self, variant: str, device: str) -> None:
        self._model_path = self._path(variant)
        self._landmarkers = {}

    def _unload(self) -> None:
        for lm in self._landmarkers.values():
            try:
                lm.close()
            except Exception:  # noqa: BLE001
                pass
        self._landmarkers = {}
        self._model_path = None

    # ---------------------------------------------------------------- inference
    def detect(self, rgb: np.ndarray, num_poses: int = 2, *, variant: str | None = None) -> list[MPPose]:
        """Detect up to ``num_poses`` people in an RGB uint8 image (IMAGE mode, no temporal
        smoothing: every frame is an independent, raw prediction)."""
        import mediapipe as mp

        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb, dtype=np.uint8))
        # Pin the variant per call. Another request can change the default or unload cached
        # graphs, so keep the registry lock through this inference.
        with self._lock:
            requested = variant or self._loaded_variant
            if requested is None:
                raise ModelUnavailableError("MediaPipe is not loaded.", hint="Retry the analysis.")
            key = (requested, num_poses)
            if key not in self._landmarkers:
                path = self._model_path if requested == self._loaded_variant else self._path(requested)
                assert path is not None
                try:
                    self._landmarkers[key] = self._create(path, num_poses)
                except (OSError, RuntimeError, ValueError) as e:
                    raise ModelUnavailableError(
                        f"MediaPipe could not load the {requested} model ({e}).",
                        hint="Check the model weights on the System page and try again.",
                    ) from e
            with self._infer_lock:
                res = self._landmarkers[key].detect(image)
        return _to_poses(res, rgb.shape[1], rgb.shape[0])

    def has_variant(self, variant: str) -> bool:
        try:
            return self._path(variant).is_file()
        except Exception:  # noqa: BLE001
            return False

    def detect_with(self, variant: str, rgb: np.ndarray, num_poses: int = 2) -> list[MPPose]:
        """IMAGE-mode detection with another model variant (e.g. a targeted 'heavy' retry) without
        replacing the loaded one."""
        return self.detect(rgb, num_poses, variant=variant)

    def video_session(self, num_poses: int, *, variant: str | None = None) -> VideoSession:
        """A fresh VIDEO-mode landmarker for one pass over consecutive frames. MediaPipe keeps
        temporal state between calls (it tracks the previous pose instead of re-detecting), so
        every pass — and every restart after the dancer was lost — needs its own session, and
        timestamps must strictly increase within a session."""
        with self._lock:
            path = self._path(variant) if variant is not None and variant != self._loaded_variant else self._model_path
            if path is None:
                raise ModelUnavailableError("MediaPipe is not loaded.", hint="Retry the analysis.")
        return VideoSession(self._create(path, num_poses, "VIDEO"), self._infer_lock)


def _to_poses(res: Any, w: int, h: int) -> list[MPPose]:
    out: list[MPPose] = []
    for i, lms in enumerate(res.pose_landmarks):
        img = np.array(
            [[p.x * w, p.y * h, p.z, p.visibility or 0.0, p.presence or 0.0] for p in lms], np.float32
        )
        world = None
        if i < len(res.pose_world_landmarks):
            world = np.array(
                [
                    [p.x, p.y, p.z, p.visibility or 0.0, p.presence or 0.0]
                    for p in res.pose_world_landmarks[i]
                ],
                np.float32,
            )
        out.append(MPPose(image=img, world=world))
    return out


class VideoSession:
    """VIDEO running mode: one landmarker with temporal state. ``detect`` refuses timestamps that
    do not increase (MediaPipe would raise deep inside the graph); ``close`` releases the graph."""

    def __init__(self, landmarker: Any, lock: Any) -> None:
        self._lm = landmarker
        self._lock = lock
        self.last_ts_ms = -1
        self.calls = 0

    def detect(self, rgb: np.ndarray, ts_ms: int) -> list[MPPose]:
        import mediapipe as mp

        if ts_ms <= self.last_ts_ms:
            raise ValueError(
                f"VIDEO mode needs increasing timestamps ({ts_ms} ms after {self.last_ts_ms} ms)."
            )
        self.last_ts_ms = ts_ms
        self.calls += 1
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb, dtype=np.uint8))
        with self._lock:
            res = self._lm.detect_for_video(image, ts_ms)
        return _to_poses(res, rgb.shape[1], rgb.shape[0])

    def close(self) -> None:
        try:
            self._lm.close()
        except Exception:  # noqa: BLE001
            pass
