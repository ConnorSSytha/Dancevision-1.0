"""PoseSequence: the on-disk/in-memory container for one analyzed video segment.

Stored as a single compressed ``.npz`` (``pose.npz``) per analysis. See docs/DATA_FORMATS.md.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from app.vision.pose.skeleton import CANONICAL_JOINTS, MIRROR_PERMUTATION, NUM_JOINTS

FORMAT_VERSION = 1
BLOCKED_JOINTS = "joint_recovery_unavailable"  # (T, J), canonical order

# Per-frame tracking status codes (PoseSequence.frame_status).
FRAME_TRACKED = 0  # the selected dancer's pose was found
FRAME_LOW_CONFIDENCE = 1  # found, but core joints (shoulders/hips) have low visibility
FRAME_LOST = 2  # the dancer was not found near the expected position
FRAME_AMBIGUOUS = 3  # another person overlaps the expected position; not guessed
FRAME_NOT_PROCESSED = 4
FRAME_STATUS_NAMES = ("tracked", "low_confidence", "lost", "ambiguous", "not_processed")


@dataclass
class PoseSequence:
    """Single-dancer pose time series on the working-video timeline.

    Shapes: T frames, J = NUM_JOINTS canonical joints.
      timestamps (T,) float64   seconds on the working-video timeline (absolute, not relative)
      frame_indices (T,) int64  working-video frame index
      kp2d (T,J,2) float32      pixels, x right / y down; NaN where missing
      conf2d (T,J) float32      0..1 (backend-specific confidence, see meta['confidence_semantics'])
      detected (T,) bool        a person was found and tracked in this frame
      bbox (T,4) float32        tracked dancer box [x1,y1,x2,y2] px; NaN when none
      provided (J,) bool        joint exists in the 2D backend's native skeleton
      kp3d (T,J,3) float32      estimated metres; X right, Y up, Z toward camera; hip-midpoint origin
      conf3d (T,J) float32
      raw: name -> ndarray      untouched native outputs (e.g. 'mediapipe_image' (T,33,5))
      meta: JSON-serializable dict (backend, model, device, params, raw skeleton names, notes)
      frame_status (T,) uint8   optional tracking status per frame (FRAME_* codes)
    """

    timestamps: np.ndarray
    frame_indices: np.ndarray
    image_size: tuple[int, int]
    kp2d: np.ndarray
    conf2d: np.ndarray
    detected: np.ndarray
    bbox: np.ndarray
    provided: np.ndarray
    source_2d: str
    kp3d: np.ndarray | None = None
    conf3d: np.ndarray | None = None
    provided_3d: np.ndarray | None = None
    source_3d: str | None = None
    raw: dict[str, np.ndarray] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)
    joint_names: tuple[str, ...] = CANONICAL_JOINTS
    frame_status: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.timestamps = np.asarray(self.timestamps, dtype=np.float64)
        self.frame_indices = np.asarray(self.frame_indices, dtype=np.int64)
        self.kp2d = np.asarray(self.kp2d, dtype=np.float32)
        self.conf2d = np.asarray(self.conf2d, dtype=np.float32)
        self.detected = np.asarray(self.detected, dtype=bool)
        self.bbox = np.asarray(self.bbox, dtype=np.float32)
        self.provided = np.asarray(self.provided, dtype=bool)
        t = len(self.timestamps)
        j = len(self.joint_names)
        expect = {
            "frame_indices": (self.frame_indices.shape, (t,)),
            "kp2d": (self.kp2d.shape, (t, j, 2)),
            "conf2d": (self.conf2d.shape, (t, j)),
            "detected": (self.detected.shape, (t,)),
            "bbox": (self.bbox.shape, (t, 4)),
            "provided": (self.provided.shape, (j,)),
        }
        if self.kp3d is not None:
            self.kp3d = np.asarray(self.kp3d, dtype=np.float32)
            self.conf3d = (
                np.asarray(self.conf3d, dtype=np.float32)
                if self.conf3d is not None
                else np.isfinite(self.kp3d).all(axis=-1).astype(np.float32)
            )
            self.provided_3d = (
                np.asarray(self.provided_3d, dtype=bool)
                if self.provided_3d is not None
                else np.isfinite(self.kp3d).all(axis=-1).any(axis=0)
            )
            expect["kp3d"] = (self.kp3d.shape, (t, j, 3))
            expect["conf3d"] = (self.conf3d.shape, (t, j))
        if self.frame_status is not None:
            self.frame_status = np.asarray(self.frame_status, dtype=np.uint8)
            expect["frame_status"] = (self.frame_status.shape, (t,))
        for name, (got, want) in expect.items():
            if tuple(got) != want:
                raise ValueError(f"PoseSequence.{name} has shape {got}, expected {want}")
        if t > 1 and np.any(np.diff(self.timestamps) <= 0):
            raise ValueError("PoseSequence.timestamps must be strictly increasing")

    # ---------------------------------------------------------------- properties
    @property
    def n_frames(self) -> int:
        return int(len(self.timestamps))

    @property
    def n_joints(self) -> int:
        return len(self.joint_names)

    @property
    def has_3d(self) -> bool:
        return self.kp3d is not None

    @property
    def sample_fps(self) -> float | None:
        if self.n_frames < 2:
            return None
        return float(1.0 / np.median(np.diff(self.timestamps)))

    @property
    def start_s(self) -> float:
        return float(self.timestamps[0]) if self.n_frames else 0.0

    @property
    def end_s(self) -> float:
        return float(self.timestamps[-1]) if self.n_frames else 0.0

    # ---------------------------------------------------------------- transforms
    def slice_time(self, start_s: float | None, end_s: float | None) -> PoseSequence:
        lo = -np.inf if start_s is None else start_s - 1e-6
        hi = np.inf if end_s is None else end_s + 1e-6
        m = (self.timestamps >= lo) & (self.timestamps <= hi)
        return self._select(m)

    def _select(self, m: np.ndarray) -> PoseSequence:
        raw = {k: v[m] if v.shape[:1] == m.shape else v for k, v in self.raw.items()}
        return replace(
            self,
            timestamps=self.timestamps[m],
            frame_indices=self.frame_indices[m],
            kp2d=self.kp2d[m],
            conf2d=self.conf2d[m],
            detected=self.detected[m],
            bbox=self.bbox[m],
            kp3d=None if self.kp3d is None else self.kp3d[m],
            conf3d=None if self.conf3d is None else self.conf3d[m],
            raw=raw,
            meta=dict(self.meta),
            frame_status=None if self.frame_status is None else self.frame_status[m],
        )

    def mirrored(self) -> PoseSequence:
        """Mirror working coordinates, anatomical labels and the canonical coaching veto."""
        w = float(self.image_size[0])
        kp2d = self.kp2d[:, MIRROR_PERMUTATION].copy()
        kp2d[..., 0] = w - kp2d[..., 0]
        bbox = self.bbox.copy()
        bbox[:, [0, 2]] = w - self.bbox[:, [2, 0]]
        kp3d = conf3d = prov3d = None
        if self.kp3d is not None:
            kp3d = self.kp3d[:, MIRROR_PERMUTATION].copy()
            kp3d[..., 0] = -kp3d[..., 0]
            conf3d = self.conf3d[:, MIRROR_PERMUTATION] if self.conf3d is not None else None
            prov3d = self.provided_3d[MIRROR_PERMUTATION] if self.provided_3d is not None else None
        meta = dict(self.meta)
        meta["mirrored"] = not bool(meta.get("mirrored", False))
        return replace(
            self,
            kp2d=kp2d,
            conf2d=self.conf2d[:, MIRROR_PERMUTATION],
            bbox=bbox,
            provided=self.provided[MIRROR_PERMUTATION],
            kp3d=kp3d,
            conf3d=conf3d,
            provided_3d=prov3d,
            raw={BLOCKED_JOINTS: self.raw[BLOCKED_JOINTS][:, MIRROR_PERMUTATION]} if BLOCKED_JOINTS in self.raw else {},
            meta=meta,
        )

    # ---------------------------------------------------------------- persistence
    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {
            "timestamps": self.timestamps,
            "frame_indices": self.frame_indices,
            "image_size": np.asarray(self.image_size, dtype=np.int64),
            "kp2d": self.kp2d,
            "conf2d": self.conf2d,
            "detected": self.detected,
            "bbox": self.bbox,
            "provided": self.provided,
        }
        if self.frame_status is not None:
            arrays["frame_status"] = self.frame_status
        if self.kp3d is not None:
            arrays["kp3d"] = self.kp3d
            arrays["conf3d"] = self.conf3d  # type: ignore[assignment]
            arrays["provided_3d"] = self.provided_3d  # type: ignore[assignment]
        for k, v in self.raw.items():
            arrays[f"raw__{k}"] = np.asarray(v)
        header = {
            "format_version": FORMAT_VERSION,
            "joint_names": list(self.joint_names),
            "source_2d": self.source_2d,
            "source_3d": self.source_3d,
            "meta": self.meta,
        }
        arrays["header_json"] = np.frombuffer(json.dumps(header).encode("utf-8"), dtype=np.uint8)
        tmp = path.with_name(path.name + ".tmp.npz")
        np.savez_compressed(tmp, **arrays)
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> PoseSequence:
        with np.load(Path(path), allow_pickle=False) as z:
            header = json.loads(bytes(z["header_json"]).decode("utf-8"))
            if header.get("format_version") != FORMAT_VERSION:
                raise ValueError(f"Unsupported pose file version {header.get('format_version')}")
            raw = {k[len("raw__") :]: z[k] for k in z.files if k.startswith("raw__")}
            has3d = "kp3d" in z.files
            return cls(
                timestamps=z["timestamps"],
                frame_indices=z["frame_indices"],
                image_size=tuple(int(x) for x in z["image_size"]),  # type: ignore[arg-type]
                kp2d=z["kp2d"],
                conf2d=z["conf2d"],
                detected=z["detected"],
                bbox=z["bbox"],
                provided=z["provided"],
                source_2d=header["source_2d"],
                kp3d=z["kp3d"] if has3d else None,
                conf3d=z["conf3d"] if has3d else None,
                provided_3d=z["provided_3d"] if has3d else None,
                source_3d=header.get("source_3d"),
                raw=raw,
                meta=header.get("meta", {}),
                joint_names=tuple(header["joint_names"]),
                frame_status=z["frame_status"] if "frame_status" in z.files else None,
            )

    @classmethod
    def empty_like_frames(
        cls,
        timestamps: np.ndarray,
        frame_indices: np.ndarray,
        image_size: tuple[int, int],
        source_2d: str,
        with_3d: bool,
    ) -> PoseSequence:
        """All-missing sequence of the given length (useful for incremental filling)."""
        t = len(timestamps)
        return cls(
            timestamps=timestamps,
            frame_indices=frame_indices,
            image_size=image_size,
            kp2d=np.full((t, NUM_JOINTS, 2), np.nan, np.float32),
            conf2d=np.zeros((t, NUM_JOINTS), np.float32),
            detected=np.zeros(t, bool),
            bbox=np.full((t, 4), np.nan, np.float32),
            provided=np.zeros(NUM_JOINTS, bool),
            source_2d=source_2d,
            kp3d=np.full((t, NUM_JOINTS, 3), np.nan, np.float32) if with_3d else None,
            conf3d=np.zeros((t, NUM_JOINTS), np.float32) if with_3d else None,
            provided_3d=np.zeros(NUM_JOINTS, bool) if with_3d else None,
        )
