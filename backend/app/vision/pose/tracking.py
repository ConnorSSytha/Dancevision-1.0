"""Follow one manually selected, isolated dancer through per-frame detections.

Each frame, the pipeline runs MediaPipe (IMAGE mode, up to 2 people) on a square crop around the
dancer's predicted position. This tracker decides which candidate (if any) is the selected
dancer:

* ``tracked``   exactly one candidate overlaps the predicted box well enough;
* ``ambiguous`` two candidates overlap the predicted box comparably — another person is too
  close to tell them apart, so nothing is recorded for the frame (no guessing);
* ``lost``      no candidate overlaps the predicted box; the search region grows on the next
  frames so the dancer can be re-acquired.

This is deliberately single-target tracking for isolated dancers, not multi-person (group)
tracking: a dancer who walks behind someone else will produce lost/ambiguous gaps rather than a
possibly wrong identity.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from app.vision.pose.mediapipe_backend import MPPose

Status = Literal["tracked", "ambiguous", "lost"]

MIN_MATCH_IOU = 0.3  # candidate must overlap the predicted box at least this much
MIN_MATCH_IOU_CENTRED = 0.15  # ... or this much when its centre lies inside the predicted box
AMBIGUITY_RATIO = 0.6  # 2nd-best overlap >= 60 % of the best overlap -> ambiguous
MAX_AREA_CHANGE = 2.8  # larger jumps in box area are treated as identity risk (ambiguous)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / ua) if ua > 0 else 0.0


def _area(b: np.ndarray) -> float:
    return float(max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]))


# Appearance (clothing colour) model: hue/saturation histogram of the torso region between the
# shoulders and hips. Distinguishes dancers in different clothes when they cross or occlude each
# other; with identical costumes it cannot help, and overlap ambiguity rules still apply.
TORSO = (11, 12, 23, 24)  # MediaPipe 33: shoulders, hips
APPEARANCE_MAX_DIST = 0.5  # Bhattacharyya distance above which a candidate is "someone else"
APPEARANCE_UPDATE_MAX_DIST = 0.3
APPEARANCE_RATE = 0.05
BANK_MIN_NOVELTY = 0.12  # a confirmed look this different from all stored looks is added to the bank


def torso_histogram(rgb: np.ndarray, pose: MPPose) -> np.ndarray | None:
    """Normalized 16x8 hue/saturation histogram of the torso (None if not visible enough)."""
    import cv2

    pts = pose.image[list(TORSO)]
    if np.any(pts[:, 3] < 0.5) or not np.isfinite(pts[:, :2]).all():
        return None
    x1, y1 = pts[:, :2].min(axis=0)
    x2, y2 = pts[:, :2].max(axis=0)
    w, h = x2 - x1, y2 - y1
    x1, x2 = x1 + 0.2 * w, x2 - 0.2 * w  # stay off the arms / background
    y1, y2 = y1 + 0.1 * h, y2 - 0.1 * h
    H, W = rgb.shape[:2]
    xa, xb = int(max(0, x1)), int(min(W, x2))
    ya, yb = int(max(0, y1)), int(min(H, y2))
    if xb - xa < 6 or yb - ya < 6:
        return None
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb[ya:yb, xa:xb]), cv2.COLOR_RGB2HSV)
    valid = ((hsv[..., 2] > 25) & (hsv[..., 2] < 250)).astype(np.uint8)
    if valid.sum() < 20:
        return None
    hist = cv2.calcHist([hsv], [0, 1], valid, [16, 8], [0, 180, 0, 256]).astype(np.float32)
    total = float(hist.sum())
    return hist / total if total > 0 else None


def torso_centre(pose: MPPose) -> tuple[np.ndarray | None, float | None]:
    """Centre of the shoulders and hips (image px) and the shoulder-to-hip length."""
    t = pose.image[list(TORSO), :2]
    if not np.all(np.isfinite(t)):
        return None, None
    length = float(np.linalg.norm((t[0] + t[1]) / 2 - (t[2] + t[3]) / 2))
    return t.mean(axis=0), (length if length > 1e-6 else None)


def appearance_distance(a: np.ndarray, b: np.ndarray) -> float:
    import cv2

    return float(cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA))


@dataclass
class Decision:
    status: Status
    pose: MPPose | None = None
    box: np.ndarray | None = None
    reason: str | None = None
    n_candidates: int = 0


@dataclass
class SingleDancerTracker:
    frame_w: int
    frame_h: int
    box: np.ndarray | None = None  # last accepted box (frame px)
    margin: float = 0.4  # crop margin as a fraction of the box's longer side, each side
    vel: np.ndarray = field(default_factory=lambda: np.zeros(4, np.float32))
    lost_frames: int = 0
    appearance: np.ndarray | None = None  # torso colour histogram of the selected dancer
    # Options used by Thorough Analysis (the defaults are the standard behaviour):
    box_min_visibility: float = 0.3  # landmarks defining the track box (0 = whole skeleton, hidden legs too)
    keep_margin_y: float = 0.15  # keep-region margin above/below the box, fraction of its height
    bank_size: int = 0  # > 0: also compare candidates with up to N stored looks of the dancer
    appearance_bank: list[np.ndarray] = field(default_factory=list)
    # Re-acquisition right after the dancer was lost (Thorough): for the first `reacquire_frames`
    # lost frames a candidate's torso must lie within `reacquire_torso` (+2 % per lost frame) torso
    # lengths of the last confirmed torso — a different person who steps into the dancer's place is
    # not taken for the dancer. (Torso, not box: the box of a skeleton with hidden legs is noisy.)
    reacquire_torso: float | None = None
    reacquire_frames: int = 15
    last_torso: np.ndarray | None = None  # (x, y) centre of the last confirmed torso
    last_torso_len: float | None = None

    @classmethod
    def from_selection(
        cls, box: list[float] | np.ndarray, frame_w: int, frame_h: int, **options: Any
    ) -> SingleDancerTracker:
        return cls(frame_w=frame_w, frame_h=frame_h, box=np.asarray(box, np.float32), **options)

    def look_distance(self, hist: np.ndarray) -> float:
        """Colour distance of a candidate's torso to the dancer: the running look, or the closest
        stored look when a bank is kept (turns and arm positions change the torso's colours)."""
        d = appearance_distance(self.appearance, hist) if self.appearance is not None else 0.0
        for look in self.appearance_bank:
            d = min(d, appearance_distance(look, hist))
        return d

    @property
    def initialized(self) -> bool:
        return self.box is not None

    def predicted_box(self) -> np.ndarray:
        assert self.box is not None
        damp = 0.5 ** min(self.lost_frames, 6)  # stop extrapolating while lost
        return self.box + self.vel * damp

    def keep_region(self) -> tuple[int, int, int, int] | None:
        """Area around the predicted dancer that stays visible to the detector (frame px).

        Everything else in the crop is blanked so neighbouring dancers are not detected instead of
        the selected one. Generous horizontally (arms), grows slowly while the dancer is lost.
        Keypoints are never modified — this only restricts where the detector looks."""
        if self.box is None:
            return None
        b = self.predicted_box()
        w, h = b[2] - b[0], b[3] - b[1]
        grow = min(0.5, 0.05 * self.lost_frames)
        mx, my = (0.45 + grow) * w, (self.keep_margin_y + grow / 2) * h
        return (
            int(max(0, b[0] - mx)),
            int(max(0, b[1] - my)),
            int(min(self.frame_w, b[2] + mx)),
            int(min(self.frame_h, b[3] + my)),
        )

    def search_region(self) -> tuple[int, int, int, int]:
        """Square crop (frame px) around the predicted box; grows a little while the dancer is lost."""
        if self.box is None:
            return 0, 0, self.frame_w, self.frame_h
        b = self.predicted_box()
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        side = max(b[2] - b[0], b[3] - b[1]) * (1 + 2 * self.margin)
        side *= min(1.5, 1.0 + 0.05 * self.lost_frames)
        side = float(min(max(side, 96.0), max(self.frame_w, self.frame_h)))
        x1 = int(round(min(max(cx - side / 2, 0), max(self.frame_w - side, 0))))
        y1 = int(round(min(max(cy - side / 2, 0), max(self.frame_h - side, 0))))
        x2 = int(round(min(self.frame_w, x1 + side)))
        y2 = int(round(min(self.frame_h, y1 + side)))
        return x1, y1, x2, y2

    def update(self, candidates: list[MPPose], rgb: np.ndarray | None = None) -> Decision:
        """Choose the selected dancer among candidates (frame coordinates). ``rgb`` (the full
        frame) enables the clothing-colour check that prevents identity swaps."""
        n = len(candidates)
        if self.box is None:
            # Auto-initialisation (no manual selection): only when exactly one person is visible.
            if n == 1:
                self.box = candidates[0].box(self.box_min_visibility)
                if rgb is not None:
                    self.appearance = torso_histogram(rgb, candidates[0])
                return Decision("tracked", candidates[0], self.box.copy(), n_candidates=1)
            if n == 0:
                return Decision("lost", reason="No dancer detected.", n_candidates=0)
            return Decision(
                "ambiguous",
                reason="Several people are visible and no dancer was selected.",
                n_candidates=n,
            )
        pred = self.predicted_box()
        pcx, pcy = (pred[0] + pred[2]) / 2, (pred[1] + pred[3]) / 2
        scored = []
        for c in candidates:
            cb = c.box(self.box_min_visibility)
            ov = iou(cb, pred)
            ccx, ccy = (cb[0] + cb[2]) / 2, (cb[1] + cb[3]) / 2
            centred = pred[0] <= ccx <= pred[2] and pred[1] <= ccy <= pred[3]
            if ov >= MIN_MATCH_IOU or (centred and ov >= MIN_MATCH_IOU_CENTRED):
                dist = float(np.hypot(ccx - pcx, ccy - pcy))
                scored.append((ov, -dist, c, cb))
        if scored and self.reacquire_torso is not None and 0 < self.lost_frames <= self.reacquire_frames:
            scored = [item for item in scored if self._continues_torso(item[2])]
        others = 0
        if scored and rgb is not None and self.appearance is not None:
            kept = []
            for item in scored:
                hist = torso_histogram(rgb, item[2])
                if hist is not None and self.look_distance(hist) > APPEARANCE_MAX_DIST:
                    others += 1  # overlaps the expected position but is dressed differently
                    continue
                kept.append(item)
            scored = kept
        if not scored and others:
            self.lost_frames += 1
            return Decision(
                "lost",
                reason="Another person is at the dancer's position (the dancer may be hidden behind them).",
                n_candidates=n,
            )
        if not scored:
            self.lost_frames += 1
            reason = (
                "The selected dancer was not found near the expected position."
                if n == 0
                else "Only other people were found near the expected position."
            )
            return Decision("lost", reason=reason, n_candidates=n)
        scored.sort(key=lambda s: (s[0], s[1]), reverse=True)
        best_iou, _, best, best_box = scored[0]
        if len(scored) > 1 and scored[1][0] >= AMBIGUITY_RATIO * best_iou:
            self.lost_frames += 1
            return Decision(
                "ambiguous", reason="Another person overlaps the selected dancer.", n_candidates=n
            )
        ratio = _area(best_box) / max(_area(pred), 1.0)
        if ratio > MAX_AREA_CHANGE or ratio < 1.0 / MAX_AREA_CHANGE:
            self.lost_frames += 1
            return Decision(
                "ambiguous",
                reason="The detected body size changed abruptly (possible other person).",
                n_candidates=n,
            )
        self.last_torso, self.last_torso_len = torso_centre(best)
        new_vel = best_box - self.box if self.lost_frames == 0 else np.zeros(4, np.float32)
        self.vel = (0.5 * self.vel + 0.5 * new_vel).astype(np.float32)
        self.box = best_box.astype(np.float32)
        self.lost_frames = 0
        if rgb is not None:
            hist = torso_histogram(rgb, best)
            if hist is not None:
                if self.appearance is None:
                    self.appearance = hist  # first confirmed frame after the manual selection
                elif appearance_distance(self.appearance, hist) < APPEARANCE_UPDATE_MAX_DIST:
                    mixed = (1 - APPEARANCE_RATE) * self.appearance + APPEARANCE_RATE * hist
                    self.appearance = mixed / float(mixed.sum())
                if self.bank_size and BANK_MIN_NOVELTY < self.look_distance(hist) <= APPEARANCE_MAX_DIST:
                    # A confirmed frame that looks new (turned, arms across the torso): remember it.
                    self.appearance_bank.append(hist)
                    del self.appearance_bank[: max(0, len(self.appearance_bank) - self.bank_size)]
        return Decision("tracked", best, self.box.copy(), n_candidates=n)

    def adopt(self, pose: MPPose) -> None:
        """Take a pose confirmed by an external identity cue (SAM 2's mask) as the dancer's position."""
        box = pose.box(self.box_min_visibility)
        if self.box is not None and self.lost_frames == 0:
            self.vel = (0.5 * self.vel + 0.5 * (box - self.box)).astype(np.float32)
        else:
            self.vel = np.zeros(4, np.float32)
        self.box = box.astype(np.float32)
        self.lost_frames = 0
        self.last_torso, self.last_torso_len = torso_centre(pose)

    def _continues_torso(self, pose: MPPose) -> bool:
        if self.last_torso is None or not self.last_torso_len or self.reacquire_torso is None:
            return True
        c, _ = torso_centre(pose)
        limit = (self.reacquire_torso + 0.02 * self.lost_frames) * self.last_torso_len
        return c is not None and float(np.hypot(*(c - self.last_torso))) <= limit
