"""Review MediaPipe knee and ankle predictions using observed SAM masks and nearby poses."""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntFlag

import cv2
import numpy as np

from app.vision.pose.mediapipe_backend import MPPose
from app.vision.pose.skeleton import NUM_JOINTS, J
from app.vision.sam2_guide import MASK_DOWNSCALE, GuideResult, MaskSample

LEG_LANDMARKS = (25, 26, 27, 28)
LEG_NAMES = ("left_knee", "right_knee", "left_ankle", "right_ankle")
TORSO_LANDMARKS = (11, 12, 23, 24)
LEG_RELIABLE = 0.5
RETRY_MODELS = ("", "lite", "full", "heavy")
RETRY_CROPS = ("", "wide_crop", "full_frame")


class Concern(IntFlag):
    LOW_VISIBILITY = 1
    OUTSIDE_MASK = 2
    ABRUPT_MOTION = 4
    CLIPPED = 8
    MASK_UNRELIABLE = 16
    INSUFFICIENT_EVIDENCE = 32
    CANDIDATE_DISAGREEMENT = 64
    DANCER_LOST = 128
    IDENTITY_UNCERTAIN = 256


def empty_evidence(n: int) -> dict[str, np.ndarray]:
    return {
        "leg_retry_attempted": np.zeros(n, bool),
        "leg_retry_reasons": np.zeros((n, 4), np.uint16),
        "leg_retry_recovered": np.zeros((n, 4), bool),
        "leg_retry_uncertain": np.zeros((n, 4), bool),
        "leg_retry_model": np.zeros(n, np.uint8),
        "leg_retry_crop": np.zeros(n, np.uint8),
        "leg_retry_box": np.zeros((n, 4), np.int32),
    }


def unavailable(evidence: dict[str, np.ndarray]) -> np.ndarray:
    uncertain = evidence["leg_retry_uncertain"]
    blocked = np.zeros((len(uncertain), NUM_JOINTS), bool)
    blocked[:, [J(name) for name in LEG_NAMES]] = uncertain
    # A foot event uses heel and toe. Invalidate them when the same ankle remains unresolved.
    for side, i in (("left", 2), ("right", 3)):
        blocked[:, [J(f"{side}_heel"), J(f"{side}_toe")]] = uncertain[:, i, None]
    return blocked


def _on_screen(points: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return ((points >= 2) & (points <= np.asarray(size) - 3)).all(axis=-1)


def _mask_distance(sample: MaskSample, xy: np.ndarray, distances: np.ndarray) -> np.ndarray:
    inside = np.isfinite(xy).all(axis=-1)
    result = np.full(len(xy), np.inf)
    coords = np.floor(xy[inside] / MASK_DOWNSCALE).astype(int)
    h, w = sample.mask.shape
    valid = ((coords >= 0) & (coords < (w, h))).all(axis=1)
    x, y = coords[valid].T
    result[np.flatnonzero(inside)[valid]] = distances[y, x] * MASK_DOWNSCALE
    return result


@dataclass
class Retry:
    pose: MPPose
    model: str
    crop: str
    box: tuple[int, int, int, int]


class LegReview:
    """Immutable evidence from the initial pass. Recovered joints never become temporal anchors."""

    def __init__(
        self, image: np.ndarray, present: np.ndarray, times: np.ndarray, width: int, height: int,
        guide: GuideResult | None, boxes: list[np.ndarray | None] | None,
    ) -> None:
        self.size = (width, height)
        self.evidence = empty_evidence(len(times))
        self.reasons = self.evidence["leg_retry_reasons"]
        self.mask_ok = np.array([box is not None for box in boxes], bool) if boxes is not None else np.zeros(len(times), bool)
        self.masks: dict[int, MaskSample] = {}
        self.image = image.copy()
        legs = self.image[:, LEG_LANDMARKS]
        core = self.image[:, TORSO_LANDMARKS]
        self.hips = core[:, 2:, :2].mean(axis=1)
        self.scale = np.linalg.norm(core[:, :2, :2].mean(axis=1) - self.hips, axis=1)
        core_good = present & (core[..., 3] >= 0.5).all(axis=1) & _on_screen(core[..., :2], self.size).all(axis=1)
        core_good &= np.isfinite(self.scale) & (self.scale > 8)
        local = (legs[..., :2] - self.hips[:, None]) / np.maximum(self.scale[:, None, None], 1)
        self.expected = np.full_like(local, np.nan)
        self.spread = np.full(local.shape[:2], np.nan)
        self.reasons[present[:, None] & ~(legs[..., 3] >= LEG_RELIABLE)] |= int(Concern.LOW_VISIBILITY)
        clipped = np.isfinite(legs[..., :2]).all(axis=2) & ~_on_screen(legs[..., :2], self.size)
        self.reasons[present[:, None] & clipped] |= int(Concern.CLIPPED)

        if guide is not None:
            for k, sample in guide.samples.items():
                if not core_good[k]:
                    self.mask_ok[k] = False
                    continue
                if sample is None or sample.flag is not None or sample.score < 1 or not sample.mask.any():
                    self.mask_ok[k] = False
                    continue
                distances = cv2.distanceTransform((~sample.mask).astype(np.uint8), cv2.DIST_L2, 5)
                if not self._core_matches(k, core[k], sample, distances):
                    self.mask_ok[k] = False
                    continue
                tol = max(12, 0.30 * self.scale[k])
                outside = _mask_distance(sample, legs[k, :, :2], distances) > tol
                self.reasons[k, outside & (legs[k, :, 3] < 0.75)] |= int(Concern.OUTSIDE_MASK)
                self.masks[k] = sample
            # A sample that disagrees with the tracked torso breaks temporal mask support too.
            keys = sorted(guide.samples)
            for a, b in zip(keys, keys[1:], strict=False):
                if not self.mask_ok[a] or not self.mask_ok[b]:
                    self.mask_ok[a + 1:b] = False

        anchors = (legs[..., 3] >= 0.70) & core_good[:, None] & (self.reasons == 0)
        for j in range(4):
            self._neighbors(times, local, anchors[:, j], j)
            distance = np.linalg.norm(local[:, j] - self.expected[:, j], axis=1)
            # A fast sustained move can carry the limb far. Flag an isolated excursion between
            # nearby poses only when the endpoints themselves agree.
            abrupt = (distance > 0.45 + self.spread[:, j]) & (self.spread[:, j] < 0.45)
            self.reasons[abrupt & core_good, j] |= int(Concern.ABRUPT_MOTION)
        # Retry evidence is stricter than the spike check. Nearby flagged joints and unreliable
        # guide spans cannot corroborate a replacement, even when they reveal an isolated jump.
        for j in range(4):
            self._neighbors(times, local, anchors[:, j] & self.mask_ok & (self.reasons[:, j] == 0), j)

    def _neighbors(self, times: np.ndarray, local: np.ndarray, reliable: np.ndarray, j: int) -> None:
        self.expected[:, j] = np.nan
        self.spread[:, j] = np.nan
        indices = np.flatnonzero(reliable)
        if len(indices) < 2:
            return
        targets = np.arange(1, len(times) - 1)
        prev = np.searchsorted(indices, targets) - 1
        nxt = np.searchsorted(indices, targets, side="right")
        bounded = (prev >= 0) & (nxt < len(indices))
        targets = targets[bounded]
        left, right = indices[prev[bounded]], indices[nxt[bounded]]
        close = (times[targets] - times[left] <= 0.125) & (times[right] - times[targets] <= 0.125)
        k, a, b = targets[close], left[close], right[close]
        alpha = (times[k] - times[a]) / (times[b] - times[a])
        self.expected[k, j] = local[a, j] + alpha[:, None] * (local[b, j] - local[a, j])
        self.spread[k, j] = np.linalg.norm(local[b, j] - local[a, j], axis=1)

    def _core_matches(self, k: int, core: np.ndarray, sample: MaskSample, distances: np.ndarray) -> bool:
        near = _mask_distance(sample, core[:, :2], distances) <= max(10, 0.18 * self.scale[k])
        return bool(((core[:, 3] >= 0.5) & near).sum() >= 3)

    def record_source(self, k: int, retry: Retry) -> None:
        self.evidence["leg_retry_model"][k] = RETRY_MODELS.index(retry.model)
        self.evidence["leg_retry_crop"][k] = RETRY_CROPS.index(retry.crop)
        self.evidence["leg_retry_box"][k] = retry.box

    def prepare(self, k: int) -> bool:
        """Keep a flagged joint unavailable when there is no sound mask track at that frame."""
        flagged = self.reasons[k] != 0
        if not self.mask_ok[k]:
            self.reasons[k, flagged] |= int(Concern.MASK_UNRELIABLE)
            self.evidence["leg_retry_uncertain"][k] = flagged
            return False
        if (flagged & ((self.reasons[k] & int(Concern.CLIPPED)) == 0)).any():
            return True
        self.evidence["leg_retry_uncertain"][k] = flagged
        return False

    def _continuity(self, k: int, relative: np.ndarray, side_supported: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        expected = self.expected[k]
        opposite = np.array([1, 0, 3, 2])
        error = np.linalg.norm(relative - expected, axis=1)
        other_error = np.linalg.norm(relative - expected[opposite], axis=1)
        separation = np.linalg.norm(expected - expected[opposite], axis=1)
        # At a crossing two near-identical predictions leave the anatomical side ambiguous.
        usable = np.isfinite(other_error) & (other_error + 0.13 >= error)
        usable &= (separation >= 0.14) | side_supported[opposite]
        usable &= error <= 0.33 + 0.32 * np.minimum(self.spread[k], 0.5)
        return usable, error

    def record_body(self, k: int, retry: Retry) -> None:
        """A re-acquired torso can be usable even when some of its legs are still hidden."""
        self.record_source(k, retry)
        image = retry.pose.image
        core = image[list(TORSO_LANDMARKS), :2]
        hips = core[2:].mean(axis=0)
        scale = np.linalg.norm(core[:2].mean(axis=0) - hips)
        legs = image[list(LEG_LANDMARKS)]
        on_screen = _on_screen(legs[:, :2], self.size)
        visible = legs[:, 3] >= 0.6
        continuous, _ = self._continuity(k, (legs[:, :2] - hips) / max(float(scale), 1), np.zeros(4, bool))
        seen = on_screen & visible & continuous & (scale > 8)
        for side, hip in ((0, 23), (1, 24)):
            knee, ankle = side, side + 2
            thigh, shin = (np.linalg.norm(legs[knee, :2] - image[hip, :2]),
                           np.linalg.norm(legs[ankle, :2] - legs[knee, :2]))
            seen[knee] &= 0.15 * scale <= thigh <= 1.5 * scale
            seen[ankle] &= seen[knee] and 0.12 * scale <= shin <= 1.5 * scale
        self.evidence["leg_retry_recovered"][k] = seen
        self.evidence["leg_retry_uncertain"][k] = ~seen
        self.reasons[k, ~on_screen] |= int(Concern.CLIPPED)
        self.reasons[k, ~visible] |= int(Concern.LOW_VISIBILITY)
        self.reasons[k, ~seen] |= int(Concern.INSUFFICIENT_EVIDENCE)

    def assess(self, k: int, retry: Retry) -> np.ndarray:
        """Score actual predictions only, with separate geometry, mask and continuity gates."""
        own = self.image[k]
        pose = retry.pose.image
        scale = self.scale[k]
        flags = self.reasons[k]
        scores = np.zeros(4)
        if not np.isfinite(scale) or scale <= 8:
            return scores
        core = pose[list(TORSO_LANDMARKS)]
        old_core = own[list(TORSO_LANDMARKS)]
        torso_error = np.linalg.norm(core[:, :2] - old_core[:, :2], axis=1) / scale
        if not (core[:, 3] >= 0.5).all() or not (old_core[:, 3] >= 0.5).all():
            return scores
        if not (torso_error.max() <= 0.35 and torso_error.mean() <= 0.20):
            return scores
        sample = self.masks.get(k)
        tolerance = max(12, 0.30 * scale)
        distances = cv2.distanceTransform((~sample.mask).astype(np.uint8), cv2.DIST_L2, 5) if sample is not None else None
        if sample is not None and not self._core_matches(k, core, sample, distances):
            return scores

        legs = pose[list(LEG_LANDMARKS)]
        initial = own[list(LEG_LANDMARKS)]
        xy = legs[:, :2]
        near = np.ones(4, bool) if sample is None else _mask_distance(sample, xy, distances) <= tolerance
        usable = _on_screen(xy, self.size) & near & (legs[:, 3] >= 0.6)
        expected = self.expected[k]
        rel = (xy - self.hips[k]) / scale
        old_rel = (initial[:, :2] - self.hips[k]) / scale
        prior_error = np.linalg.norm(old_rel - expected, axis=1)
        continuous, error = self._continuity(k, rel, (flags == 0) & (initial[:, 3] >= 0.70))
        usable &= continuous
        usable &= (flags != 0) & ((flags & int(Concern.CLIPPED)) == 0)
        merged = np.where(usable[:, None], xy, initial[:, :2])
        for side, hip in ((0, 23), (1, 24)):
            knee, ankle = side, side + 2
            thigh = np.linalg.norm(merged[knee] - own[hip, :2]) / scale
            shin = np.linalg.norm(merged[ankle] - merged[knee]) / scale
            if not (0.15 <= thigh <= 1.5):
                usable[knee] = False
            # A contiguous chain may foreshorten in the image, but it must join the reliable
            # neighbouring joint without implausible stretching or collapse.
            if (usable[knee] or flags[knee] == 0) and (usable[ankle] or flags[ankle] == 0):
                if not (0.12 <= shin <= 1.5):
                    usable[[knee, ankle]] = False
            elif usable[ankle]:
                usable[ankle] = False
        support = 0.10 if sample is not None else 0.0
        score = 0.64 * legs[:, 3] + 0.26 * (1 - np.minimum(error, 1)) + support
        initial_score = 0.64 * np.nan_to_num(initial[:, 3]) + 0.26 * (1 - np.minimum(np.nan_to_num(prior_error, nan=1), 1))
        if sample is not None:
            initial_score += support * (_mask_distance(sample, initial[:, :2], distances) <= tolerance)
        return np.where(usable & (score >= initial_score + 0.065), score, 0.0)

    def accept(self, k: int, image: np.ndarray, candidates: list[tuple[Retry, np.ndarray]]) -> bool:
        flags = self.reasons[k]
        disagree = np.zeros(4, bool)
        for i, (a, a_score) in enumerate(candidates):
            for b, b_score in candidates[i + 1:]:
                delta = np.linalg.norm(a.pose.image[list(LEG_LANDMARKS), :2] - b.pose.image[list(LEG_LANDMARKS), :2], axis=1)
                disagree |= (a_score > 0) & (b_score > 0) & (delta > 0.30 * self.scale[k])
        flags[disagree] |= int(Concern.CANDIDATE_DISAGREEMENT)
        recovered = self.evidence["leg_retry_recovered"][k]
        if candidates:
            retry, score = max(candidates, key=lambda item: float(item[1][~disagree].sum()))
            recovered[:] = (score > 0) & ~disagree
            # Re-evaluate an ankle if its proposed knee was disputed. Its chain is unsupported.
            for side in (0, 1):
                if flags[side] and not recovered[side]:
                    recovered[side + 2] = False
            if recovered.any():
                image[np.asarray(LEG_LANDMARKS)[recovered]] = retry.pose.image[np.asarray(LEG_LANDMARKS)[recovered]]
                self.record_source(k, retry)
        missed = (flags != 0) & ~recovered
        flags[missed & ~disagree] |= int(Concern.INSUFFICIENT_EVIDENCE)
        self.evidence["leg_retry_uncertain"][k] = missed
        return bool(recovered.any())
