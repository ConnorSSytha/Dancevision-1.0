"""Candidate events and form measurements on each clip's observed working-video frames."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks

from app.analysis.beats import beat_grid
from app.analysis.features2d import view_class
from app.analysis.signal import remove_spikes, sequence_scale
from app.schemas.comparison import (
    ComparisonResult,
    MotionCount,
    MotionCoverage,
    MotionDifference,
    MotionEvent,
    MotionEventPair,
    MotionEvents,
    MotionFrame,
    MotionMeasurement,
    MotionPath,
    MotionPathPair,
    MotionPathPoint,
    MotionSupport,
    MotionUnavailable,
    MotionUnit,
    PracticeData,
)
from app.vision.pose.sequence import FRAME_AMBIGUOUS, FRAME_LOST, FRAME_NOT_PROCESSED, PoseSequence
from app.vision.pose.skeleton import J

MAX_SAMPLE_GAP_S = 0.12
MIN_JOINT_CONFIDENCE = 0.55
MIN_PLANT_S = 0.12
MAX_PAIR_ERROR_S = 0.35
MIN_PAIR_MARGIN_S = 0.10
HIPS = [J("left_hip"), J("right_hip")]
SHOULDERS = [J("left_shoulder"), J("right_shoulder")]
SIDE_SWAP = {"left": "right", "right": "left"}


def _runs(times: np.ndarray, valid: np.ndarray) -> list[np.ndarray]:
    indices = np.flatnonzero(valid)
    breaks = (np.diff(indices) > 1) | (np.diff(times[indices]) > MAX_SAMPLE_GAP_S)
    return [r for r in np.split(indices, np.flatnonzero(breaks) + 1) if len(r) >= 3]


def _angle(joints: np.ndarray) -> np.ndarray:
    a, b = joints[:, 0] - joints[:, 1], joints[:, 2] - joints[:, 1]
    cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    valid = (np.linalg.norm(a, axis=1) > 1) & (np.linalg.norm(b, axis=1) > 1)
    return np.where(valid, np.degrees(np.arctan2(np.abs(cross), (a * b).sum(axis=1))), np.nan)


@dataclass
class Samples:
    seq: PoseSequence
    in_clip: np.ndarray
    good: np.ndarray
    identity_uncertain: np.ndarray
    clipped: np.ndarray
    scale: float | None

    @classmethod
    def from_sequence(cls, seq: PoseSequence, start: float, end: float) -> Samples:
        points = seq.kp2d
        in_clip = (seq.timestamps >= start - 1e-6) & (seq.timestamps <= end + 1e-6)
        status = seq.frame_status
        identity = np.zeros(seq.n_frames, bool) if status is None else status == FRAME_AMBIGUOUS
        tracked = seq.detected & ~identity
        if status is not None:
            tracked &= ~np.isin(status, [FRAME_LOST, FRAME_NOT_PROCESSED])
        # Only report clipping when an observed landmark reaches the working-video boundary.
        clipped = (points <= 1).any(axis=-1) | (points >= np.asarray(seq.image_size) - 2).any(axis=-1)
        good = tracked[:, None] & ~clipped & np.isfinite(points).all(axis=-1) & (seq.conf2d >= MIN_JOINT_CONFIDENCE)
        scale = sequence_scale(points, good & in_clip[:, None])
        if scale is not None and scale > 1:
            unspiked, _ = remove_spikes(np.where((good & in_clip[:, None])[..., None], points, np.nan), scale)
            good &= np.isfinite(unspiked).all(axis=-1)
        return cls(seq, in_clip, good, identity, clipped, scale if scale is not None and scale > 1 else None)

    @property
    def times(self) -> np.ndarray:
        return self.seq.timestamps

    def reason(self, indices: np.ndarray, joints: list[int]) -> MotionUnavailable:
        if self.identity_uncertain[indices].any():
            return "uncertain_dancer_identity"
        if self.clipped[np.ix_(indices, joints)].any():
            return "clipped_joints"
        return "unreliable_joints"

    def support(self, indices: np.ndarray) -> MotionSupport:
        lo, hi = indices[0], indices[-1]
        return MotionSupport(first_frame=int(self.seq.frame_indices[lo]), last_frame=int(self.seq.frame_indices[hi]),
                             first_time_s=float(self.times[lo]), last_time_s=float(self.times[hi]), samples=len(indices))

    def coverage(self, joints: list[int], valid: np.ndarray, *, needs_scale: bool = False) -> MotionCoverage:
        missing: dict[MotionUnavailable, int] = defaultdict(int)
        bad = self.in_clip & ~valid
        identity = bad & self.identity_uncertain
        clipped = bad & ~identity & self.clipped[:, joints].any(axis=1)
        for reason, mask in (("uncertain_dancer_identity", identity), ("clipped_joints", clipped),
                             ("unreliable_joints", bad & ~identity & ~clipped)):
            if mask.any():
                missing[reason] = int(mask.sum())
        measurable = int((valid & self.in_clip).sum())
        if needs_scale and self.scale is None and measurable:
            missing["insufficient_support"] = measurable
            measurable = 0
        return MotionCoverage(total_samples=int(self.in_clip.sum()), measurable_samples=measurable,
                              unavailable_samples=missing)

    def measurement(
        self, unit: MotionUnit, frame: MotionFrame, value: float | None = None,
        indices: np.ndarray | None = None, *, reason: MotionUnavailable | None = None,
    ) -> MotionMeasurement:
        return MotionMeasurement(value=round(float(value), 5) if value is not None else None, unit=unit,
                                 coordinate_frame=frame, unavailable_reason=reason,
                                 support=self.support(indices) if indices is not None and len(indices) else None)

    def event(
        self, kind: str, side: str, index: int, support: np.ndarray, *,
        measurements: dict[str, MotionMeasurement], primary: str = "event_time", precise: bool = True,
    ) -> MotionEvent:
        time = float(self.times[index])
        evidence = self.support(support)
        reason = None if precise else "indeterminate_peak"
        measurements["event_time"] = self.measurement("s", "working_video_time", time if precise else None, support,
                                                      reason=reason)
        measurement = measurements[primary]
        meta = self.seq.meta
        model = str(meta.get("model") or self.seq.source_2d)
        version = meta.get("pipeline_version")
        if version is not None:
            model += f" (pose pipeline {version})"
        if (meta.get("recovery") or {}).get("heavy_recovered") and meta.get("variant") != "heavy":
            model += " with Heavy recovery in this analysis"
        view = None
        if self.good[index, HIPS + SHOULDERS].all():
            p = self.seq.kp2d[index]
            trunk = np.linalg.norm(p[SHOULDERS].mean(axis=0) - p[HIPS].mean(axis=0))
            if trunk > 1:
                view = round(float(np.linalg.norm(p[SHOULDERS[0]] - p[SHOULDERS[1]]) / trunk), 5)
        return MotionEvent(kind=kind, side=side, time_s=time, frame=int(self.seq.frame_indices[index]),
                           support_start_s=evidence.first_time_s, support_end_s=evidence.last_time_s, support=evidence,
                           model_version=model,
                           view_ratio=view,
                           validity="candidate" if precise else "indeterminate_time", unavailable_reason=reason,
                           coordinate_frame=measurement.coordinate_frame,
                           value=measurement.value, unit=measurement.unit, measurements=measurements)


def _extensions(samples: Samples, side: str, arm: list[int], arm_ok: np.ndarray) -> list[MotionEvent]:
    t, points = samples.times, samples.seq.kp2d
    extension = _angle(points[:, arm])
    events = []
    for run in _runs(t, samples.in_clip & arm_ok & np.isfinite(extension)):
        angles = extension[run]
        peaks, props = find_peaks(angles, prominence=12, plateau_size=True)
        for k, peak in enumerate(peaks):
            i = run[peak]
            left, right = props["left_edges"][k], props["right_edges"][k]
            # Near-peak frames are measured directly. A run ending inside the hold censors its duration.
            inside = angles >= angles[peak] - 5
            start = np.flatnonzero(~inside[:peak])
            end = np.flatnonzero(~inside[peak + 1 :])
            hold = run[start[-1] + 1 if len(start) else 0 : peak + 1 + end[0] if len(end) else len(run)]
            reason = None
            if not len(start) or not len(end):
                neighbors = np.array([hold[0] - 1, hold[-1] + 1])
                neighbors = neighbors[(neighbors >= 0) & (neighbors < len(t))]
                bad = neighbors[samples.in_clip[neighbors] & ~arm_ok[neighbors]]
                reason = samples.reason(bad, arm) if len(bad) else "insufficient_support"
            reach = np.linalg.norm(points[i, arm[-1]] - points[i, arm[0]])
            values = {
                "elbow_angle": samples.measurement("deg", "image_plane", angles[peak], np.array([i])),
                "reach": samples.measurement("torso_lengths", "body_relative_2d",
                                             reach / samples.scale if samples.scale else None, np.array([i]),
                                             reason=None if samples.scale else "insufficient_support"),
                "hold_duration": samples.measurement("s", "working_video_time",
                                                     t[hold[-1]] - t[hold[0]] if reason is None else None,
                                                     hold, reason=reason),
            }
            support = run[props["left_bases"][k] : props["right_bases"][k] + 1]
            events.append(samples.event("peak_elbow_extension", side, i, support, measurements=values,
                                        primary="elbow_angle", precise=bool(t[run[right]] - t[run[left]] <= 0.15)))
    return events


def _landing(
    samples: Samples, side: str, stance: np.ndarray, foot: np.ndarray, plant: MotionEvent,
    foot_joints: list[int],
) -> MotionEvent | None:
    t, points = samples.times, samples.seq.kp2d
    scale = samples.scale
    assert scale is not None
    hip_ok = samples.good[stance][:, HIPS].all(axis=1)
    gaps = np.flatnonzero(~hip_ok)
    support = stance[:gaps[0]] if len(gaps) else stance
    reason = samples.reason(stance[gaps[:1]], HIPS) if len(gaps) else "insufficient_support"
    if not len(gaps) and stance[-1] + 1 < len(t) and t[stance[-1] + 1] - t[stance[0]] <= 0.5:
        next_frame = stance[-1] + 1
        if samples.in_clip[next_frame] and not samples.good[next_frame, foot_joints].all():
            reason = samples.reason(np.array([next_frame]), foot_joints)
    pelvis_y = points[support][:, HIPS, 1].mean(axis=1)
    drop = (pelvis_y - pelvis_y[0]) / scale if len(support) else np.array([])
    peaks, _ = find_peaks(drop, prominence=0.04)
    peak = peaks[np.argmax(drop[peaks])] if len(peaks) else None
    if peak is None or drop[peak] < 0.08:
        if reason == "insufficient_support" and t[stance[-1]] - t[stance[0]] >= 0.25:
            reason = "no_clear_low_point"
        plant.measurements["pelvis_drop"] = samples.measurement("torso_lengths", "image_plane", reason=reason,
                                                                indices=support)
        return None

    i = support[peak]
    straight_support = support[peak:]
    knee = [J(f"{side}_{part}") for part in ("hip", "knee", "ankle")]
    knee_ok = samples.good[straight_support][:, knee].all(axis=1)
    knee_gaps = np.flatnonzero(~knee_ok)
    if len(knee_gaps):
        straight = straight_support[:knee_gaps[0]]
        straight_reason = samples.reason(straight_support[knee_gaps[:1]], knee)
    else:
        straight = straight_support
        straight_reason = "no_clear_straightening" if len(straight) >= 4 else "insufficient_support"
    onset = None
    if len(straight) >= 3:
        extension = _angle(points[straight][:, knee])
        y = points[straight][:, HIPS, 1].mean(axis=1)
        for a in range(len(straight) - 2):
            b = int(np.searchsorted(t[straight], t[straight[a]] + 0.075 - 1e-6))
            if b >= len(straight):
                break
            # Use the first sustained rise with a visible opening of the planted leg's knee.
            if (extension[b] - extension[a] >= 6 and (np.diff(extension[a:b + 1]) >= -2).all()
                    and y[a] - y[b] >= 0.03 * scale):
                onset = float(t[straight[a]])
                straight = straight[a:b + 1]
                straight_reason = None
                break
    values = {
        "pelvis_drop": samples.measurement("torso_lengths", "image_plane", drop[peak], support),
        "pelvis_height_above_foot": samples.measurement("torso_lengths", "image_plane",
                                                        foot[i, 1] - pelvis_y[peak] / scale, np.array([i])),
        "straightening_time": samples.measurement("s", "working_video_time", onset, straight, reason=straight_reason),
        "straightening_delay": samples.measurement("s", "working_video_time", onset - plant.time_s if onset is not None
                                                   else None, straight, reason=straight_reason),
    }
    return samples.event("landing_low_point", side, i, support, measurements=values, primary="pelvis_drop")


def _plants(
    samples: Samples, side: str, foot_joints: list[int], foot_ok: np.ndarray,
) -> list[tuple[MotionEvent, MotionEvent | None]]:
    if samples.scale is None:
        return []
    times = samples.times
    foot = samples.seq.kp2d[:, foot_joints].mean(axis=1) / samples.scale
    events = []
    for run in _runs(times, samples.in_clip & foot_ok):
        t = times[run]
        velocity = np.diff(foot[run], axis=0) / np.diff(t)[:, None]
        still = np.linalg.norm(velocity, axis=1) <= 0.35
        starts = np.flatnonzero(still[1:] & (velocity[:-1, 1] >= 0.7)) + 1
        for contact in starts:
            j = int(np.searchsorted(t, t[contact] + MIN_PLANT_S - 1e-6))
            if j >= len(t) or not still[contact:j].all():
                continue
            stop = j + 1
            while stop < len(t) and still[stop - 1] and t[stop] - t[contact] <= 0.5:
                stop += 1
            plant = samples.event("possible_foot_plant", side, run[contact], run[contact - 1 : j + 1], measurements={})
            low = _landing(samples, side, run[contact:stop], foot, plant, foot_joints)
            events.append((plant, low))
    return events


def _paths(samples: Samples, events: list[MotionEvent]) -> list[MotionPath]:
    previous: dict[tuple[str, str], int] = {}
    paths = []
    for end, event in enumerate(events):
        if event.kind == "landing_low_point":
            continue
        key = (event.kind, event.side)
        start = previous.get(key)
        previous[key] = end
        if start is None:
            continue
        hand = event.kind == "peak_elbow_extension"
        limb = [J(f"{event.side}_{part}") for part in (("wrist",) if hand else ("heel", "toe"))]
        lo, hi = np.searchsorted(samples.times, [events[start].time_s, event.time_s])
        indices = np.arange(lo, hi + 1)
        joints = HIPS + SHOULDERS + limb
        valid = samples.good[np.ix_(indices, joints)].all(axis=1)
        points = []
        length = displacement = None
        reason = None
        if not valid.all():
            reason = samples.reason(indices[~valid], joints)
        elif (len(indices) < 3 or samples.scale is None or (np.diff(samples.times[indices]) > MAX_SAMPLE_GAP_S).any()):
            reason = "insufficient_support"
        elif event.validity != "candidate" or events[start].validity != "candidate":
            reason = "indeterminate_peak"
        else:
            p = samples.seq.kp2d[indices]
            pelvis = p[:, HIPS].mean(axis=1)
            up = p[:, SHOULDERS].mean(axis=1) - pelvis
            norm = np.linalg.norm(up, axis=1)
            if (norm <= 1).any():
                reason = "insufficient_support"
            else:
                up /= norm[:, None]
                right = np.stack([-up[:, 1], up[:, 0]], axis=1)
                offset = (p[:, limb].mean(axis=1) - pelvis) / samples.scale
                coords = np.stack([(offset * right).sum(axis=1), (offset * up).sum(axis=1)], axis=1)
                length = np.linalg.norm(np.diff(coords, axis=0), axis=1).sum()
                displacement = np.linalg.norm(coords[-1] - coords[0])
                points = [MotionPathPoint(frame=int(samples.seq.frame_indices[i]), time_s=float(samples.times[i]),
                                          lateral=round(float(x), 5), up=round(float(y), 5))
                          for i, (x, y) in zip(indices, coords, strict=True)]
        evidence = indices if reason is None else None
        paths.append(MotionPath(start_index=start, end_index=end, joint="wrist" if hand else "foot_midpoint",
                                points=points, length=samples.measurement("torso_lengths", "body_relative_2d",
                                                                         length, evidence, reason=reason),
                                net_displacement=samples.measurement("torso_lengths", "body_relative_2d",
                                                                     displacement, evidence, reason=reason)))
    return paths


def extract_events(
    seq: PoseSequence, start: float, end: float,
) -> tuple[list[MotionEvent], list[MotionPath], dict[str, MotionCoverage]]:
    samples = Samples.from_sequence(seq, start, end)
    candidates: list[tuple[MotionEvent, MotionEvent | None]] = []
    coverage = {}
    for side in ("left", "right"):
        arm = [J(f"{side}_{part}") for part in ("shoulder", "elbow", "wrist")]
        foot = [J(f"{side}_{part}") for part in ("heel", "toe")]
        arm_ok = samples.good[:, arm].all(axis=1) & np.isfinite(_angle(seq.kp2d[:, arm]))
        foot_ok = samples.good[:, foot].all(axis=1)
        coverage[f"{side}_arm"] = samples.coverage(arm, arm_ok)
        coverage[f"{side}_foot"] = samples.coverage(foot, foot_ok, needs_scale=True)
        coverage[f"{side}_landing"] = samples.coverage(foot + HIPS, foot_ok & samples.good[:, HIPS].all(axis=1),
                                                        needs_scale=True)
        candidates.extend((event, None) for event in _extensions(samples, side, arm, arm_ok))
        candidates.extend(_plants(samples, side, foot, foot_ok))

    events = sorted((event for parent, low in candidates for event in (parent, low) if event is not None),
                    key=lambda event: event.time_s)
    indices = {id(event): i for i, event in enumerate(events)}
    for plant, low in candidates:
        if low is not None:
            low.anchor_index = indices[id(plant)]
    return events, _paths(samples, events), coverage


def _difference(a: MotionMeasurement, b: MotionMeasurement, comparable_views: bool) -> MotionDifference:
    reason = a.unavailable_reason or b.unavailable_reason
    if reason is None and (a.value is None or b.value is None):
        reason = "insufficient_support"
    if reason is None and a.coordinate_frame != "working_video_time" and not comparable_views:
        reason = "incomparable_views"
    delta = round(b.value - a.value, 5) if reason is None and a.value is not None and b.value is not None else None
    return MotionDifference(delta=delta, unit=a.unit, coordinate_frame=a.coordinate_frame, unavailable_reason=reason)


def _comparable_views(a: MotionEvent, b: MotionEvent) -> bool:
    x, y = a.view_ratio, b.view_ratio
    return x is not None and y is not None and view_class(x) == view_class(y) and abs(x - y) <= 0.25


def _map_time(
    time: float, source: np.ndarray, target: np.ndarray, valid: np.ndarray,
) -> float | None:
    """Interpolate the clock mapping only. Refuse an ambiguous inverse (DTW plateau)."""
    if not len(source) or not source[0] <= time <= source[-1]:
        return None
    hi = int(np.searchsorted(source, time))
    if source[hi] == time:
        if hi + 1 < len(source) and source[hi + 1] == time:
            return None
        return float(target[hi]) if valid[hi] else None
    if not (valid[hi - 1] and valid[hi]) or (hi >= 2 and source[hi - 2] == source[hi - 1]):
        return None
    if hi + 1 < len(source) and source[hi + 1] == source[hi]:
        return None
    return float(np.interp(time, source[hi - 1 : hi + 1], target[hi - 1 : hi + 1]))


def _timing_difference(
    a: MotionMeasurement, b: MotionMeasurement, ref_times: np.ndarray, mapped: np.ndarray,
    valid: np.ndarray, clock_reason: MotionUnavailable | None,
) -> MotionDifference:
    reason = clock_reason or a.unavailable_reason or b.unavailable_reason
    delta = None
    if reason is None and a.value is not None and b.value is not None:
        expected = _map_time(a.value, ref_times, mapped, valid)
        if expected is not None:
            delta = round(b.value - expected, 5)
    return MotionDifference(delta=delta, unit="s", coordinate_frame="working_video_time",
                            unavailable_reason=reason or ("insufficient_support" if delta is None else None))


def _path_difference(
    a: MotionPath, b: MotionPath, i: int, j: int, mirrored: bool, comparable_views: bool,
) -> MotionPathPair:
    length = _difference(a.length, b.length, comparable_views)
    displacement = _difference(a.net_displacement, b.net_displacement, comparable_views)
    error = MotionMeasurement(unit="torso_lengths", coordinate_frame="body_relative_2d",
                              unavailable_reason=length.unavailable_reason)
    if length.unavailable_reason is None:
        def points(path: MotionPath, sign: int) -> np.ndarray:
            t = np.array([p.time_s for p in path.points])
            phase = (t - t[0]) / (t[-1] - t[0])
            common = np.linspace(0, 1, min(len(a.points), len(b.points), 25))
            # Nearest observed frame for each phase, so no interpolated landmarks are scored.
            nearest = np.abs(common[:, None] - phase).argmin(axis=1)
            coords = np.array([(sign * p.lateral, p.up) for p in path.points])[nearest]
            return coords - coords[0]

        delta = points(b, -1 if mirrored else 1) - points(a, 1)
        error.value = round(float(np.sqrt(np.mean((delta ** 2).sum(axis=1)))), 5)
    return MotionPathPair(reference_index=i, performance_index=j, length=length,
                          net_displacement=displacement, shape_error=error)


def label_and_pair(result: ComparisonResult, practice: PracticeData) -> MotionEvents | None:
    """Project saved observations onto the current reference counts without reading poses or video."""
    saved = result.motion_events
    if saved is None or saved.version < 2:
        return saved
    a, timing = result.alignment, result.summary.timing
    clock = saved.timing_clock
    clock_reason: MotionUnavailable | None = None
    if timing.needs_confirmation:
        clock_reason = "ambiguous_music_sync"
    elif clock is None:
        clock_reason = "unconfirmed_music_sync"
    motion_times = np.asarray(a.ref_times_s)
    movement = np.asarray(a.perf_times_s)
    motion_valid = (np.asarray(result.series.reliability) >= 0.5 if len(result.series.reliability) == len(motion_times)
                    else np.zeros(len(motion_times), bool))
    for section in a.unreliable_sections:
        motion_valid &= ~((motion_times >= section.start_s - 1e-6) & (motion_times <= section.end_s + 1e-6))
    if clock_reason is None and clock is not None:
        ref_times = np.array([clock.ref_start_s, clock.ref_end_s])
        mapped = np.array([clock.expected_perf_start_s, clock.expected_perf_end_s])
        valid = np.ones(2, bool)
    else:
        ref_times, mapped, valid = motion_times, movement, motion_valid
    grid = beat_grid(practice, a.beats_ref_s, ref_times[0], ref_times[-1])
    beats = np.asarray(grid["beats"]) if grid["source"] != "default" else np.array([])
    mirrored = result.summary.mirror_used

    def labelled(event: MotionEvent, t: float | None) -> MotionEvent:
        if t is None:
            return event.model_copy(update={"label": None, "match_status": "unreliable_mapping"})
        i = int(np.searchsorted(beats, t + 1e-6, side="right")) - 1
        if i < 0 or not ref_times[0] <= t <= ref_times[-1]:
            return event.model_copy(update={"label": None, "match_status": "outside_phrase"})
        label = MotionCount(reference_time_s=round(t, 5), phrase=i // 8 + 1, count=i % 8 + 1)
        return event.model_copy(update={"label": label, "match_status": "unmatched"})

    reference = [labelled(e, e.time_s) for e in saved.reference]
    performance = [labelled(e, _map_time(e.time_s, mapped, ref_times, valid)) for e in saved.performance]
    buckets = defaultdict(list)
    for j, event in enumerate(performance):
        if event.label is not None:
            buckets[(event.kind, event.side, event.label.phrase)].append((j, event))

    pairs = []
    matched = {}
    comparable_views = saved.comparable_views is True
    for kind in ("possible_foot_plant", "landing_low_point", "peak_elbow_extension"):
        choices = defaultdict(list)
        reverse = defaultdict(list)
        for i, ref in enumerate(reference):
            if ref.kind != kind or ref.label is None:
                continue
            expected = _map_time(ref.time_s, ref_times, mapped, valid)
            if expected is None:
                ref.match_status = "unreliable_mapping"
                continue
            moving = _map_time(ref.time_s, motion_times, movement, motion_valid)
            # A reliable movement match helps distinguish adjacent repetitions. The clock still
            # constrains the search and provides the timing baseline.
            association = expected if moving is None or abs(moving - expected) > MAX_PAIR_ERROR_S else moving
            side = SIDE_SWAP[ref.side] if mirrored else ref.side
            for j, perf in buckets[(kind, side, ref.label.phrase)]:
                if kind == "landing_low_point" and (ref.anchor_index not in matched
                                                    or matched[ref.anchor_index] != perf.anchor_index):
                    continue
                error = abs(perf.time_s - association)
                if abs(perf.time_s - expected) <= MAX_PAIR_ERROR_S + 1e-6 and error <= MAX_PAIR_ERROR_S + 1e-6:
                    choices[i].append((error, j, expected))
                    reverse[j].append((error, i))
        for i, candidates in choices.items():
            reference[i].match_status = "ambiguous"
            candidates.sort()
        for j, candidates in reverse.items():
            performance[j].match_status = "ambiguous"
            candidates.sort()
        for i, candidates in choices.items():
            error, j, expected = candidates[0]
            rivals = reverse[j]
            if rivals[0][1] != i or any(group[1][0] - error < MIN_PAIR_MARGIN_S - 1e-6
                                        for group in (candidates, rivals) if len(group) > 1):
                continue
            ref, perf = reference[i], performance[j]
            matched[i] = j
            ref.match_status = perf.match_status = "paired"
            same_view = comparable_views and _comparable_views(ref, perf)
            differences = {}
            for name in sorted(ref.measurements.keys() & perf.measurements.keys()):
                r, p = ref.measurements[name], perf.measurements[name]
                if name in ("event_time", "straightening_time"):
                    diff = _timing_difference(r, p, ref_times, mapped, valid, clock_reason)
                else:
                    diff = _difference(r, p, same_view)
                differences[name] = diff
            event_time = differences["event_time"]
            primary = {"landing_low_point": "pelvis_drop", "peak_elbow_extension": "elbow_angle"}.get(kind)
            pairs.append(MotionEventPair(reference_index=i, performance_index=j,
                                         mapped_performance_time_s=round(expected, 5),
                                         timing_delta_s=event_time.delta,
                                         timing_unavailable_reason=event_time.unavailable_reason,
                                         value_delta=differences[primary].delta if primary else None,
                                         differences=differences))

    path_pairs = []
    paths = {(p.start_index, p.end_index): (j, p) for j, p in enumerate(saved.performance_paths)}
    for i, path in enumerate(saved.reference_paths):
        counterpart = paths.get((matched.get(path.start_index), matched.get(path.end_index)))
        if counterpart is not None:
            j, perf = counterpart
            same_view = (comparable_views
                         and _comparable_views(reference[path.start_index], performance[perf.start_index])
                         and _comparable_views(reference[path.end_index], performance[perf.end_index]))
            path_pairs.append(_path_difference(path, perf, i, j, mirrored, same_view))
    return saved.model_copy(update={
        "reference": reference, "performance": performance, "pairs": sorted(pairs, key=lambda p: p.reference_index),
        "path_pairs": path_pairs, "phrase_source": grid["source"] if len(beats) else None,
        "pairing_unavailable_reason": None if len(beats) else "no_reference_clock",
        "timing_unavailable_reason": clock_reason,
    })
