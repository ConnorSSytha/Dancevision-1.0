"""Event orientation from the opt-in Precision 3D reconstruction."""
from __future__ import annotations

import numpy as np

from app.analysis.compare3d import METRIC, flip_disagreement, metric_series, mirror_motion
from app.schemas.comparison import (
    ComparisonResult,
    MotionDifference,
    MotionEvent,
    MotionEvents,
    MotionMeasurement,
    MotionSupport,
)
from app.schemas.precision3d import EventOrientation, EventOrientationPair, EventRotations
from app.vision.motion3d import F_IDENTITY, Motion3D

TURN_METRICS = ("torso_turn", "pelvis_turn")


def _orientation(events: list[MotionEvent], motion: Motion3D, numeric: set[str]) -> list[EventOrientation]:
    if not events:
        return []
    by_frame = {int(frame): i for i, frame in enumerate(motion.frame_indices)}
    indices = []
    for event in events:
        k = by_frame.get(event.frame, -1)
        if k >= 0 and abs(motion.timestamps[k] - event.time_s) > 1e-3:
            k = -1
        indices.append(k)
    idx = np.array(indices)
    values = metric_series(motion, idx)
    disagreement = flip_disagreement(motion, idx)
    out = []
    for i, (event, k) in enumerate(zip(events, idx, strict=True)):
        support = None
        if k >= 0:
            frame, time = int(motion.frame_indices[k]), float(motion.timestamps[k])
            support = MotionSupport(first_frame=frame, last_frame=frame, first_time_s=time, last_time_s=time, samples=1)
        measures = {}
        evidence = {}
        for name in TURN_METRICS:
            u = None if disagreement is None else disagreement[name][i]
            if u is not None and np.isfinite(u):
                evidence[name] = round(float(u), 4)
            if event.validity != "candidate":
                reason = "indeterminate_peak"
            elif k < 0:
                reason = "no_3d_estimate"
            elif motion.flags[k] & F_IDENTITY:
                reason = "uncertain_dancer_identity"
            elif not np.isfinite(values[name][i]):
                reason = "unreliable_joints"
            elif name not in numeric or name not in evidence or evidence[name] > METRIC[name].threshold / 2:
                reason = "unreliable_depth"
            else:
                reason = None
            measures[name] = MotionMeasurement(
                value=round(float(values[name][i]), 4) if reason is None else None, unit="deg",
                coordinate_frame="estimated_3d_orientation", unavailable_reason=reason, support=support,
            )
        out.append(EventOrientation(event_index=i, flip_disagreement_deg=evidence, **measures))
    return out


def measure_event_rotations(
    result: ComparisonResult, reference: Motion3D, performance: Motion3D, numeric: set[str],
) -> EventRotations | None:
    events = result.motion_events
    if events is None or events.version < 2:
        return None
    return EventRotations(
        comparison_generated_at=result.generated_at,
        reference=_orientation(events.reference, reference, numeric),
        performance=_orientation(events.performance, mirror_motion(performance) if result.summary.mirror_used
                                 else performance, numeric),
    )


def pair_event_rotations(saved: EventRotations, events: MotionEvents) -> EventRotations:
    reference = {o.event_index: o for o in saved.reference}
    performance = {o.event_index: o for o in saved.performance}
    pairs = []
    for pair in events.pairs:
        r, p = reference[pair.reference_index], performance[pair.performance_index]
        differences = {}
        for name in TURN_METRICS:
            a, b = getattr(r, name), getattr(p, name)
            reason = a.unavailable_reason or b.unavailable_reason
            delta = None
            if reason is None and a.value is not None and b.value is not None:
                u = np.hypot(r.flip_disagreement_deg[name], p.flip_disagreement_deg[name])
                if u <= METRIC[name].threshold / 2:
                    delta = round((b.value - a.value + 180) % 360 - 180, 4)
                else:
                    reason = "unreliable_depth"
            differences[name] = MotionDifference(delta=delta, unit="deg", coordinate_frame="estimated_3d_orientation",
                                                 unavailable_reason=reason)
        pairs.append(EventOrientationPair(reference_index=pair.reference_index, performance_index=pair.performance_index,
                                          **differences))
    return saved.model_copy(update={"pairs": pairs})
