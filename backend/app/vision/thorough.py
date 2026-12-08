"""Thorough Analysis (opt-in): every working-video frame, a full-body track box, and a recovery
stage that retries weak spans with a wider crop or the full frame.

Why (trace of the user's portrait clip): in the standard pipeline the track box is the extent of the
landmarks with visibility >= 0.3. Legs hidden by wide trousers fall below that, so the box shrinks to
the upper body; the keep region (box ± 15 % vertically) then greys out the legs, which makes the
next frame's legs even less visible. When the dancer kicks or moves, the shrunken region misses the
body and the frame is lost. The single running colour sample also rejected the same dancer when
the torso's look changed (turns, arms across the body).

Thorough mode
1. Tracking passes — forward from the frame where the dancer was selected, then backward from it —
   on every frame of the normalised working video (also above 30 fps). The track box spans the
   whole estimated skeleton (hidden legs included), the keep region leaves room for the legs, and
   the colour check compares with a small bank of the dancer's looks.
   * IMAGE running mode (default): one independent prediction per frame on a crop around the track.
   * VIDEO running mode (compared, optional): full frames into one MediaPipe session per pass —
     MediaPipe then tracks the previous pose instead of re-detecting. Timestamps must strictly
     increase within a session, so the backward pass gets a fresh session (state reset) with
     timestamps counted backwards from the selected frame, and a session is restarted after the
     dancer was lost for RESET_AFTER_LOST_S (stale tracking state is dropped).
2. Recovery — weak frames (dancer lost or ambiguous, or tracked with unreliable knees/ankles) are
   retried, as the job stage "Recovering weak spans", with a wider unmasked crop around the box
   interpolated from confirmed neighbouring frames, then with the full frame. A candidate is
   accepted only if it supports the selected dancer: it overlaps the interpolated box, has a
   plausible size, no other person competes for the position, its clothing matches the dancer's
   looks, and (for leg retries) its torso coincides with the tracked torso. Otherwise the gap stays
   and is reported as unresolved. Nothing is interpolated or invented.

Mask trackers (``recovery["guide"]``): "sam2" — SAM 2.1 (default when the dancer box exists);
"sam3" — Meta SAM 3 (opt-in, app/vision/sam3_engine.py) with the identity gate
(app/vision/identity_gate.py). A SAM 3 job that cannot run SAM 3 falls back to SAM 2.1 — and then to
MediaPipe tracking — keeping MediaPipe Heavy and the identity gate, and records why.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from app.core.errors import AppError, JobCancelledError
from app.services.frames import FrameReader, FrameSpec
from app.services.jobs import JobContext
from app.vision.identity_gate import (
    DEFAULT_GATE,
    gate_blocks,
    hold_verified_boxes,
    sample_looks,
    verify_identity,
)
from app.vision.leg_recovery import (
    LEG_LANDMARKS,
    LEG_NAMES,
    LEG_RELIABLE,
    TORSO_LANDMARKS,
    Concern,
    LegReview,
    Retry,
)
from app.vision.pose.mediapipe_backend import MediaPipePoseBackend, MPPose, VideoSession
from app.vision.pose.sequence import (
    FRAME_AMBIGUOUS,
    FRAME_LOST,
    FRAME_LOW_CONFIDENCE,
    FRAME_NOT_PROCESSED,
    FRAME_TRACKED,
)
from app.vision.pose.tracking import AMBIGUITY_RATIO, SingleDancerTracker, iou, torso_histogram
from app.vision.sam2_guide import follow_dancer, guide_boxes, joints_in_mask
from app.vision.sam3_engine import follow_dancer_sam3, runtime_record

RECOVERY_VERSION = 2
JOINT_RECOVERY_VERSION = 1  # separate from the tracker-only and standard cache keys
# Stored in the analysis configuration and its cache key (changing them yields new artefacts).
DEFAULT_RECOVERY: dict[str, Any] = {
    "version": RECOVERY_VERSION,
    "running_mode": "IMAGE",
    "box_min_visibility": 0.0,
    "keep_margin_y": 0.3,
    "appearance_bank": 8,
    "reacquire_torso": 0.5,
    "retry": ["wide_crop", "full_frame"],
    "wide_crop_scale": 2.0,
    "max_anchor_gap_s": 1.0,
    "min_iou": 0.3,
    "max_area_ratio": 2.2,
    "max_look_distance": 0.6,
    "leg_retry": True,
    "guide": "tracker",  # "sam2" when SAM 2 is available and the dancer was selected with a box; "sam3" opt-in
    "sam_crop_pad": 0.25,  # padding of the SAM-guided MediaPipe crop (fraction of the mask box)
    "heavy_retry": True,  # last retry with MediaPipe Heavy where its model is available
}

LOW_CORE_VISIBILITY = 0.5
RESET_AFTER_LOST_S = 0.5
BACKWARD_CHUNK = 24
STATUS_CODE = {"tracked": FRAME_TRACKED, "lost": FRAME_LOST, "ambiguous": FRAME_AMBIGUOUS}

RECOVERED_BODY = 1  # the dancer was found again by a retry
RECOVERED_LEGS = 2  # the tracked pose was replaced by a retry with more reliable legs


@dataclass
class ThoroughResult:
    raw_img: np.ndarray
    raw_world: np.ndarray
    status: np.ndarray
    boxes: np.ndarray
    recovered: np.ndarray
    reasons: dict[str, int]
    infer_ms: list[float]
    summary: dict[str, Any] = field(default_factory=dict)
    leg_evidence: dict[str, np.ndarray] = field(default_factory=dict)


def settings_from(cfg: dict | None) -> dict[str, Any]:
    out = dict(DEFAULT_RECOVERY)
    out.update(cfg or {})
    return out


def _leg_reliable(img: np.ndarray) -> int:
    return int(np.sum(img[list(LEG_LANDMARKS), 3] >= LEG_RELIABLE))


def _square(box: np.ndarray, scale: float, w: int, h: int) -> tuple[int, int, int, int]:
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    side = min(max(box[2] - box[0], box[3] - box[1]) * scale, max(w, h))
    x1 = int(round(min(max(cx - side / 2, 0), max(w - side, 0))))
    y1 = int(round(min(max(cy - side / 2, 0), max(h - side, 0))))
    return x1, y1, int(round(min(w, x1 + side))), int(round(min(h, y1 + side)))


def _area(b: np.ndarray) -> float:
    return float(max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]))


class _Tracking:
    """Per-frame arrays shared by the passes and the recovery stage."""

    def __init__(self, T: int) -> None:
        self.raw_img = np.full((T, 33, 5), np.nan, np.float32)
        self.raw_world = np.full((T, 33, 5), np.nan, np.float32)
        self.status = np.full(T, FRAME_NOT_PROCESSED, np.uint8)
        self.boxes = np.full((T, 4), np.nan, np.float32)
        self.recovered = np.zeros(T, np.uint8)
        self.reasons: dict[str, int] = {}
        self.infer_ms: list[float] = []
        self.calls = 0

    def accept(self, k: int, pose: MPPose, box: np.ndarray) -> None:
        self.raw_img[k] = pose.image
        self.raw_world[k] = pose.world if pose.world is not None else np.nan
        self.boxes[k] = box
        self.status[k] = (
            FRAME_LOW_CONFIDENCE if pose.core_visibility() < LOW_CORE_VISIBILITY else FRAME_TRACKED
        )

    def record(self, k: int, decision: Any) -> None:
        if decision.status == "tracked" and decision.pose is not None:
            self.accept(k, decision.pose, decision.box)
        else:
            self.status[k] = STATUS_CODE[decision.status]
            if decision.reason:
                self.reasons[decision.reason] = self.reasons.get(decision.reason, 0) + 1

    def present(self, k: int) -> bool:
        return self.status[k] in (FRAME_TRACKED, FRAME_LOW_CONFIDENCE)


def track_thorough(
    ctx: JobContext,
    backend: MediaPipePoseBackend,
    reader: FrameReader,
    frames: list[FrameSpec],
    selection: dict | None,
    width: int,
    height: int,
    variant: str,
    cfg: dict | None,
    require_complete_read: Any,
    frame_count: int,
) -> ThoroughResult:
    s = settings_from(cfg)
    review_enabled = bool(s.get("joint_recovery_version")) and s.get("guide") in ("sam2", "sam3") and s["running_mode"] == "IMAGE"
    T = len(frames)
    tr = _Tracking(T)
    video_mode = s["running_mode"] == "VIDEO"
    opts = {
        "box_min_visibility": float(s["box_min_visibility"]),
        "keep_margin_y": float(s["keep_margin_y"]),
        "bank_size": int(s["appearance_bank"]),
        "reacquire_torso": float(s["reacquire_torso"]),
    }
    t_start = time.monotonic()
    done = 0
    resets = 0

    def detect(img: np.ndarray, n: int) -> list[MPPose]:
        t0 = time.perf_counter()
        poses = backend.run_with_oom_fallback(
            lambda: backend.detect(img, num_poses=n, variant=variant), variant=variant, on_warning=ctx.warn
        )
        tr.infer_ms.append((time.perf_counter() - t0) * 1000)
        tr.calls += 1
        return poses

    def tick(stage: str, lo: float, hi: float, i: int, n: int, extra: str = "") -> None:
        if i % 3 == 0 or i == n:
            elapsed = time.monotonic() - t_start
            ctx.progress(lo + (hi - lo) * i / max(n, 1), stage, f"frame {i}/{n}{extra} · {elapsed:.0f}s")

    def sam_step(k: int, rgb: np.ndarray, tracker: SingleDancerTracker, gbox: np.ndarray) -> bool:
        """MediaPipe on a padded crop around SAM 2's mask box. The crop keeps all original pixels (no
        masking), so a mask that misses a hand or foot cannot erase it; the mask only decides who is
        the dancer. Returns False when no candidate agrees with the mask."""
        bw, bh = gbox[2] - gbox[0], gbox[3] - gbox[1]
        pad = float(s["sam_crop_pad"])
        x1, y1 = int(max(0, gbox[0] - pad * bw)), int(max(0, gbox[1] - pad * bh))
        x2, y2 = int(min(width, gbox[2] + pad * bw)), int(min(height, gbox[3] + pad * bh))
        if x2 - x1 < 16 or y2 - y1 < 16:
            return False
        cands = [p.shifted(x1, y1) for p in detect(rgb[y1:y2, x1:x2], 2)]
        sample = guide.samples.get(k) if guide is not None else None
        scored = []
        for c in cands:
            tc = c.image[list(TORSO_LANDMARKS), :2].mean(axis=0)
            if not (gbox[0] - 0.1 * bw <= tc[0] <= gbox[2] + 0.1 * bw and gbox[1] - 0.1 * bh <= tc[1] <= gbox[3] + 0.1 * bh):
                continue
            hist = torso_histogram(rgb, c) if review_enabled else None
            if review_enabled and (hist is None or tracker.look_distance(hist) > 0.5):
                continue
            score = joints_in_mask(sample, c.image[:, :2], c.image[:, 3]) if sample is not None else iou(c.box(0.0), gbox)
            if sample is not None and score < 0.5:
                continue  # most confident joints are off the dancer's mask: someone else
            scored.append((score, c, hist))
        if not scored:
            return False
        scored.sort(key=lambda item: item[0], reverse=True)
        score, best, hist = scored[0]
        if review_enabled:
            if len(scored) > 1 and scored[1][0] >= score - 0.15:
                return False
            if tracker.appearance is None:
                tracker.appearance = hist
        tr.accept(k, best, best.box(float(s["box_min_visibility"])))
        tracker.adopt(best)
        guided[k] = True
        return True

    def note(reason: str) -> None:
        tr.reasons[reason] = tr.reasons.get(reason, 0) + 1

    def process_image(k: int, rgb: np.ndarray, tracker: SingleDancerTracker) -> None:
        if blocked[k]:
            # Identity gate: no verified mask here — the dancer is not visible or not confirmed.
            # Leave a gap rather than let the crop tracker guess who it is.
            tr.status[k] = FRAME_LOST if blocked[k] == 1 else FRAME_AMBIGUOUS
            note("dancer_not_visible" if blocked[k] == 1 else "identity_unverified")
            return
        gbox = gboxes[k] if gboxes is not None else None
        if gbox is not None and sam_step(k, rgb, tracker, gbox):
            return
        x1, y1, x2, y2 = tracker.search_region()
        crop = rgb[y1:y2, x1:x2]
        keep = tracker.keep_region()
        if keep is not None:
            masked = np.full_like(crop, 114)
            kx1, ky1 = max(keep[0] - x1, 0), max(keep[1] - y1, 0)
            kx2, ky2 = min(keep[2] - x1, crop.shape[1]), min(keep[3] - y1, crop.shape[0])
            if kx2 > kx1 and ky2 > ky1:
                masked[ky1:ky2, kx1:kx2] = crop[ky1:ky2, kx1:kx2]
            crop = masked
        poses = detect(crop, 3)
        decision = tracker.update([p.shifted(x1, y1) for p in poses], rgb)
        if gate is not None and gbox is not None and decision.status == "tracked" and decision.pose is not None:
            # The verified mask says where the dancer is: a tracker pose elsewhere is someone else.
            tc = decision.pose.image[list(TORSO_LANDMARKS), :2].mean(axis=0)
            bw, bh = gbox[2] - gbox[0], gbox[3] - gbox[1]
            if not (gbox[0] - 0.15 * bw <= tc[0] <= gbox[2] + 0.15 * bw and gbox[1] - 0.15 * bh <= tc[1] <= gbox[3] + 0.15 * bh):
                tr.status[k] = FRAME_LOST
                note("off_mask")
                return
        tr.record(k, decision)

    class _Video:
        """One VIDEO-mode session per pass; restarted after a lost span."""

        def __init__(self) -> None:
            self.session: VideoSession | None = None
            self.reset_pending = False

        def run(self, k: int, rgb: np.ndarray, ts_ms: int, tracker: SingleDancerTracker) -> None:
            nonlocal resets
            if self.session is None:
                self.session = backend.video_session(3, variant=variant)
            t0 = time.perf_counter()
            poses = self.session.detect(rgb, ts_ms)
            tr.infer_ms.append((time.perf_counter() - t0) * 1000)
            tr.calls += 1
            tr.record(k, tracker.update(poses, rgb))
            fps = 1.0 / max(1e-6, (frames[1].time_s - frames[0].time_s)) if T > 1 else 30.0
            if tracker.lost_frames >= max(1, round(RESET_AFTER_LOST_S * fps)) and not self.reset_pending:
                # MediaPipe keeps tracking its last pose; after a lost span restart detection.
                self.close()
                self.reset_pending = True
                resets += 1
            elif tracker.lost_frames == 0:
                self.reset_pending = False

        def close(self) -> None:
            if self.session is not None:
                self.session.close()
                self.session = None

    def new_tracker(first_box: np.ndarray | None = None) -> SingleDancerTracker:
        if selection and selection.get("box"):
            return SingleDancerTracker.from_selection(selection["box"], width, height, **opts)
        return SingleDancerTracker(frame_w=width, frame_h=height, box=first_box, **opts)

    # ------------------------------------------------------------------ mask tracker guidance
    i0 = 0
    if selection:
        i0 = int(np.argmin([abs(f.time_s - float(selection["time_s"])) for f in frames]))
    guide = None
    gboxes: list[np.ndarray | None] | None = None
    guided = np.zeros(T, bool)
    requested = s.get("guide")
    tracker_requested = s.get("tracker_requested") or (requested if requested in ("sam2", "sam3") else None)
    guide_used, guide_reason = "tracker", s.get("guide_reason")
    fallback_reason: str | None = None
    track_lo = 0.03
    if requested in ("sam2", "sam3") and selection and selection.get("box") and not video_mode:
        fps_v = 1.0 / max(1e-6, frames[1].time_s - frames[0].time_s) if T > 1 else 30.0
        sam3_failure: str | None = None
        if requested == "sam3":
            t_sam3 = time.monotonic()
            try:
                guide = follow_dancer_sam3(
                    reader, frames, i0, selection["box"], fps_v, width, height, ctx.check_cancelled,
                    lambda f, stage: ctx.progress(0.03 + 0.32 * f, "Following the dancer with SAM 3", f"{stage} · {time.monotonic() - t_sam3:.0f}s"),
                )  # fmt: skip
                guide_used, guide_reason = "sam3", None
            except JobCancelledError:
                raise
            except Exception as e:  # noqa: BLE001 — SAM 2.1 is the fallback; the reason is recorded
                sam3_failure = e.message if isinstance(e, AppError) else f"{type(e).__name__}: {str(e)[:160]}"
        if guide is None:
            try:
                guide = follow_dancer(
                    reader, frames, i0, selection["box"], fps_v, ctx.check_cancelled,
                    lambda n, total, el: ctx.progress(0.03 + 0.32 * n / max(total, 1), "Following the dancer with SAM 2", f"frame {n}/{total} · {el:.0f}s"),
                )  # fmt: skip
                guide_used, guide_reason = "sam2", None
            except JobCancelledError:
                raise
            except Exception as e:  # noqa: BLE001 — keep the MediaPipe workflow usable without SAM 2
                guide, gboxes = None, None
                guide_reason = f"SAM 2 could not run ({type(e).__name__}: {str(e)[:120]}); MediaPipe tracking was used."
                ctx.warn(guide_reason)
        if sam3_failure is not None:
            # Written once we know what actually ran instead of SAM 3.
            then = ("SAM 2.1 followed the dancer instead" if guide_used == "sam2"
                    else "SAM 2.1 could not run either, so MediaPipe tracking followed the dancer")  # fmt: skip
            fallback_reason = f"SAM 3 did not run — {sam3_failure} {then}; MediaPipe Heavy still estimated every pose."
            ctx.warn(fallback_reason)
        if guide is not None:
            track_lo = 0.35
    elif requested in ("sam2", "sam3"):
        name = "SAM 3" if requested == "sam3" else "SAM 2"
        guide_reason = f"{name} needs the dancer box (draw it on the video) and IMAGE mode; MediaPipe tracking was used."

    # Identity gate (SAM 3 mode): only samples verified against the selection guide crops; frames
    # without a verified mask stay gaps. Jump check (default SAM 2.1 mode): only the gate's jump
    # handling, so the tracker's own jump flags cannot cascade (see app/vision/identity_gate.py).
    gate = None
    jumps = None
    blocked = np.zeros(T, np.uint8)
    if guide is not None:
        gate_cfg = s.get("identity_gate")
        check_cfg = gate_cfg or s.get("jump_check")
        if check_cfg:
            stage = "Verifying the dancer's identity" if gate_cfg else "Checking mask jumps against your dancer"
            ctx.progress(track_lo, stage, f"{len(guide.samples)} mask samples")
            looks = sample_looks(reader, frames, guide, ctx.check_cancelled, int(check_cfg.get("min_pixels", DEFAULT_GATE["min_pixels"])))
            report = verify_identity(guide, frames, i0, looks, check_cfg)
            if gate_cfg:
                gate = report
            else:
                jumps = report
        gboxes = guide_boxes(guide, T, 2 * guide.stride)
        if gate is not None:
            blocked = gate_blocks(guide, gboxes, gate)
            hold_verified_boxes(guide, gboxes, blocked, gate)

    # ------------------------------------------------------------------ tracking passes
    fwd = new_tracker()
    video = _Video() if video_mode else None
    n_fwd = 0
    for k_off, (spec, rgb) in enumerate(reader.iter_frames(frames[i0:])):
        ctx.check_cancelled()
        k = i0 + k_off
        if video is not None:
            video.run(k, rgb, int(round(spec.time_s * 1000)), fwd)
        else:
            process_image(k, rgb, fwd)
        n_fwd += 1
        done += 1
        tick("Estimating poses (every frame)", track_lo, 0.72, done, T)
    if video is not None:
        video.close()
    require_complete_read(ctx, reader, n_fwd, T - i0, at_video_end=frames[-1].index >= frame_count - 3)
    if i0 > 0:
        first = int(np.argmax(tr.status == FRAME_TRACKED)) if np.any(tr.status == FRAME_TRACKED) else None
        bwd = new_tracker(
            tr.boxes[first].copy() if first is not None and not (selection and selection.get("box")) else None
        )
        bwd.appearance = fwd.appearance
        bwd.appearance_bank = list(fwd.appearance_bank)
        video = _Video() if video_mode else None  # fresh state for the reversed sequence
        t_ref = frames[i0].time_s
        hi = i0
        while hi > 0:
            lo = max(0, hi - BACKWARD_CHUNK)
            chunk = [rgb for _spec, rgb in reader.iter_frames(frames[lo:hi])]
            require_complete_read(ctx, reader, len(chunk), hi - lo, at_video_end=False)
            for j in range(len(chunk) - 1, -1, -1):
                ctx.check_cancelled()
                k = lo + j
                if video is not None:
                    # Increasing timestamps over the reversed order: ms before the selected frame.
                    video.run(k, chunk[j], int(round((t_ref - frames[k].time_s) * 1000)), bwd)
                else:
                    process_image(k, chunk[j], bwd)
                done += 1
                tick("Estimating poses (every frame)", track_lo, 0.72, done, T)
            hi = lo
        if video is not None:
            video.close()
    tracking_s = time.monotonic() - t_start
    calls_tracking = tr.calls

    # ------------------------------------------------------------------ recovery
    look = SingleDancerTracker(
        frame_w=width, frame_h=height, appearance=fwd.appearance, appearance_bank=list(fwd.appearance_bank)
    )
    has_look = fwd.appearance is not None
    times = np.array([f.time_s for f in frames])
    initially_present = np.array([tr.present(k) for k in range(T)])
    review = LegReview(tr.raw_img, initially_present, times, width, height, guide, gboxes) if review_enabled else None
    # Ambiguous frames (another person overlapped the dancer) are not searched again: a lone
    # candidate there may be that person, so their identity stays unresolved. Legs are still retried
    # on tracked frames, which requires the retry's torso to coincide with the tracked torso.
    weak: list[tuple[int, str]] = []
    identity_unresolved = 0
    for k in range(T):
        if tr.status[k] == FRAME_AMBIGUOUS:
            identity_unresolved += 1
            if review is not None:
                review.reasons[k] = Concern.IDENTITY_UNCERTAIN
                review.evidence["leg_retry_uncertain"][k] = True
        elif tr.status[k] == FRAME_LOST:
            if review is not None:
                review.reasons[k] = Concern.DANCER_LOST
                review.evidence["leg_retry_uncertain"][k] = True
            weak.append((k, "body"))
        elif s["leg_retry"] and tr.present(k):
            if review is not None:
                if review.reasons[k].any():
                    weak.append((k, "joints"))
            elif _leg_reliable(tr.raw_img[k]) < len(LEG_LANDMARKS):
                weak.append((k, "legs"))
    anchors = np.flatnonzero(initially_present)
    outcome: dict[str, int] = {}

    def anchor_box(k: int) -> np.ndarray | None:
        """Box of the dancer at frame k, interpolated from confirmed frames on both sides (or the
        nearest one) within max_anchor_gap_s; None when identity cannot be anchored."""
        if anchors.size == 0:
            return None
        pos = int(np.searchsorted(anchors, k))
        prev = int(anchors[pos - 1]) if pos > 0 else None
        nxt = int(anchors[pos]) if pos < anchors.size else None
        gap = float(s["max_anchor_gap_s"])
        if prev is not None and times[k] - times[prev] > gap:
            prev = None
        if nxt is not None and times[nxt] - times[k] > gap:
            nxt = None
        if prev is not None and nxt is not None:
            a = (times[k] - times[prev]) / max(times[nxt] - times[prev], 1e-9)
            return (1 - a) * tr.boxes[prev] + a * tr.boxes[nxt]
        if prev is not None or nxt is not None:
            # One-sided anchor (segment edge or end of a long gap): only close to it.
            ref = prev if prev is not None else nxt
            return tr.boxes[ref] if abs(times[k] - times[ref]) <= gap / 2 else None
        return None

    def torso_of(k: int) -> tuple[np.ndarray | None, float | None]:
        t = tr.raw_img[k, list(TORSO_LANDMARKS), :2]
        if not np.all(np.isfinite(t)):
            return None, None
        return t.mean(axis=0), float(np.linalg.norm((t[0] + t[1]) / 2 - (t[2] + t[3]) / 2))

    def anchor_torso(k: int) -> tuple[np.ndarray | None, float | None]:
        """Torso centre/length expected at frame k, interpolated like anchor_box."""
        pos = int(np.searchsorted(anchors, k))
        prev = int(anchors[pos - 1]) if pos > 0 else None
        nxt = int(anchors[pos]) if pos < anchors.size else None
        gap = float(s["max_anchor_gap_s"])
        if prev is not None and times[k] - times[prev] > gap:
            prev = None
        if nxt is not None and times[nxt] - times[k] > gap:
            nxt = None
        pa = torso_of(prev) if prev is not None else (None, None)
        na = torso_of(nxt) if nxt is not None else (None, None)
        if pa[0] is not None and na[0] is not None:
            a = (times[k] - times[prev]) / max(times[nxt] - times[prev], 1e-9)  # type: ignore[index]
            return (1 - a) * pa[0] + a * na[0], (1 - a) * pa[1] + a * na[1]  # type: ignore[operator]
        return pa if pa[0] is not None else na

    def choose(
        k: int, cands: list[MPPose], ref_box: np.ndarray, rgb: np.ndarray, kind: str, own: np.ndarray | None
    ) -> tuple[MPPose | None, np.ndarray | None, str]:
        scored = []
        for c in cands:
            cb = c.box(float(s["box_min_visibility"]))
            ov = iou(cb, ref_box)
            ccx, ccy = (cb[0] + cb[2]) / 2, (cb[1] + cb[3]) / 2
            centred = ref_box[0] <= ccx <= ref_box[2] and ref_box[1] <= ccy <= ref_box[3]
            if ov >= float(s["min_iou"]) or (centred and ov >= 0.15):
                scored.append((ov, c, cb))
        if kind == "body":
            # Finding the dancer again needs the same evidence as re-acquisition while tracking:
            # a torso where the dancer's torso would be (interpolated from both sides).
            exp_c, exp_len = anchor_torso(k)
            strict = []
            for ov, c, cb in scored:
                if exp_c is not None and exp_len:
                    tc = c.image[list(TORSO_LANDMARKS), :2].mean(axis=0)
                    if float(np.hypot(*(tc - exp_c))) > float(s["reacquire_torso"]) * exp_len:
                        continue
                strict.append((ov, c, cb))
            if scored and not strict:
                return None, None, "not_continuous"
            scored = strict
        gb = gboxes[k] if gboxes is not None else None
        if gb is not None and kind == "body":
            # SAM 2 says where the dancer is: a recovered pose must have its torso inside that box.
            w_, h_ = gb[2] - gb[0], gb[3] - gb[1]
            inside = []
            for ov, c, cb in scored:
                tc = c.image[list(TORSO_LANDMARKS), :2].mean(axis=0)
                if gb[0] - 0.15 * w_ <= tc[0] <= gb[2] + 0.15 * w_ and gb[1] - 0.15 * h_ <= tc[1] <= gb[3] + 0.15 * h_:
                    inside.append((ov, c, cb))
            if scored and not inside:
                return None, None, "off_mask"
            scored = inside
        if not scored:
            return None, None, "not_found"
        scored.sort(key=lambda x: x[0], reverse=True)
        if len(scored) > 1 and scored[1][0] >= AMBIGUITY_RATIO * scored[0][0]:
            return None, None, "ambiguous"
        _ov, c, cb = scored[0]
        ratio = _area(cb) / max(_area(ref_box), 1.0)
        mr = float(s["max_area_ratio"])
        if not (1.0 / mr <= ratio <= mr):
            return None, None, "size"
        if has_look:
            hist = torso_histogram(rgb, c)
            if hist is not None and look.look_distance(hist) > float(s["max_look_distance"]):
                return None, None, "look"
        if kind in ("legs", "joints") and own is not None:
            ot, ct = own[list(TORSO_LANDMARKS), :2], c.image[list(TORSO_LANDMARKS), :2]
            torso_len = float(np.linalg.norm((ot[0] + ot[1]) / 2 - (ot[2] + ot[3]) / 2))
            if torso_len <= 1e-6 or float(np.mean(np.linalg.norm(ot - ct, axis=1))) > 0.25 * torso_len:
                return None, None, "torso"
            if kind == "legs" and _leg_reliable(c.image) <= _leg_reliable(own):
                return None, None, "no_better"
        return c, cb, "ok"

    retried = recovered_body = recovered_legs = 0
    heavy_retries = heavy_recovered = 0
    heavy_ok = bool(s.get("heavy_retry")) and variant != "heavy" and backend.has_variant("heavy")
    idx = []
    for k, kind in weak:
        if review is not None:
            if kind == "joints" and not review.prepare(k):
                reason = "clipped_only" if review.mask_ok[k] else "mask_unreliable"
                outcome[reason] = outcome.get(reason, 0) + 1
                continue
            if kind == "body" and (gboxes is None or gboxes[k] is None):
                review.reasons[k] |= int(Concern.MASK_UNRELIABLE)
                outcome["mask_unreliable"] = outcome.get("mask_unreliable", 0) + 1
                continue
        idx.append(k)
    if idx:
        kinds = dict(weak)
        batches: list[list[int]] = []
        for k in idx:
            if batches and k - batches[-1][-1] <= 30:
                batches[-1].append(k)
            else:
                batches.append([k])
        n_done = 0
        for batch in batches:
            specs = [frames[k] for k in batch]
            got = 0
            for k, (_spec, rgb) in zip(batch, reader.iter_frames(specs), strict=False):
                ctx.check_cancelled()
                got += 1
                n_done += 1
                kind = kinds[k]
                own = tr.raw_img[k] if kind != "body" else None
                ref_box = tr.boxes[k] if own is not None else anchor_box(k)
                if ref_box is None or not np.all(np.isfinite(ref_box)):
                    verdict = "no_anchor"
                    if review is not None:
                        review.reasons[k, review.reasons[k] != 0] |= int(Concern.INSUFFICIENT_EVIDENCE)
                        review.evidence["leg_retry_uncertain"][k] = review.reasons[k] != 0
                else:
                    retried += 1
                    if review is not None:
                        review.evidence["leg_retry_attempted"][k] = True
                    verdict = "not_found"
                    candidates = []
                    attempts = [(variant, crop) for crop in s["retry"]]
                    if heavy_ok:
                        attempts.append(("heavy", "wide_crop"))
                    wide = _square(ref_box, float(s["wide_crop_scale"]), width, height)
                    for model, attempt in attempts:
                        extra_heavy = model != variant
                        if extra_heavy and (verdict in ("ambiguous", "torso") or candidates):
                            # Heavy is a last resort if no base retry supplied a supported joint.
                            break
                        if attempt == "wide_crop":
                            bounds, count = wide, 3
                        elif attempt == "full_frame":
                            bounds, count = (0, 0, width, height), 4
                        else:
                            continue
                        x1, y1, x2, y2 = bounds
                        crop = rgb[y1:y2, x1:x2]
                        if extra_heavy:
                            heavy_retries += 1
                            t_h = time.perf_counter()
                            found = backend.detect_with("heavy", crop, count)
                            tr.infer_ms.append((time.perf_counter() - t_h) * 1000)
                            tr.calls += 1
                        else:
                            found = detect(crop, count)
                        cands = [p.shifted(x1, y1) for p in found] if attempt == "wide_crop" else found
                        pose, box, verdict = choose(k, cands, ref_box, rgb, kind, own)
                        if verdict == "ambiguous":
                            if review is not None and kind == "joints":
                                review.reasons[k, review.reasons[k] != 0] |= int(Concern.IDENTITY_UNCERTAIN)
                                candidates.clear()
                            break
                        if pose is None or box is None:
                            continue
                        retry = Retry(pose, model, attempt, bounds)
                        if review is not None and kind == "joints":
                            scores = review.assess(k, retry)
                            if scores.any():
                                candidates.append((retry, scores))
                            continue

                        tr.accept(k, pose, box)
                        if kind == "body":
                            tr.recovered[k] = RECOVERED_BODY
                            recovered_body += 1
                            if review is not None:
                                review.record_body(k, retry)
                        else:
                            tr.recovered[k] = RECOVERED_LEGS
                            recovered_legs += 1
                        heavy_recovered += int(extra_heavy)
                        break
                    if review is not None and kind == "joints":
                        if review.accept(k, tr.raw_img[k], candidates):
                            tr.recovered[k] = RECOVERED_LEGS
                            recovered_legs += 1
                            heavy_recovered += int(review.evidence["leg_retry_model"][k] == 3 and variant != "heavy")
                            verdict = "ok"
                        elif verdict != "ambiguous":
                            verdict = "joints_unresolved"
                outcome[verdict] = outcome.get(verdict, 0) + 1
                tick(
                    "Recovering weak spans", 0.72, 0.95, n_done, len(idx),
                    f" · {recovered_body + recovered_legs} recovered",
                )
            require_complete_read(
                ctx, reader, got, len(batch), at_video_end=frames[batch[-1]].index >= frame_count - 3
            )

    # Unresolved gaps: runs of frames still without the dancer, with the reason that applies.
    unresolved: list[dict[str, Any]] = []
    k = 0
    while k < T:
        if tr.present(k):
            k += 1
            continue
        j = k
        while j + 1 < T and not tr.present(j + 1):
            j += 1
        span = tr.status[k : j + 1]
        if gate is not None and np.any(blocked[k : j + 1] == 2):
            reason, detail = (
                "ambiguous",
                "identity not verified: the mask tracker could not confirm the selected dancer here — "
                "draw the dancer again (Fix tracking here) to continue",
            )
        elif gate is not None and np.all(blocked[k : j + 1] == 1):
            reason, detail = "lost", "the mask tracker does not see the dancer (left the frame or hidden)"
        elif np.any(span == FRAME_AMBIGUOUS):
            reason, detail = "ambiguous", "identity unresolved: another person overlaps the dancer's position"
        elif np.any(span == FRAME_NOT_PROCESSED):
            reason, detail = "lost", "frames could not be decoded"
        elif review is not None and (review.reasons[k:j + 1] & int(Concern.MASK_UNRELIABLE)).any():
            reason, detail = "lost", "the dancer could not be confirmed and the mask was unreliable during the gap"
        else:
            reason, detail = (
                "lost",
                "the dancer was not found, also not with a wider crop or on the full frame",
            )
        unresolved.append(
            {
                "start_s": round(float(times[k]), 4),
                "end_s": round(float(times[j]) + (times[1] - times[0] if T > 1 else 0.0), 4),
                "reason": reason,
                "detail": detail,
            }
        )
        k = j + 1

    summary = {
        "mode": "thorough",
        "running_mode": "VIDEO" if video_mode else "IMAGE",
        "frames_analyzed": T,
        "weak_frames": len(weak),
        "frames_retried": retried,
        "recovered_frames": recovered_body,
        "recovered_leg_frames": recovered_legs,
        "retry_outcomes": {**outcome, **({"identity_unresolved": identity_unresolved} if identity_unresolved else {})},
        "unresolved_gaps": unresolved,
        "detector_calls": tr.calls,
        "detector_calls_tracking": calls_tracking,
        "video_resets": resets,
        "guide_used": guide_used,
        "guide_reason": guide_reason,
        "tracker_requested": tracker_requested,
        "tracker_fallback_reason": fallback_reason,
        "tracker_runtime": runtime_record(guide) if guide is not None else None,
        "pose_model": f"MediaPipe pose_landmarker_{variant}",
        "identity_gate": gate.summary(int((blocked > 0).sum())) if gate is not None else None,
        "jump_check": jumps.summary(0) if jumps is not None else None,
        "guided_frames": int(guided.sum()),
        "sam_samples": len(guide.samples) if guide is not None else 0,
        "sam_stride": guide.stride if guide is not None else None,
        "sam_seconds": guide.seconds if guide is not None else None,
        "sam_device": guide.device if guide is not None else None,
        "sam_flags": guide.flags[:40] if guide is not None else [],
        "heavy_retries": heavy_retries,
        "heavy_recovered": heavy_recovered,
        "tracking_seconds": round(tracking_s, 2),
        "recovery_seconds": round(time.monotonic() - t_start - tracking_s, 2),
    }
    if review is not None:
        summary["joint_recovery_version"] = JOINT_RECOVERY_VERSION
        for field in ("recovered", "uncertain"):
            count = review.evidence[f"leg_retry_{field}"].sum(axis=0)
            summary[f"{field}_joints"] = dict(zip(LEG_NAMES, map(int, count), strict=True))
    return ThoroughResult(
        tr.raw_img, tr.raw_world, tr.status, tr.boxes, tr.recovered, tr.reasons, tr.infer_ms, summary,
        review.evidence if review is not None else {},
    )
