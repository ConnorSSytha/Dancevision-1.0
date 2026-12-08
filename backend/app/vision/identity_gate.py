"""Identity gate for mask-guided Thorough tracking (part of the opt-in SAM 3 tracker mode).

A video mask tracker (SAM 3, or SAM 2.1 when a SAM 3 job falls back) follows the dancer from the box
the user drew. After the dancer leaves the frame, is hidden, or the mask jumps while two dancers
cross, the tracker can come back on someone else. The gate keeps the user's selection as the
identity anchor and decides which mask samples may guide crops:

* Anchor look: an HSV colour histogram of the pixels inside the mask on the selection frame and the
  unbroken samples right next to it (``anchor_window_s``), plus a slowly refreshed bank of looks
  confirmed later (``bank_every_s``) for lighting and turns.
* While verified, a sample stops verification when SAM reports the dancer lost, when its mask jumps
  away from the last VERIFIED sample (same thresholds as ``sam2_guide.flag_changes``: centroid moved
  more than MAX_JUMP of the box diagonal, or area changed more than MAX_AREA_RATIO), or when its look
  departs from every banked look (Bhattacharyya distance > ``switch_distance``). The gate replaces the
  tracker's own jump flags, which compare with the last trusted sample before a jump and therefore
  stay set for every later sample once the dancer moved on (measured on the labeled group clip).
* After a break, samples guide nothing until ``verify_samples`` consecutive samples look like the
  anchor (distance <= ``verify_distance``) and form a stable run (no jump between them); the
  matching run is then verified retroactively.
  Unverified samples get the flag "identity" (so ``guide_boxes`` leaves their frames unguided) and
  the analysis keeps those frames as gaps instead of letting a tracker guess.
* A break that is never verified again — or a stretch of at least ``request_anchor_after_s`` where
  the mask shows somebody who is not verified — becomes an anchor request: the Studio asks for a
  new box there ("Fix tracking here").

Verification walks away from the selection frame in both directions (forward to the end, backward to
the start), so every decision traces back to the user's own selection. Pixels, MediaPipe Heavy and
the recovery stage are unchanged; the gate only withholds guidance it cannot justify.

Jump check (``mode: "jumps"``, the default SAM 2.1 mode): only the jump handling above. Jumps are
judged against the last trusted sample and a jumped mask is trusted again after a stable run that
looks like the selected dancer, which ends the cascade of the tracker's own jump flags. Everything
else keeps the earlier default behaviour: no look-only breaks, the first mask after a loss is
accepted, no frames are held as gaps (the crop tracker still covers unguided frames) and no anchor
requests are made.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from app.vision.sam2_guide import MASK_DOWNSCALE, MAX_AREA_RATIO, MAX_JUMP, GuideResult, MaskSample

GATE_VERSION = 2  # 2: jumps judged against the last verified sample; boundary frames hold a verified box
DEFAULT_GATE: dict[str, Any] = {
    "version": GATE_VERSION,
    "switch_distance": 0.5,  # look distance that ends verification of a tracked sample
    "verify_distance": 0.4,  # look distance a sample needs to count toward re-verification
    "verify_samples": 2,  # consecutive matching samples needed after a break (~0.4 s at 5 Hz)
    "anchor_window_s": 0.6,  # unbroken samples this close to the selection join the anchor looks
    "bank_every_s": 1.0,  # add a verified look to the bank at most this often
    "bank_size": 8,
    "min_pixels": 120,  # mask pixels at 1/MASK_DOWNSCALE resolution needed for a look
    "request_anchor_after_s": 1.0,
}
JUMP_CHECK_VERSION = 1
# Default SAM 2.1 mode: the gate's jump handling only (see the module docstring).
DEFAULT_JUMP_CHECK: dict[str, Any] = {
    "version": JUMP_CHECK_VERSION,
    "mode": "jumps",
    **{k: DEFAULT_GATE[k] for k in ("verify_distance", "verify_samples", "anchor_window_s", "bank_every_s", "bank_size", "min_pixels")},
}
H_BINS, S_BINS, V_BINS = 12, 4, 4


def mask_look(rgb: np.ndarray, mask: np.ndarray, min_pixels: int = DEFAULT_GATE["min_pixels"]) -> np.ndarray | None:
    """Normalised 12x4x4 HSV histogram of the pixels inside a 1/MASK_DOWNSCALE-resolution mask (the
    frame is sampled the same way as the mask). The mask is eroded once so its border, which often
    carries background, does not count; None when too few pixels remain."""
    import cv2

    small = np.ascontiguousarray(rgb[::MASK_DOWNSCALE, ::MASK_DOWNSCALE])
    h, w = min(small.shape[0], mask.shape[0]), min(small.shape[1], mask.shape[1])
    small, m = small[:h, :w], mask[:h, :w].astype(np.uint8)
    core = cv2.erode(m, np.ones((3, 3), np.uint8))
    if int(core.sum()) >= min_pixels:
        m = core
    if int(m.sum()) < min_pixels:
        return None
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], m, [H_BINS, S_BINS, V_BINS], [0, 180, 0, 256, 0, 256]).astype(np.float32)
    total = float(hist.sum())
    return hist / total if total > 0 else None


def look_distance(a: np.ndarray, b: np.ndarray) -> float:
    import cv2

    return float(cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA))


def jump(ref: MaskSample, s: MaskSample) -> str | None:
    """'position' or 'size' when the mask changed abruptly from ``ref`` (sam2_guide thresholds)."""
    diag = float(np.hypot(ref.box[2] - ref.box[0], ref.box[3] - ref.box[1]))
    moved = float(np.hypot(*(s.centroid - ref.centroid)))
    ratio = s.area / max(ref.area, 1.0)
    if diag > 0 and moved > MAX_JUMP * diag:
        return "position"
    if ratio > MAX_AREA_RATIO or ratio < 1 / MAX_AREA_RATIO:
        return "size"
    return None


def sample_looks(reader: Any, frames: list[Any], res: GuideResult, check: Any = None, min_pixels: int = DEFAULT_GATE["min_pixels"]) -> dict[int, np.ndarray | None]:
    """Decode the sampled frames once more (about 5 per second of video) and compute each mask's look."""
    keys = sorted(k for k, s in res.samples.items() if s is not None)
    looks: dict[int, np.ndarray | None] = {k: None for k in res.samples}
    for c in range(0, len(keys), 48):
        chunk = keys[c : c + 48]
        for k, (_spec, rgb) in zip(chunk, reader.iter_frames([frames[i] for i in chunk]), strict=False):
            if check is not None:
                check()
            sample = res.samples[k]
            assert sample is not None
            looks[k] = mask_look(rgb, sample.mask, min_pixels)
    return looks


@dataclass
class GateReport:
    anchor_ok: bool
    settings: dict[str, Any]
    verified: set[int] = field(default_factory=set)
    unverified: set[int] = field(default_factory=set)  # mask present, identity not verified
    lost: set[int] = field(default_factory=set)  # the tracker reported the dancer lost
    distances: dict[int, float] = field(default_factory=dict)
    reacquisitions: list[dict[str, Any]] = field(default_factory=list)
    breaks: list[dict[str, Any]] = field(default_factory=list)
    anchor_requests: list[dict[str, Any]] = field(default_factory=list)
    reason: str | None = None
    tracker_flags_replaced: int = 0  # the tracker's own position/size flags the gate re-judged
    held_frames: int = 0  # frames next to a break guided by the nearest verified sample's box

    def summary(self, blocked_frames: int) -> dict[str, Any]:
        verified_d = [self.distances[k] for k in self.verified if k in self.distances]
        return {
            "version": int(self.settings.get("version", GATE_VERSION)),
            "mode": "jumps" if self.settings.get("mode") == "jumps" else "gate",
            "anchor_ok": self.anchor_ok,
            "reason": self.reason,
            "verified_samples": len(self.verified),
            "unverified_samples": len(self.unverified),
            "lost_samples": len(self.lost),
            "blocked_frames": int(blocked_frames),
            "tracker_flags_replaced": self.tracker_flags_replaced,
            "held_frames": self.held_frames,
            "breaks": self.breaks[:40],
            "reacquisitions": self.reacquisitions[:40],
            "anchor_requests": self.anchor_requests[:20],
            "look_distance_median": round(float(np.median(verified_d)), 3) if verified_d else None,
            "settings": {k: v for k, v in self.settings.items() if k not in ("version", "mode")
                         and (self.settings.get("mode") != "jumps" or k in DEFAULT_JUMP_CHECK)},  # fmt: skip
        }


def verify_identity(
    res: GuideResult, frames: list[Any], i0: int, looks: dict[int, np.ndarray | None], settings: dict[str, Any] | None = None
) -> GateReport:
    """Verify every mask sample against the selected dancer (see the module docstring). Marks
    unverified samples with flag "identity" in ``res`` and records the decisions in ``res.flags``."""
    cfg = {**DEFAULT_GATE, **(settings or {})}
    times = {k: float(frames[k].time_s) for k in res.samples}
    anchor = res.samples.get(i0)
    anchor_look = looks.get(i0)
    report = GateReport(anchor_ok=anchor is not None and anchor_look is not None, settings=cfg)
    if not report.anchor_ok:
        # Without the anchor's look nothing can be verified: keep the tracker's own judgement.
        report.reason = "the mask on the selection frame was missing or too small to learn the dancer's look"
        report.verified = {k for k, s in res.samples.items() if s is not None}
        report.lost = {k for k, s in res.samples.items() if s is None}
        return report
    assert anchor_look is not None and anchor is not None
    keys = sorted(res.samples)
    # The gate judges jumps itself (against the last verified sample); drop the tracker's own
    # position/size flags and its list entries for them. Loss entries stay.
    tracker_flags = sum(1 for s in res.samples.values() if s is not None and s.flag in ("position", "size"))
    for s in res.samples.values():
        if s is not None and s.flag in ("position", "size"):
            s.flag = None
    res.flags[:] = [f for f in res.flags if f.get("kind") not in ("position", "size")]
    report.tracker_flags_replaced = tracker_flags
    base = [anchor_look]
    for order in ([k for k in keys if k > i0], [k for k in reversed(keys) if k < i0]):
        prev = anchor
        for k in order:
            s, lk = res.samples[k], looks.get(k)
            if abs(times[k] - times[i0]) > float(cfg["anchor_window_s"]) or s is None or lk is None or jump(prev, s):
                break
            if look_distance(anchor_look, lk) > float(cfg["verify_distance"]):
                break
            base.append(lk)
            prev = s

    def dist(k: int, bank: list[np.ndarray]) -> float | None:
        lk = looks.get(k)
        if lk is None:
            return None
        d = min(look_distance(b, lk) for b in bank)
        report.distances[k] = round(d, 4)
        return d

    report.verified.add(i0)
    report.distances[i0] = 0.0
    jumps_only = cfg.get("mode") == "jumps"
    for direction, order in (("forward", [k for k in keys if k > i0]), ("backward", [k for k in reversed(keys) if k < i0])):
        bank = list(base)
        last_bank_t = times[i0]
        state = "verified"
        ref: MaskSample | None = anchor  # the last verified sample of this walk (None: accept the next mask)
        prev: MaskSample | None = anchor  # the previous sample with a mask (run stability)
        run: list[int] = []
        brk: dict[str, Any] | None = None
        for k in order:
            s, t = res.samples[k], times[k]
            if s is None:
                report.lost.add(k)
                if jumps_only:
                    # Earlier default behaviour: the first mask after a loss is accepted as it is.
                    state, run, prev, ref, brk = "verified", [], None, None, None
                    continue
                if state == "verified":
                    brk = {"direction": direction, "kind": "lost", "time_s": round(t, 3), "reappeared_s": None}
                    report.breaks.append(brk)
                state, run, prev = "lost", [], None
                continue
            d = dist(k, bank)
            if state == "verified":
                moved = jump(ref, s) if ref is not None else None
                looked = None if jumps_only else ("look" if d is not None and d > float(cfg["switch_distance"]) else None)
                kind = moved or looked
                if kind is None:
                    report.verified.add(k)
                    ref = prev = s
                    if d is not None and d <= float(cfg["verify_distance"]) and abs(t - last_bank_t) >= float(cfg["bank_every_s"]):
                        bank.append(looks[k])  # type: ignore[arg-type]
                        if len(bank) > int(cfg["bank_size"]):
                            del bank[len(base)]  # keep the anchor looks, drop the oldest later look
                        last_bank_t = t
                    continue
                if moved:
                    s.flag = moved
                brk = {"direction": direction, "kind": kind, "time_s": round(t, 3), "reappeared_s": round(t, 3),
                       "look_distance": None if d is None else round(d, 3)}  # fmt: skip
                report.breaks.append(brk)
                state, run, prev = "unverified", [], s
                continue  # the sample that broke verification never counts toward it
            if brk is not None and brk.get("reappeared_s") is None:
                brk["reappeared_s"] = round(t, 3)
            looks_right = d is not None and d <= float(cfg["verify_distance"])
            stable = prev is None or jump(prev, s) is None
            prev = s
            if looks_right and stable:
                run.append(k)
            else:
                run = [k] if looks_right else []  # a jump starts a new run; a wrong look ends it
            if len(run) >= int(cfg["verify_samples"]):
                report.verified.update(run)
                for v in run:
                    res.samples[v].flag = None  # type: ignore[union-attr]
                first = times[run[0]]
                if brk is not None:
                    report.reacquisitions.append({
                        "direction": direction, "break_kind": brk["kind"], "break_s": brk["time_s"],
                        "reappeared_s": brk.get("reappeared_s"), "verified_s": round(first, 3),
                        "confirmed_s": round(t, 3),
                        "delay_s": None if brk.get("reappeared_s") is None else round(abs(first - brk["reappeared_s"]), 3),
                        "gap_s": round(abs(first - brk["time_s"]), 3),
                    })  # fmt: skip
                state, run, brk, ref = "verified", [], None, s
                last_bank_t = t
        # Samples left in an unfinished run stay unverified (handled below).

    for k, s in res.samples.items():
        if s is None or k in report.verified:
            continue
        report.unverified.add(k)
        kind = s.flag or "identity"
        s.flag = kind
        d = report.distances.get(k)
        why = {"position": "the mask jumped", "size": "the mask size changed abruptly"}.get(kind, "not verified as the selected dancer")
        res.flags.append({"time_s": round(times[k], 3), "kind": kind,
                          "detail": why + (f" (look distance {d:.2f})" if d is not None else " (look unavailable)")})  # fmt: skip
    res.flags.sort(key=lambda f: f["time_s"])
    # The jump check holds no frames as gaps, so there is nothing to ask a new box for.
    report.anchor_requests = [] if jumps_only else _anchor_requests(report, keys, times, i0, res.stride, frames, cfg)
    return report


def _anchor_requests(report: GateReport, keys: list[int], times: dict[int, float], i0: int, stride: int,
                     frames: list[Any], cfg: dict[str, Any]) -> list[dict[str, Any]]:  # fmt: skip
    """Stretches where somebody is in the mask but could not be verified as the selected dancer:
    ask for a new anchor there when they are long, or when verification never came back."""
    dt = float(frames[min(stride, len(frames) - 1)].time_s - frames[0].time_s) if len(frames) > 1 else 0.0
    out: list[dict[str, Any]] = []
    run: list[int] = []

    def close(run: list[int], at_edge: bool) -> None:
        if not run:
            return
        unverified = [k for k in run if k in report.unverified]
        if not unverified:
            return  # the dancer was simply not visible: an ordinary gap
        start, end = times[run[0]], times[run[-1]] + dt
        if at_edge:
            reason = ("tracking could not resume: draw your dancer again to continue" if any(k in report.lost for k in run)
                      else "the mask followed someone the gate could not confirm as your dancer until the clip "
                      "ended: draw your dancer again to continue")  # fmt: skip
        elif end - start >= float(cfg["request_anchor_after_s"]):
            reason = ("for over a second the mask followed something it could not confirm as your dancer: "
                      "check whether your dancer is visible there")  # fmt: skip
        else:
            return
        out.append({"start_s": round(start, 3), "end_s": round(end, 3), "reason": reason})

    seen_verified = False
    for k in keys:
        if k in report.verified:
            # A run before the first verified sample reaches the clip start: the backward walk
            # never verified the dancer again there.
            close(run, at_edge=not seen_verified)
            run = []
            seen_verified = True
        else:
            run.append(k)
    close(run, at_edge=True)  # reaches the clip end: the forward walk never verified again
    return out


def gate_blocks(res: GuideResult, gboxes: list[np.ndarray | None], report: GateReport) -> np.ndarray:
    """Per analysis frame: 0 = free, 1 = the dancer is not visible (lost), 2 = identity not verified.
    Only frames without a guide box can be blocked; their neighbouring samples give the reason."""
    T = len(gboxes)
    out = np.zeros(T, np.uint8)
    keys = sorted(res.samples)
    if not keys:
        return out
    arr = np.asarray(keys)
    for k in range(T):
        if gboxes[k] is not None:
            continue
        pos = int(np.searchsorted(arr, k))
        around = {int(arr[pos - 1])} if pos > 0 else set()
        if pos < len(arr):
            around.add(int(arr[pos]))
        if any(a in report.unverified for a in around):
            out[k] = 2
        elif any(a in report.lost for a in around):
            out[k] = 1
        elif any(res.samples.get(a) is not None and res.samples[a].flag is not None for a in around):  # type: ignore[union-attr]
            out[k] = 2  # a mask jump next to this frame
    return out


def hold_verified_boxes(res: GuideResult, gboxes: list[np.ndarray | None], blocked: np.ndarray, report: GateReport) -> None:
    """A blocked frame less than half a sample interval from a VERIFIED sample keeps that sample's
    box (the dancer was confirmed there a moment ago); the crop step still checks the pose against
    it. Without this, every break withheld a full sample interval on its verified side too
    (labeled group clip, frame 99: the dancer in plain view one frame after a verified mask)."""
    keys = np.asarray(sorted(res.samples))
    if keys.size == 0:
        return
    half = res.stride / 2.0
    for k in np.flatnonzero(blocked):
        pos = int(np.searchsorted(keys, k))
        around = [int(keys[i]) for i in (pos - 1, pos) if 0 <= i < len(keys)]
        nearest = min(around, key=lambda a: abs(a - k))
        if abs(nearest - k) < half and nearest in report.verified and res.samples.get(nearest) is not None:
            gboxes[k] = res.samples[nearest].box  # type: ignore[union-attr]
            blocked[k] = 0
            report.held_frames += 1
