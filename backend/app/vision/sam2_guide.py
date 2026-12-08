"""SAM 2 guidance for Thorough Analysis: follow the selected dancer with a video segmentation mask.

SAM 2.1 Hiera-Tiny (Hugging Face Transformers, local weights) runs in streaming mode — one frame at a
time, starting from the dancer box the user drew — forward from that frame and, in a fresh session,
backward from it. On this class of machine the model costs ~1.5 s per frame, so it samples the clip at
about 5 frames per second (the rate SAM 2 was trained on); MediaPipe still analyses every frame, with a
crop around the mask box interpolated between samples. Old per-frame outputs are dropped from the
streaming session (SAM 2 attends only to the prompt frame and its last few memories), so time and
memory per frame stay constant.

Each sample yields the mask's box, area, centroid and SAM's object score. Sudden changes are flagged:
the mask jumping (centroid moves more than 35 % of the box diagonal between samples), changing size
by more than 1.8x, or the object score dropping below 0 (SAM no longer sees the dancer — occlusion
or a possible identity change). Flagged samples do not guide the crop.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from app.core.config import get_settings

SAM2_DIR = "sam2/sam2.1-hiera-tiny"
SAM2_GUIDE_VERSION = 2
GUIDE_HZ = 5.0
MAX_JUMP = 0.35  # centroid move between samples, fraction of the box diagonal
MAX_AREA_RATIO = 1.8
MASK_DOWNSCALE = 4  # masks are kept at 1/4 resolution for joint checks

_MODEL: dict[str, Any] = {}


@dataclass
class MaskSample:
    box: np.ndarray  # (4,) frame px
    area: float
    centroid: np.ndarray  # (2,)
    score: float
    mask: np.ndarray  # bool, 1/MASK_DOWNSCALE resolution
    flag: str | None = None  # why this sample must not guide the crop


@dataclass
class GuideResult:
    """Mask samples of the selected dancer from a video mask tracker (SAM 2.1 here, SAM 3 in
    app/vision/sam3_engine.py). Everything downstream (crops, identity, leg review) reads this."""

    samples: dict[int, MaskSample | None] = field(default_factory=dict)  # None means SAM reported loss
    stride: int = 1
    seconds: float = 0.0
    device: str = "cpu"
    flags: list[dict[str, Any]] = field(default_factory=list)
    engine: str = "sam2"  # which mask tracker produced the samples
    meta: dict[str, Any] = field(default_factory=dict)  # the tracker's run record (SAM 3 manifest)


def guide_stride(fps: float) -> int:
    """Plan-index step between mask samples (about GUIDE_HZ samples per second)."""
    return max(1, int(round(fps / GUIDE_HZ)))


def sample_plan(T: int, i0: int, stride: int) -> tuple[list[int], list[int]]:
    """Plan indices a mask tracker samples: forward from the selection frame i0 to the last frame,
    and backward from i0 to the first frame. Both passes include i0 and their final frame."""
    fwd_idx = list(range(i0, T, stride))
    if fwd_idx[-1] != T - 1:
        fwd_idx.append(T - 1)
    bwd_idx = list(range(i0, -1, -stride))
    if bwd_idx[-1] != 0:
        bwd_idx.append(0)
    return fwd_idx, bwd_idx


def flag_changes(res: GuideResult, frames: list[Any], tracker: str = "SAM 2") -> None:
    """Flag sudden changes between consecutive samples (in time order): a lost dancer, a mask that
    jumps (MAX_JUMP of the box diagonal) or changes size (MAX_AREA_RATIO). Flagged samples do not
    guide the crop; a flagged sample is not the reference for the next comparison."""
    prev: MaskSample | None = None
    for k in sorted(res.samples):
        s = res.samples[k]
        t = float(frames[k].time_s)
        if s is None:
            res.flags.append({"time_s": round(t, 3), "kind": "lost", "detail": f"{tracker} no longer sees the dancer (occluded or left the frame)"})
            prev = None
            continue
        if prev is not None:
            diag = float(np.hypot(prev.box[2] - prev.box[0], prev.box[3] - prev.box[1]))
            jump = float(np.hypot(*(s.centroid - prev.centroid)))
            ratio = s.area / max(prev.area, 1.0)
            if diag > 0 and jump > MAX_JUMP * diag:
                s.flag = "position"
                res.flags.append({"time_s": round(t, 3), "kind": "position", "detail": f"mask moved {jump:.0f} px between samples"})
            elif ratio > MAX_AREA_RATIO or ratio < 1 / MAX_AREA_RATIO:
                s.flag = "size"
                res.flags.append({"time_s": round(t, 3), "kind": "size", "detail": f"mask size changed {ratio:.1f}x between samples"})
        prev = s if s.flag is None else prev


def sam2_status() -> tuple[bool, str | None]:
    """Whether SAM 2 can run here (weights + Transformers support), with the reason if not."""
    path = get_settings().models_dir / SAM2_DIR
    if not (path / "model.safetensors").is_file():
        return False, "SAM 2.1 weights are not downloaded (see the System page)."
    try:
        import transformers  # noqa: F401
        from transformers import Sam2VideoModel, Sam2VideoProcessor  # noqa: F401
    except Exception as e:  # noqa: BLE001
        return False, f"SAM 2 needs a newer transformers package ({type(e).__name__})."
    return True, None


def _load() -> tuple[Any, Any, str, Any]:
    import torch
    from transformers import Sam2VideoModel, Sam2VideoProcessor

    if "model" not in _MODEL:
        path = get_settings().models_dir / SAM2_DIR
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        dtype = torch.float16 if device == "mps" else torch.float32
        _MODEL["model"] = Sam2VideoModel.from_pretrained(path).to(device, dtype=dtype).eval()
        _MODEL["proc"] = Sam2VideoProcessor.from_pretrained(path)
        _MODEL["device"], _MODEL["dtype"] = device, dtype
    return _MODEL["model"], _MODEL["proc"], _MODEL["device"], _MODEL["dtype"]


def _sample(mask: np.ndarray, score: float) -> MaskSample | None:
    ys, xs = np.nonzero(mask)
    if len(xs) < 50:
        return None
    box = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], np.float32)
    small = mask[::MASK_DOWNSCALE, ::MASK_DOWNSCALE].copy()
    return MaskSample(box=box, area=float(len(xs)), centroid=np.array([xs.mean(), ys.mean()], np.float32), score=score, mask=small)


def _run_session(frames_rgb: Any, box: list[float], check: Any, on_frame: Any) -> None:
    """One streaming session over (plan index, rgb) frames in the given order (an iterable, decoded
    lazily); the box prompts the first frame. Calls on_frame(index, sample or None) per frame."""
    import torch

    model, proc, device, dtype = _load()
    sess = proc.init_video_session(inference_device=device, dtype=dtype)
    with torch.inference_mode():
        for n, (k, rgb) in enumerate(frames_rgb):
            check()
            inputs = proc(images=rgb, device=device, return_tensors="pt")
            if n == 0:
                proc.add_inputs_to_inference_session(
                    inference_session=sess, frame_idx=0, obj_ids=1, input_boxes=[[list(map(float, box))]], original_size=inputs.original_sizes[0]
                )
            res = model(inference_session=sess, frame=inputs.pixel_values[0].to(dtype))
            m = proc.post_process_masks([res.pred_masks.float()], original_sizes=inputs.original_sizes, binarize=False)[0]
            mask = (m[0, 0] > 0).cpu().numpy()
            logits = getattr(res, "object_score_logits", None)
            score = float(logits.flatten()[0]) if logits is not None else 1.0
            on_frame(k, _sample(mask, score) if score > 0 else None)
            # Keep time and memory per frame constant: SAM 2 attends to the prompt frame and its last
            # few memories only, so older outputs and pixels can go.
            for od in sess.output_dict_per_obj.values():
                nc = od.get("non_cond_frame_outputs", {})
                for f in [f for f in nc if f < n - 8]:
                    del nc[f]
            pf = sess.processed_frames
            if isinstance(pf, dict):
                for f in [f for f in pf if f < n - 2 and f != 0 and pf[f] is not None]:
                    pf[f] = None


def follow_dancer(
    reader: Any, frames: list[Any], i0: int, box: list[float], fps: float, check: Any, progress: Any
) -> GuideResult:
    """Mask samples at ~GUIDE_HZ, forward and backward from plan index i0 (the selection frame)."""
    t_start = time.monotonic()
    stride = guide_stride(fps)
    T = len(frames)
    fwd_idx, bwd_idx = sample_plan(T, i0, stride)
    total = len(fwd_idx) + len(bwd_idx) - 1
    res = GuideResult(stride=stride)
    res.device = _load()[2]
    count = [0]

    def keep(k: int, s: MaskSample | None) -> None:
        if k in res.samples and k == i0:
            return  # the selection frame is shared by both passes
        res.samples[k] = s
        count[0] += 1
        progress(count[0], total, time.monotonic() - t_start)

    forward = ((fwd_idx[j], rgb) for j, (_spec, rgb) in enumerate(reader.iter_frames([frames[i] for i in fwd_idx])))
    _run_session(forward, box, check, keep)

    def backward():  # noqa: ANN202 — decoded in forward chunks, fed newest-first
        for c in range(0, len(bwd_idx), 24):
            chunk = bwd_idx[c : c + 24]
            order = sorted(chunk)
            decoded = {order[j]: rgb for j, (_spec, rgb) in enumerate(reader.iter_frames([frames[i] for i in order]))}
            for i in chunk:
                yield i, decoded[i]

    if len(bwd_idx) > 1:
        _run_session(backward(), box, check, keep)
    flag_changes(res, frames, "SAM 2")
    res.seconds = round(time.monotonic() - t_start, 2)
    return res


def guide_boxes(res: GuideResult, T: int, max_gap: int) -> list[np.ndarray | None]:
    """Fill unsampled frames between consecutive trustworthy observations.

    A recorded lost or flagged sample breaks the span, including where two good observations
    on opposite sides would otherwise be close enough to interpolate.
    """
    out: list[np.ndarray | None] = [None] * T
    observations = sorted(res.samples.items())
    for k, sample in observations:
        if sample is not None and sample.flag is None:
            out[k] = sample.box
    for (a, left), (b, right) in zip(observations, observations[1:], strict=False):
        if left is None or right is None or left.flag is not None or right.flag is not None or b - a > max_gap:
            continue
        for k in range(a + 1, b):
            w = (k - a) / (b - a)
            out[k] = (1 - w) * left.box + w * right.box
    return out


def joints_in_mask(sample: MaskSample, xy: np.ndarray, vis: np.ndarray, dilate_px: int = 24) -> float:
    """Share of the confident joints (visibility >= 0.5) that fall on or near the dancer's mask."""
    pts = xy[vis >= 0.5]
    if len(pts) == 0:
        return 0.0
    m = sample.mask
    r = max(1, dilate_px // MASK_DOWNSCALE)
    h, w = m.shape
    hit = 0
    for x, y in pts:
        cx, cy = int(x) // MASK_DOWNSCALE, int(y) // MASK_DOWNSCALE
        y0, y1, x0, x1 = max(0, cy - r), min(h, cy + r + 1), max(0, cx - r), min(w, cx + r + 1)
        if y0 < y1 and x0 < x1 and m[y0:y1, x0:x1].any():
            hit += 1
    return hit / len(pts)


def models_path() -> Path:
    return get_settings().models_dir / SAM2_DIR
