#!/usr/bin/env python
"""Timestamped before/after contact sheet for a tracker benchmark run (scripts/benchmark_trackers.py).

Each row is one moment of one clip. Each column is one tracker configuration of the same analysis
request (same clip, dancer box, frame plan and MediaPipe Heavy settings). A panel shows the frame with:
the mask sample nearest in time (tinted; its time and status in the label), the MediaPipe crop the
mask guided (the mask box + 25 % padding, as thorough.sam_step uses it; dashed), and the Heavy
skeleton of the reliable joints (confidence >= 0.5 — what scoring and coaching use). Frames the
analysis left as gaps say why. The sheet contains video frames of people: keep it under data/
(gitignored), never in the vault or the repository.

usage: backend/.venv/bin/python scripts/tracker_contact_sheet.py --run data/benchmarks/sam3/<run> \
          --rows "group_labeled:2.65,crossing:3.4" [--configs sam2,sam3] [--out sheet.png] [--title ...]
A row is <case>:<time_s>[:<note>] or <case>/<dancer>:<time_s> for the crossing case.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

COLORS = {"sam2_pre_jumpcheck": (190, 90, 230), "sam2": (64, 160, 255), "sam3": (255, 120, 60)}


def _load_run(run: Path, case: str, config: str) -> dict:
    from app.vision.pose.sequence import PoseSequence

    d = run / case.split("/")[0] / (config if "/" not in case else f"{config}_{case.split('/')[1]}")
    a = json.loads((d / "analysis.json").read_text())
    guide = dict(np.load(d / "guide.npz", allow_pickle=False)) if (d / "guide.npz").is_file() else None
    working = run / "data" / "projects" / a["project_id"] / "videos" / a["video_id"] / "working.mp4"
    return {"analysis": a, "seq": PoseSequence.load(d / "pose.npz"), "guide": guide, "working": working}


def _guide_box(guide: dict, k: int, stride: int) -> tuple[np.ndarray | None, str]:
    """The crop guide at frame k as thorough sees it (guide_boxes rule), and the nearest sample's state."""
    keys = guide["keys"]
    pos = int(np.searchsorted(keys, k))
    near = int(np.argmin(np.abs(keys - k)))
    state = str(guide["flag"][near]) or "ok"
    if pos < len(keys) and keys[pos] == k:
        return (guide["box"][pos] if guide["present"][pos] and not guide["flag"][pos] else None), state
    a, b = pos - 1, pos
    if a < 0 or b >= len(keys) or keys[b] - keys[a] > 2 * stride:
        return None, state
    if not (guide["present"][a] and guide["present"][b]) or guide["flag"][a] or guide["flag"][b]:
        return None, state
    w = (k - keys[a]) / (keys[b] - keys[a])
    return (1 - w) * guide["box"][a] + w * guide["box"][b], state


def _panel(rgb: np.ndarray, data: dict, k: int, config: str, scale: float) -> np.ndarray:
    import cv2

    from app.vision.pose.sequence import FRAME_STATUS_NAMES
    from app.vision.pose.skeleton import bones_as_index_lists
    from app.vision.sam2_guide import MASK_DOWNSCALE

    img = rgb.copy()
    seq, guide = data["seq"], data["guide"]
    color = COLORS.get(config, (255, 255, 0))
    mask_label = "no mask tracker"
    if guide is not None:
        keys = guide["keys"]
        near = int(np.argmin(np.abs(keys - k)))
        if guide["present"][near]:
            m = np.kron(guide["mask"][near], np.ones((MASK_DOWNSCALE, MASK_DOWNSCALE), bool))[: img.shape[0], : img.shape[1]]
            img[m] = (0.6 * img[m] + 0.4 * np.array(color)).astype(np.uint8)
        t_mask = float(seq.timestamps[min(int(keys[near]), seq.n_frames - 1)])
        mask_label = f"mask {t_mask:.2f}s {str(guide['flag'][near]) or 'ok'}"
        gbox, _state = _guide_box(guide, k, int(guide["stride"]))
        if gbox is not None:
            bw, bh = gbox[2] - gbox[0], gbox[3] - gbox[1]
            x1, y1 = int(max(0, gbox[0] - 0.25 * bw)), int(max(0, gbox[1] - 0.25 * bh))
            x2, y2 = int(min(img.shape[1] - 1, gbox[2] + 0.25 * bw)), int(min(img.shape[0] - 1, gbox[3] + 0.25 * bh))
            for x in range(x1, x2, 14):
                cv2.line(img, (x, y1), (min(x + 7, x2), y1), (255, 255, 255), 2)
                cv2.line(img, (x, y2), (min(x + 7, x2), y2), (255, 255, 255), 2)
            for y in range(y1, y2, 14):
                cv2.line(img, (x1, y), (x1, min(y + 7, y2)), (255, 255, 255), 2)
                cv2.line(img, (x2, y), (x2, min(y + 7, y2)), (255, 255, 255), 2)
    status = FRAME_STATUS_NAMES[int(seq.frame_status[k])] if seq.frame_status is not None else "?"
    if seq.detected[k]:
        kp, ok = seq.kp2d[k], (seq.conf2d[k] >= 0.5) & np.isfinite(seq.kp2d[k]).all(-1)
        for a, b in bones_as_index_lists():
            if ok[a] and ok[b]:
                cv2.line(img, tuple(int(v) for v in kp[a]), tuple(int(v) for v in kp[b]), (20, 255, 120), 3, cv2.LINE_AA)
        for j in np.flatnonzero(ok):
            cv2.circle(img, tuple(int(v) for v in kp[j]), 4, (255, 255, 255), -1, cv2.LINE_AA)
    rec = seq.raw.get("recovered")
    tag = status + (" · recovered" if rec is not None and int(rec[k]) else "")
    if not seq.detected[k]:
        gaps = data["analysis"]["quality"]["recovery"]["unresolved_gaps"]
        t = float(seq.timestamps[k])
        why = next((g["detail"] for g in gaps if g["start_s"] - 1e-3 <= t <= g["end_s"] + 1e-3), "")
        tag = f"GAP ({status})" + (f": {why}" if why else "")
    small = cv2.resize(img, (int(img.shape[1] * scale), int(img.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    per_line = max(20, int(small.shape[1] / 7.2))
    lines = _wrap(tag, per_line)[:4] + [mask_label]
    bar = np.full((10 + 17 * len(lines), small.shape[1], 3), 24, np.uint8)
    for i, line in enumerate(lines):
        last = i == len(lines) - 1
        cv2.putText(bar, line, (6, 17 + 17 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color if last else (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([small, bar])


def _wrap(text: str, width: int) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > width:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    return lines + ([cur] if cur else [])


def main() -> int:
    import cv2

    from app.services.frames import FrameReader, FrameSpec

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--configs", default="sam2,sam3")
    ap.add_argument("--labels", default="SAM 2.1 + Heavy (default),SAM 3 request + Heavy")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--title", default="Tracker benchmark — real inference (MediaPipe Heavy on every frame)")
    ap.add_argument("--panel-width", type=int, default=400, help="target panel width in px")
    ap.add_argument("--legend", default="")
    args = ap.parse_args()
    configs, labels = args.configs.split(","), args.labels.split(",")
    rows_out = []
    pw = args.panel_width
    for spec in args.rows.split(","):
        parts = spec.split(":")
        case, t, note = parts[0], float(parts[1]), (parts[2] if len(parts) > 2 else "")
        panels = []
        for config in configs:
            data = _load_run(args.run, case, config)
            seq = data["seq"]
            k = int(np.argmin(np.abs(seq.timestamps - t)))
            iw, ih = seq.image_size
            # Thorough analyses every working-video frame, so the frame spacing is the working rate.
            fps = 1.0 / float(seq.timestamps[1] - seq.timestamps[0]) if seq.n_frames > 1 else 30.0
            reader = FrameReader(data["working"], int(iw), int(ih), fps)
            _spec, rgb = next(iter(reader.iter_frames([FrameSpec(int(seq.frame_indices[k]), float(seq.timestamps[k]))])))
            scale = min(pw / iw, 460 / ih)  # wide clips fill the width; portrait clips are capped in height
            panel = _panel(rgb, data, k, config, scale)
            pad = np.full((panel.shape[0], pw - panel.shape[1], 3), 245, np.uint8)
            panels.append(np.hstack([panel, pad]))
        h = max(p.shape[0] for p in panels)
        panels = [np.vstack([p, np.full((h - p.shape[0], p.shape[1], 3), 245, np.uint8)]) for p in panels]
        label = np.full((h, 190, 3), 245, np.uint8)
        for i, line in enumerate([case, f"t = {t:.2f} s", f"frame {int(seq.frame_indices[k])}", *_wrap(note, 20)]):
            cv2.putText(label, line[:22], (8, 26 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1, cv2.LINE_AA)
        sep = np.full((6, 190 + pw * len(configs), 3), 255, np.uint8)
        rows_out.append(np.vstack([np.hstack([label, *panels]), sep]))
    width = 190 + pw * len(configs)
    head_lines = [_wrap(lab, int(pw / 7.6)) for lab in labels]
    head = np.full((44 + 20 * max(len(h) for h in head_lines), width, 3), 255, np.uint8)
    cv2.putText(head, args.title, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (20, 20, 20), 2, cv2.LINE_AA)
    for c, (config, lines) in enumerate(zip(configs, head_lines, strict=True)):
        for i, line in enumerate(lines):
            cv2.putText(head, line, (196 + c * pw, 52 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS.get(config, (0, 0, 0)), 1, cv2.LINE_AA)
    parts = [head, *rows_out]
    if args.legend:
        legend_lines = _wrap(args.legend, int(width / 7.0))
        legend = np.full((14 + 20 * len(legend_lines), width, 3), 255, np.uint8)
        for i, line in enumerate(legend_lines):
            cv2.putText(legend, line, (8, 20 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (40, 40, 40), 1, cv2.LINE_AA)
        parts.append(legend)
    sheet = np.vstack(parts)
    out = args.out or (args.run / "visuals" / "contact_sheet.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
