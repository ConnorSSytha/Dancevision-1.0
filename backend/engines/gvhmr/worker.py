"""DanceVision GVHMR worker — runs INSIDE the isolated GVHMR environment, never in the app's Python.

    <engine python> worker.py --job motion3d_job.json --data-dir <DanceVision data dir> \
        --gvhmr-root <GVHMR checkout> --out gvhmr.npz [--device mps] [--no-flip] [--static-cam]

Input: DanceVision's portable job spec (``dancevision.motion3d-job/1``): the working video, the analysed
frames and timestamps, and the tracked box of the SELECTED dancer per frame (DanceVision's Thorough
tracking — not YOLO, which would pick the most prominent person). Upstream GVHMR code runs unmodified
(see mac_shim.py for the device redirection on Macs): ViTPose-H 2D keypoints, HMR2 ViT-H features,
SimpleVO camera rotation (or a static camera), the GVHMR network, SMPL-X.

Output (npz): timestamps, frame_indices, joints (T, J, 3) in DanceVision's canonical camera axes
(X image-right, Y up, Z toward the camera; metres; hip-midpoint origin; joint order from the job),
observed (T,) — frames whose box was tracked (others were interpolated for GVHMR's sequence),
joints_flip (T, J, 3) — the same run on the horizontally mirrored video, mirrored back (flip test),
pelvis_world (T, 3) — GVHMR's gravity-aligned world trajectory (Y up), and manifest_json: what
actually ran (code commit, checkpoint sha256s, the device each stage used, versions, timings).
Progress: one JSON object per line on stdout ({"stage", "fraction"}); the last line is {"done": ...}.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
COCO17 = ("nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder", "left_elbow",
          "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle",
          "right_ankle")  # fmt: skip
# SMPL-X vertices (smplx.vertex_ids['smplx']) for the joints COCO-17 does not have
SMPLX_VERTS = {"left_heel": 8846, "right_heel": 8635, "left_toe": 5770, "right_toe": 8463}
CHECKPOINTS = {
    "gvhmr": "inputs/checkpoints/gvhmr/gvhmr_siga24_release.ckpt",
    "hmr2": "inputs/checkpoints/hmr2/epoch=10-step=25000.ckpt",
    "vitpose": "inputs/checkpoints/vitpose/vitpose-h-multi-coco.pth",
    "smplx_neutral": "inputs/checkpoints/body_models/smplx/SMPLX_NEUTRAL.npz",
}


def emit(**kw) -> None:  # noqa: ANN003
    print(json.dumps(kw), flush=True)


def sha256_cached(path: Path) -> str:
    """sha256 of a (large) checkpoint, cached next to it by size and mtime."""
    real = path.resolve()
    st = real.stat()
    side = real.with_name(real.name + ".sha256.json")
    try:
        c = json.loads(side.read_text())
        if c["size"] == st.st_size and c["mtime"] == st.st_mtime:
            return c["sha256"]
    except (OSError, ValueError, KeyError):
        pass
    h = hashlib.sha256()
    with open(real, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    digest = h.hexdigest()
    try:
        side.write_text(json.dumps({"size": st.st_size, "mtime": st.st_mtime, "sha256": digest}))
    except OSError:
        pass
    return digest


def write_clips(ffmpeg: str, video: Path, width: int, height: int, fps: float, indices: list[int], writers: dict) -> int:
    """Stream the given frame indices (a contiguous span, any stride) from the working video into the
    writers ("orig" as is, "flip" mirrored horizontally) without holding the clip in memory."""
    first, last = indices[0], indices[-1]
    wanted = set(indices)
    cmd = [ffmpeg, "-v", "error", "-ss", f"{max(0.0, first / fps - 0.5 / fps):.6f}", "-i", str(video), "-map", "0:v:0",
           "-frames:v", str(last - first + 1), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]  # fmt: skip
    size = width * height * 3
    done = 0
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for k in range(first, last + 1):
            buf = proc.stdout.read(size)  # type: ignore[union-attr]
            if len(buf) < size:
                break
            if k not in wanted:
                continue
            img = np.frombuffer(buf, np.uint8).reshape(height, width, 3)
            for name, w in writers.items():
                w.write_frame(img if name == "orig" else np.ascontiguousarray(img[:, ::-1]))
            done += 1
    finally:
        proc.kill()
        proc.wait()
    if done < len(indices):
        raise RuntimeError(f"decoded {done} of {len(indices)} frames from {video.name}")
    return done


def fill_boxes(boxes: list) -> tuple[np.ndarray, np.ndarray]:
    """(N, 4) boxes with gaps filled linearly (edges held) and the mask of tracked frames."""
    b = np.array([x if x is not None else [np.nan] * 4 for x in boxes], np.float64)
    observed = np.isfinite(b).all(axis=1)
    if not observed.any():
        raise RuntimeError("no tracked dancer box in this segment")
    idx = np.arange(len(b))
    for c in range(4):
        b[:, c] = np.interp(idx, idx[observed], b[observed, c])
    return b, observed


def main() -> None:  # noqa: PLR0915
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--gvhmr-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="auto", help="device for the ViT stages: auto | mps | cpu | cuda")
    ap.add_argument("--no-flip", action="store_true")
    ap.add_argument("--static-cam", action="store_true")
    ap.add_argument("--ffmpeg", default="ffmpeg")
    args = ap.parse_args()
    t_all = time.time()
    timings: dict[str, float] = {}

    root = Path(args.gvhmr_root).resolve()
    os.chdir(root)  # upstream resolves inputs/checkpoints/... relative to its checkout
    sys.path.insert(0, str(HERE))
    import mac_shim  # noqa: E402  (no-op where CUDA is available)
    import torch  # noqa: E402

    vit_dev = args.device
    if vit_dev == "auto":
        vit_dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    model_dev = "cuda" if torch.cuda.is_available() else "cpu"  # GVHMR on MPS hits a torch 2.3 MPS assertion
    mac_shim.set_device(vit_dev if mac_shim.ACTIVE else "cuda")

    from hmr4d.utils.geo.hmr_cam import estimate_K, get_bbx_xys_from_xyxy  # noqa: E402
    from hmr4d.utils.geo_transform import compute_cam_angvel  # noqa: E402
    from hmr4d.utils.net_utils import moving_average_smooth  # noqa: E402
    from hmr4d.utils.video_io_utils import get_writer  # noqa: E402

    job = json.loads(Path(args.job).read_text())
    if job.get("format") != "dancevision.motion3d-job/1":
        raise SystemExit(f"unsupported job format {job.get('format')}")
    v = job["video"]
    video = Path(args.data_dir) / v["path"]
    W, H, fps = int(v["width"]), int(v["height"]), float(v["fps"])
    frames, stamps, boxes = job["frames"], job["timestamps"], job["dancer_boxes"]
    stride = max(1, int(round(fps / 30.0)))  # GVHMR is trained at 30 fps
    sel = list(range(0, len(frames), stride))
    frames = [frames[i] for i in sel]
    stamps = [stamps[i] for i in sel]
    box_xyxy, observed = fill_boxes([boxes[i] for i in sel])
    N = len(frames)
    if N < 8:
        raise SystemExit("segment too short for GVHMR (needs at least 8 frames)")
    emit(stage="Reading frames", fraction=0.01)
    t = time.time()
    tmp = Path(tempfile.mkdtemp(prefix="dv_gvhmr_"))
    clip = {"orig": tmp / "orig.mp4", "flip": tmp / "flip.mp4"}
    passes = ["orig"] if args.no_flip else ["orig", "flip"]
    writers = {name: get_writer(str(clip[name]), fps=30, crf=17) for name in passes}
    try:
        write_clips(args.ffmpeg, video, W, H, fps, frames, writers)
    finally:
        for w in writers.values():
            w.close()
    timings["read_frames"] = round(time.time() - t, 2)

    bx = torch.from_numpy(box_xyxy).float()
    bx = moving_average_smooth(moving_average_smooth(bx, window_size=5, dim=0), window_size=5, dim=0)  # as upstream
    bbx = {"orig": bx}
    if "flip" in passes:
        fb = bx.clone()
        fb[:, 0], fb[:, 2] = W - bx[:, 2], W - bx[:, 0]
        bbx["flip"] = fb
    bbx_xys = {k: get_bbx_xys_from_xyxy(b, base_enlarge=1.2).float() for k, b in bbx.items()}
    devices: dict[str, str] = {}
    warnings: list[str] = []

    def frac(a: float) -> float:
        return round(0.05 + 0.85 * a, 3)

    # Stage cache (next to the output, keyed by the exact inputs): a failure in a late stage, or a retry,
    # resumes instead of recomputing the ViT stages.
    cache = Path(args.out).parent / (Path(args.out).stem + "_stages")
    key = hashlib.sha256(json.dumps({"job": job, "stride": stride, "passes": passes, "static": args.static_cam, "v": 1}, sort_keys=True).encode()).hexdigest()[:16]
    cache.mkdir(parents=True, exist_ok=True)
    meta_path = cache / f"{key}_devices.json"
    if meta_path.is_file():
        devices.update(json.loads(meta_path.read_text()))

    def cached(stage: str, name: str):  # noqa: ANN202
        p = cache / f"{key}_{stage}_{name}.pt"
        return torch.load(p, map_location="cpu") if p.is_file() else None

    def keep(stage: str, name: str, value) -> None:  # noqa: ANN001
        torch.save(value, cache / f"{key}_{stage}_{name}.pt")
        meta_path.write_text(json.dumps(devices))

    from hmr4d.utils.preproc import Extractor, SimpleVO, VitPoseExtractor  # noqa: E402

    # ViTPose-H 2D keypoints (both passes with one model load)
    emit(stage="ViTPose-H 2D keypoints", fraction=frac(0.0))
    t = time.time()
    kp2d = {n: v for n in passes if (v := cached("kp2d", n)) is not None}
    if len(kp2d) < len(passes):
        vp = VitPoseExtractor(tqdm_leave=False)
        devices["vitpose"] = str(next(vp.pose.parameters()).device)
        for i, name in enumerate(passes):
            if name not in kp2d:
                kp2d[name] = vp.extract(str(clip[name]), bbx_xys[name])
                keep("kp2d", name, kp2d[name])
            emit(stage="ViTPose-H 2D keypoints", fraction=frac(0.35 * (i + 1) / len(passes)))
        del vp
        gc.collect()
        if vit_dev == "mps":
            torch.mps.empty_cache()
    timings["vitpose"] = round(time.time() - t, 2)

    # HMR2 ViT-H image features
    emit(stage="HMR2 image features", fraction=frac(0.35))
    t = time.time()
    feats = {n: v for n in passes if (v := cached("feats", n)) is not None}
    if len(feats) < len(passes):
        ex = Extractor(tqdm_leave=False)
        devices["hmr2"] = str(next(ex.extractor.parameters()).device)
        for i, name in enumerate(passes):
            if name not in feats:
                feats[name] = ex.extract_video_features(str(clip[name]), bbx_xys[name])
                keep("feats", name, feats[name])
            emit(stage="HMR2 image features", fraction=frac(0.35 + 0.3 * (i + 1) / len(passes)))
        del ex
        gc.collect()
        if vit_dev == "mps":
            torch.mps.empty_cache()
    timings["hmr2"] = round(time.time() - t, 2)

    # Camera rotation: SimpleVO on the original video (the mirrored video's rotation is its mirror image)
    emit(stage="Camera motion (SimpleVO)" if not args.static_cam else "Static camera", fraction=frac(0.65))
    t = time.time()
    if args.static_cam:
        R_w2c = torch.eye(3).repeat(N, 1, 1)
        camera = "static (identity rotation)"
    else:
        R_w2c = cached("camera", "orig")
        camera = "SimpleVO (sift, scale 0.5, step 8)"
        if R_w2c is None:
            try:
                traj = SimpleVO(str(clip["orig"]), scale=0.5, step=8, method="sift", f_mm=None).compute()
                R_w2c = torch.from_numpy(traj[:, :3, :3]).float()
                keep("camera", "orig", R_w2c)
            except Exception as e:  # noqa: BLE001 — upstream SimpleVO crashes when no two-view pose is found
                R_w2c = torch.eye(3).repeat(N, 1, 1)
                camera = f"static (SimpleVO found no camera pose: {type(e).__name__}; camera assumed static)"
                warnings.append("SimpleVO could not estimate the camera motion; the camera was assumed static "
                                "(body joints are unaffected; the floor trajectory assumes a fixed camera).")  # fmt: skip
                emit(stage="Camera motion: SimpleVO failed, static camera assumed", fraction=frac(0.7), warning=str(e)[:200])
    M = torch.diag(torch.tensor([-1.0, 1.0, 1.0]))
    R = {"orig": R_w2c, "flip": M @ R_w2c @ M}
    timings["camera"] = round(time.time() - t, 2)

    # GVHMR network + SMPL-X (CPU on Macs)
    emit(stage="GVHMR network", fraction=frac(0.75))
    t = time.time()
    import hmr4d.model.gvhmr.gvhmr_pl_demo  # noqa: E402,F401  (registers the "gvhmr_pl_demo" model config, as upstream's demo does)
    import hydra  # noqa: E402
    from hmr4d.configs import register_store_gvhmr  # noqa: E402
    from hmr4d.utils.smplx_utils import make_smplx  # noqa: E402
    from hydra import compose, initialize_config_module  # noqa: E402

    with initialize_config_module(version_base="1.3", config_module="hmr4d.configs"):
        register_store_gvhmr()
        cfg = compose(config_name="demo", overrides=["video_name=dancevision", f"static_cam={args.static_cam}", "verbose=False", "use_dpvo=False"])
    mac_shim.set_device(model_dev if mac_shim.ACTIVE else "cuda")
    model = hydra.utils.instantiate(cfg.model, _recursive_=False)
    model.load_pretrained_model(cfg.ckpt_path)
    model = model.eval().to(model_dev)
    devices["gvhmr"] = str(next(model.parameters()).device)
    K = estimate_K(W, H).repeat(N, 1, 1)
    smplx_full = make_smplx("supermotion").to(model_dev)
    coco17 = make_smplx("supermotion_coco17").to(model_dev)
    devices["smplx"] = model_dev
    names = job["result"]["joints"]
    out: dict[str, np.ndarray] = {}
    vids = list(SMPLX_VERTS.values())
    for name in passes:
        data = {"length": torch.tensor(N), "bbx_xys": bbx_xys[name], "kp2d": kp2d[name], "K_fullimg": K,
                "cam_angvel": compute_cam_angvel(R[name]), "f_imgseq": feats[name]}  # fmt: skip
        with torch.no_grad():
            pred = model.predict(data, static_cam=args.static_cam)
            inc = {k: v.to(model_dev) for k, v in pred["smpl_params_incam"].items()}
            j17 = coco17(**inc).cpu().numpy()  # (N, 17, 3) OpenCV camera: x right, y down, z forward
            verts = smplx_full(**inc).vertices[:, vids].cpu().numpy()  # (N, 4, 3)
            if name == "orig":
                glob = {k: v.to(model_dev) for k, v in pred["smpl_params_global"].items()}
                out["pelvis_world"] = smplx_full(**glob).joints[:, 0].cpu().numpy().astype(np.float32)
        by_name = {n: j17[:, i] for i, n in enumerate(COCO17)} | {n: verts[:, i] for i, n in enumerate(SMPLX_VERTS)}
        J = np.stack([by_name[n] for n in names], axis=1)  # (N, J, 3)
        J = J * np.array([1.0, -1.0, -1.0])  # OpenCV camera -> X right, Y up, Z toward the camera
        J = J - (J[:, names.index("left_hip")] + J[:, names.index("right_hip")])[:, None] / 2  # hip-midpoint origin
        if name == "flip":  # mirror back: x -> -x, left <-> right
            J = J * np.array([-1.0, 1.0, 1.0])
            swap = [names.index(n.replace("left_", "\0").replace("right_", "left_").replace("\0", "right_")) for n in names]
            J = J[:, swap]
        out["joints" if name == "orig" else "joints_flip"] = J.astype(np.float32)
    timings["gvhmr_smplx"] = round(time.time() - t, 2)

    # Manifest: what actually ran
    emit(stage="Writing the result", fraction=frac(0.98))
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root, capture_output=True, text=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    import pytorch3d  # noqa: E402

    manifest = {
        "engine": "gvhmr",
        "id": "gvhmr",
        "name": "GVHMR (SIGGRAPH Asia 2024)",
        "code": {"repo": "https://github.com/zju3dv/GVHMR", "commit": commit, "upstream_files_modified": dirty,
                 "device_shim": "mac_shim.py (CUDA calls redirected)" if mac_shim.ACTIVE else None},
        "checkpoints": {k: {"file": Path(p).name, "sha256": sha256_cached(root / p)} for k, p in CHECKPOINTS.items()},
        "devices": devices,
        "versions": {"python": platform.python_version(), "torch": torch.__version__, "pytorch3d": pytorch3d.__version__},
        "camera": camera,
        "warnings": warnings,
        "boxes": "DanceVision Thorough tracking of the selected dancer (gaps interpolated, smoothed as upstream)",
        "joints": "COCO-17 from SMPL-X (GVHMR regressor) + SMPL-X heel/big-toe vertices; camera axes; hip-centred",
        "flip_test": "flip" in passes,
        "frames": N,
        "stride": stride,
        "observed_fraction": round(float(observed.mean()), 4),
        "timings_s": {**timings, "total": round(time.time() - t_all, 2)},
        "ran_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host": platform.machine(),
    }  # fmt: skip
    dst = Path(args.out)
    part = dst.with_name(dst.stem + ".part.npz")
    np.savez_compressed(part, timestamps=np.asarray(stamps, np.float64), frame_indices=np.asarray(frames, np.int64),
                        observed=observed, manifest_json=np.frombuffer(json.dumps(manifest).encode(), np.uint8), **out)  # fmt: skip
    part.replace(dst)
    for f in clip.values():
        f.unlink(missing_ok=True)
    tmp.rmdir()
    emit(done=True, frames=N, seconds=manifest["timings_s"]["total"], devices=devices)


if __name__ == "__main__":
    main()
