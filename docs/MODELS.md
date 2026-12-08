# Models

> **Release 0.1 uses only MediaPipe Pose Landmarker (CPU).** `make models` downloads the three
> MediaPipe variants (45 MB). The other entries below are catalogued for planned releases; their
> weights are downloaded only on request (`scripts/download_models.py <asset_id>`), and the API
> reports their backends as "planned for a later release".

DanceVision treats every ML model as a replaceable backend (`app/vision/registry.py`). Weights
live in `data/models/` and are catalogued, with pinned URLs, sizes and SHA-256 hashes, in
`backend/app/vision/assets.py`. Download them from the **System** page (Model files) or with
`make models` (`scripts/download_models.py`). After that, DanceVision runs fully offline.

| Backend id | Model | Provides | Default | License | Size |
|---|---|---|---|---|---|
| `mediapipe_pose` | MediaPipe Pose Landmarker lite / **full** / heavy (float16, v1) | 33 landmarks: 2D + estimated 3D "world" coordinates, visibility | ✔ (basic path) | Apache-2.0 | 5.8 / 9.4 / 30.7 MB |
| `rtmpose` | RTMPose-m, Body7, Halpe-26 (body + heels + toes), 256×192, ONNX | 2D keypoints (top-down, needs person boxes) | optional | Apache-2.0 | 52 MB |
| `yolox_detector` | YOLOX-tiny (Human-Art) ONNX; YOLOX-m optional | person boxes for top-down pose | optional | Apache-2.0 | 19 / 94 MB |
| `sam2` | Meta SAM 2.1 Hiera-Tiny (Small optional), Hugging Face Transformers format | promptable video segmentation of the selected dancer | optional | Apache-2.0 | 156 / 184 MB |
| `sam3` | Meta SAM 3 (official code + `facebook/sam3` `sam3.pt`), own environment | opt-in Thorough dancer tracker (masks + identity gate) | opt-in, manual, **Linux + NVIDIA CUDA only** | SAM License (gated) | 3.45 GB |
| `sam3d_body` | Meta SAM 3D Body (DINOv3-H+ 840M or ViT-H 631M) | 3D body mesh + 70 keypoints | optional, manual | SAM License (gated) | multi-GB |

Notes
* **SAM 2 source.** We use Meta's official SAM 2.1 weights through the Hugging Face Transformers
  implementation (`facebook/sam2.1-hiera-*`), which supports frame-by-frame streaming so memory
  stays bounded on 8 GB machines. (The PyPI package called `sam2` is *not* Meta's — do not install it.)
* **RTMPose confidence** values are SimCC maxima, not calibrated probabilities; DanceVision maps
  them to 0–1 with a documented monotonic calibration (recorded in each analysis's metadata).
* **Skeletons differ.** Each backend's native keypoints are preserved in `pose.npz` (`raw__*`)
  and mapped to the canonical 21-joint skeleton only where the anatomical meaning matches
  (`app/vision/pose/skeleton.py`, `MAPPING_NOTES`). Compare takes analysed with the same backend
  when possible; mixed-backend comparisons are flagged with lower reliability.

## SAM 3 dancer tracker (opt-in, manual, CUDA)

SAM 3 is an opt-in alternative to SAM 2.1 for the mask tracker of **Thorough Analysis**: it follows the
dancer you selected with a box, its masks guide the crops of MediaPipe **Heavy** (unchanged: every frame,
original pixels, Heavy retries), and an identity gate verifies the dancer against your selection before
a track resumes after an exit, an occlusion or a crossing (`backend/app/vision/identity_gate.py`). SAM 2.1
stays the default and the fallback: a SAM 3 request that cannot run SAM 3 uses SAM 2.1 (Heavy and the
gate stay) and records why in `quality.recovery.tracker_fallback_reason` and the job's warnings/result.

**Pinned upstream** (keep in sync: `backend/app/vision/sam3_engine.py`, `scripts/setup_sam3.sh`)

| | Pin |
|---|---|
| Code | <https://github.com/facebookresearch/sam3> at `31cb7e624e4fe95301b1be1d4e809111593d2e45` (main, 2026-11-17; package `sam3` 0.1.0) |
| Checkpoint | `facebook/sam3` (Hugging Face, gated) revision `3c879f39826c281e95690f02c7821c4de09afae7`, file `sam3.pt`, 3,450,062,241 bytes, sha256 `9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e` |
| Runtime | Linux + NVIDIA GPU with CUDA 12.6+ (upstream requirement), Python 3.12, `torch==2.10.0` + torchvision from the CUDA 12.8 wheel index (upstream's install command), plus `psutil`, `setuptools<81`, `einops`, `scipy`, `opencv-python-headless`, `scikit-image` (imported by the tracker path, not all declared upstream) |
| API used | the upstream "SAM 3 for SAM 2 video tasks" example: `build_sam3_video_model()` → `.tracker` with the detector backbone → `init_state` (JPEG folder) → `add_new_points_or_box` (one box) → `propagate_in_video` forward and `reverse=True` |
| Licence | **SAM License** (Meta, 2025-11-19): use, reproduction, modification and distribution allowed; redistribution must include the licence; publications must acknowledge SAM; trade-control and use restrictions (no ITAR/military uses); no warranty. The checkpoint is gated: request access on Hugging Face. |

**Isolation.** The app never imports SAM 3. `backend/engines/sam3/worker.py` runs under
`data/engines/sam3/.venv` (Python 3.12) as a subprocess on JPEG copies of the ~5 Hz mask samples, and
returns masks, boxes and object scores in an npz with a run record (upstream commit, checkpoint sha256,
torch/CUDA versions, GPU, timings) that becomes `quality.recovery.tracker_runtime`. The environment, the
code checkout, `data/models/sam3/sam3.pt` and Hugging Face credentials (your own `hf auth login`) all live
outside Git (`data/` is gitignored).

**This Mac.** Apple Silicon has no CUDA, and the upstream tracker calls `.cuda()`, uses CUDA bf16 autocast
and imports Triton. `make sam3-check` reports exactly that; the System page and the tracker choice show it
as unavailable, and real SAM 3 inference is **unverified** here until a CUDA machine passes the smoke test.

### Reproducible CUDA smoke test
On a Linux machine with an NVIDIA GPU (driver for CUDA 12.6+, ~12 GB free disk, `uv`, `git`, `ffmpeg`):
1. Clone the repository at this branch and set up the app: `./scripts/setup.sh`, then `make samples`.
2. Request access at <https://huggingface.co/facebook/sam3>, run `hf auth login` (your token stays in
   your Hugging Face config), then
   `hf download facebook/sam3 sam3.pt config.json --revision 3c879f39826c281e95690f02c7821c4de09afae7 --local-dir data/models/sam3`.
3. `make sam3-check` — every line ✓.
4. `make sam3-setup` — creates the environment, checks out the pinned commit, verifies the checkpoint
   sha256 and probes the GPU into `data/engines/sam3/runtime.json`.
5. `make sam3-smoke` — one real SAM 3 run through DanceVision's own runner on the hand-labeled Hiplet
   group clip (the selected dancer exits at frames 51–55 and returns at 59–72). It writes
   `data/benchmarks/sam3/smoke/sam3_masks.png` (mask sheet) and prints the run record; PASS requires the
   anchor mask to overlap the drawn box (IoU ≥ 0.3) and masks on ≥ 60 % of the samples, and marks the
   runtime verified (`smoke_test_passed`, shown on the System page).
6. Compare with SAM 2.1 on the same clips: `make benchmark-trackers` (results in
   `data/benchmarks/sam3/latest/results.json`; see docs/ANALYSIS_METHODS.md → Tracker benchmark).
7. In the app: Analyze & compare → Thorough analysis → Dancer tracker → SAM 3. The Studio's tracking tab
   shows the tracker that actually ran, its device, identity re-checks and any fallback reason.

## SAM 3D Body (optional, manual)
> **Planned — not part of release 0.1.** The adapter is not shipped yet; the steps below describe
> the intended setup so the weights can be prepared in advance.

SAM 3D Body reconstructs a full-body mesh from a single image. As of its upstream release the
inference code moves tensors to CUDA unconditionally, so it **requires an NVIDIA GPU** and
cannot run on Apple Silicon or CPU.

Intended setup on a CUDA machine:
1. Install the upstream package into `backend/.venv` following
   <https://github.com/facebookresearch/sam-3d-body/blob/main/INSTALL.md> (PyTorch with CUDA,
   its listed dependencies; detectron2 / MoGe are optional because DanceVision supplies the
   person box from its own tracking).
2. Request access to `facebook/sam-3d-body-dinov3` (or `-vith`) on Hugging Face, log in, then:
   `hf download facebook/sam-3d-body-dinov3 --local-dir data/models/sam3d_body/sam-3d-body-dinov3`
   (must contain `model.ckpt`, `model_config.yaml`, `assets/mhr_model.pt`).
3. Once the adapter ships: restart DanceVision, re-validate models on the System page, and choose
   "SAM 3D Body" as the 3D backend for an analysis.

## Adding or upgrading a model
1. Add a `ModelAssetSpec` to `MODEL_ASSETS` (pinned URL, size, sha256, license).
2. Implement a `ManagedBackend` subclass: lazy imports, `check_installed`, `candidate_devices`,
   `_validate_on` (a real warm-up inference), `_load`, `_unload`.
3. Register it in `app/vision/backends.py`. Output must be mapped into a `PoseSequence` via a
   skeleton mapping in `skeleton.py`; keep native outputs in `raw`.
4. Bump `POSE_PIPELINE_VERSION` in `app/core/config.py` if cached analyses should be recomputed.
