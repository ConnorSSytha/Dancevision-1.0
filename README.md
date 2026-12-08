# DanceVision

Local-first choreography comparison. Upload a reference choreography video and a video of
yourself dancing it, trim both to the same section, and DanceVision runs real pose estimation
(MediaPipe, on your CPU), pairs up matching movements, and shows both videos side by side with
skeleton overlays and measured, confidence-rated differences. Everything stays on your computer.

> **Release 0.1 — first usable workflow.** See [What works](#what-works-in-this-release) and
> [Not in this release](#not-in-this-release).

## Quick start (macOS)

```bash
./scripts/setup.sh     # once: Python venv, frontend packages, MediaPipe pose models (46 MB download)
./start.sh             # then open http://127.0.0.1:8000
```

`./start.sh` checks prerequisites, builds the web UI if needed, starts the server, waits until it
answers, prints the URL, and stops everything cleanly on Ctrl-C. `./start.sh --open` also opens
the browser; `./start.sh --dev` runs the API with auto-reload plus the Vite dev server
(http://127.0.0.1:5173). `make start` / `make dev` do the same.

Manual equivalent:

```bash
cd frontend && npm run build && cd ..                       # build the UI once
cd backend && .venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
# development instead: backend with --reload, and in another terminal: cd frontend && npx vite
```

## Requirements

| | Tested | Notes |
|---|---|---|
| OS | macOS 15 (Apple M1, 8 GB) | Linux should work (not tested here) |
| Python | 3.11.18 | 3.11+ required. Homebrew Python needs its `sqlite` dependency (`brew install sqlite` if `import sqlite3` fails) |
| FFmpeg / ffprobe | 7.1.1 | `brew install ffmpeg` |
| Node.js | 24.20 | 22+; only needed to build the UI |
| Disk | ~0.7 GB venv + ~0.4 GB node_modules + 45 MB models | plus your videos |

Core Python packages (`backend/requirements.txt`): FastAPI, SQLAlchemy/SQLite, NumPy, SciPy,
OpenCV, MediaPipe 1.2. `./scripts/setup.sh --with-advanced` additionally installs PyTorch,
Transformers and ONNX Runtime for backends planned for later releases (not used by 0.1).

## What works in this release

**Projects & persistence.** Create, list, rename and delete projects. Projects, videos, trims,
dancer selections, pose analyses and comparisons are stored locally (SQLite metadata + files in
`data/`) and survive restarts. Deleting a project or video removes its rows *and* files.

**Video upload and processing.** Drag-and-drop or browse (MP4, MOV, M4V, WEBM, MKV, AVI). Upload
progress, then live processing progress. FFmpeg creates a *working copy* used for playback and
analysis: H.264, constant frame rate (variable-rate phone/browser videos are converted), first frame
at t = 0 with audio sync preserved, phone rotation applied, longest side ≤ 1920 px, keyframes every
second for fast seeking. The original file is kept untouched. Failed, cancelled or interrupted
processing shows the reason and a **Retry processing** button; partial files are never left behind.

**Practice pair.** The project page shows the reference and your take side by side in two
equal-size video areas that use the page width (stacked at full width on narrow screens, where the
sidebar becomes a menu); every frame is shown whole at its own aspect ratio. Other takes, uploads,
trims and dancer selection stay on the page; pick which take is in the pair.

**Playback and trimming.** Seekable playback (HTTP range requests), frame stepping (`,` `.`),
speed control, mirror, loop of the trimmed range. Trim with draggable handles, the playhead or typed
times; trims are saved and only the trimmed range is analyzed.

**Dancer selection.** Pause on a frame where the dancer stands apart from others and drag a box;
the box is a draft (kept in video pixels) until you **Save selection** — you can enlarge either video
and collapse it again without losing the playhead, the saved selection or the box being drawn. The
analysis follows that dancer. Without a selection it only accepts frames where exactly one person is
visible.

**Standard Analysis.** MediaPipe Pose Landmarker (Full by default) on the **CPU**, IMAGE
mode, every frame (up to 30 fps), no temporal smoothing of stored predictions. For each frame:
33 landmarks in working-video pixels with visibility, mapped to a 21-joint canonical skeleton, plus
MediaPipe's *estimated* 3D world landmarks (stored, not used for feedback in 0.1). Tracking of the
selected dancer: crop search around the predicted position, neighbours blanked out for the
detector, and a clothing-colour check so a dancer crossing in front is not mistaken for the
selected one. Frames where the dancer is **lost** or **ambiguous** are left as gaps — never guessed —
and listed with reasons. Results are cached (same video + trim + selection + model → reused).

**Thorough Analysis (opt-in).** The checkbox next to "Analyze & compare" runs **MediaPipe Heavy**
on every frame in the two trimmed working videos at their own frame rates, including above 30 fps.
When the dancer was selected with a box, **SAM 2** (local SAM 2.1 Tiny)
first follows the dancer with a segmentation mask (sampled at ~5 Hz; sudden jumps in the mask's
position or size and losses are flagged) and guides a padded MediaPipe crop that keeps all original
pixels, so a mask error cannot erase hands or feet. A track box that keeps hidden legs, then a
**Recovering weak spans** stage uses Heavy again on wider crops or the full frame. It requires
evidence of dancer identity and withholds uncertain joint measurements. MediaPipe tracking guides
the run when SAM 2 or a dancer box is unavailable. The Studio displays the model and device that
ran for each video. When Heavy is missing, the comparison form explains the missing weights and
offers Standard Analysis with Full. [Thorough model benchmark](docs/ANALYSIS_METHODS.md#thorough-model-benchmark)

**SAM 3 dancer tracker (opt-in, NVIDIA CUDA only).** Under Thorough analysis, *Dancer tracker* offers
Meta's **SAM 3** next to the default SAM 2.1. SAM 3 runs in its own environment (official code and the
gated `facebook/sam3` checkpoint, pinned — see [docs/MODELS.md](docs/MODELS.md#sam-3-dancer-tracker-opt-in-manual-cuda)),
its masks guide the same Heavy pipeline, and an identity gate verifies your selected dancer before a
track resumes after an exit, occlusion or crossing; unverified stretches stay gaps or ask for a new box.
On this Mac (no CUDA) the option is shown as unavailable with what is missing; a SAM 3 request falls
back to SAM 2.1 with Heavy and records why. [Tracker benchmark](docs/ANALYSIS_METHODS.md#tracker-benchmark-sam-21-vs-sam-3-with-heavy)

**Comparison.** "Analyze & compare" runs both analyses, then
* pairs matching movements with constrained dynamic time warping on body-relative 2D limb
  directions (tolerates different speeds; tests mirrored dancing automatically). With matching
  audio it compares only the part of the music both trims cover; without audio, trims that start on
  different moves are paired by the movement itself;
* measures 2D joint angles (arm height, elbow bend, leg lift, knee bend, torso tilt) and limb
  directions only on frames where **both** poses — and the alignment — are reliable, and reports
  coverage per body region;
* produces findings only for differences that are large and consistent for ≥ 1 s, each with the
  measured values, confidence and plain-language reasons, and a practice range;
* reports **timing only when there is a defensible timing baseline** and enough reliable pose at
  the expected musical moments (≥ 1 s and 25 % of the compared stretch): the same recording uploaded
  twice (identical original file → synced exactly by source timestamps on the part both trims
  cover), a confident match of the two videos' audio (the same music), or an offset you confirmed.
  When the music match is **ambiguous** (other offsets fit almost as well), the Studio previews the
  strongest candidate and asks you to **Confirm music sync** — audition each candidate, confirm one
  in a click, or fine-tune it by marking the same beat in both clips.

**Comparison Studio.** Side-by-side synchronized playback in two equal-size areas with **one
playback bar** below them: play/pause, seek, frame steps, loop, speed and mirroring act on both
videos through the active sync (matched movement, or the music clock when timing is known). Your
video follows the reference — it plays, pauses and seeks with it, at any speed.
**Music sync** shows how the videos are synchronised (or why not); for separate takes with
ambiguous music you mark the same beat in both clips, preview the offset (nothing is saved), adjust
it frame by frame and save it — the comparison is re-computed in the background and the previous
result stays at the same link until the new one is saved (or if that fails).
**8-counts.** Under the timeline, the reference is laid out in 8-count sections built from eight
musical beats each — beats suggested from the reference audio when they are reliable (so sections
follow tempo changes), or an even spacing from Count 1 and a second beat you mark. Place or drag
Count 1 and the second beat, add, drag and rename your own choreography markers; click a section to
put both videos at its start (by the confirmed music sync), loop it, and see the reliable findings
inside it. The layout is saved with the comparison.
**Fix tracking here.** Click a tracking gap on the timeline, mark the dancer on a nearby frame, and
DanceVision tracks that part again forward and backward from it (Thorough, with SAM 2 when available)
into a separate repaired analysis — the original stays and can be used again. Very short gaps of the
same dancer are bridged by a dashed, labelled estimate during playback only; estimates and uncertain
joints never count in scores or feedback.
**Try this next** picks one well-supported difference (confidence ≥ 70 %, pose reliable in both
videos for ≥ 60 % of the moment, comparable camera views) with when it happens, the measured values
and units, and one concrete adjustment; **Replay this moment** loops it in both videos. When nothing
qualifies it says why and still offers the replay. **Record another take** uploads a new video from
the Studio and compares it with the same reference as a separate comparison linked to this one; that
comparison then shows whether the practised feature got closer to the reference — on the same
feature, side, units and reference interval, using only samples where the reference and both takes
are reliable, and with no judgment when that shared coverage is too small. Pose overlays show the pose of
the exact frame on screen and disappear where the dancer was not tracked (with a badge saying why),
and a timeline with
findings, pose-coverage gaps, per-limb difference strips and the timing-error line (when
available). The page also has a findings list with "Replay" (loops the section at 0.5× or 0.75×),
a feature chart and a region table. Every comparison is saved and reopens by URL.

**Precision 3D (opt-in, estimated).** In the Studio, once the music sync is confirmed (or the audio
match is confident), *Run Precision 3D* re-analyses both videos with Thorough tracking and the
MediaPipe Heavy model (plus a mirrored "flip test" of every frame), then compares knee bend, elbow
extension, torso lean, landing depth, forward reach, step depth and torso/hip turn at each count on
the music clock. It shows one correction — 8-count and count, body part, direction, a *Loop this
count* button — a 3D replay of both dancers from a common virtual angle that follows the playhead,
and which measurements are reliable enough for numbers in these camera views. GVHMR/WHAM are not
available (licence-gated SMPL body models); see docs/ANALYSIS_METHODS.md.
**Precision 3D with GVHMR (optional engine).** The Precision 3D panel can also run
[GVHMR](https://github.com/zju3dv/GVHMR) (SIGGRAPH Asia 2024) instead of MediaPipe — world-grounded
SMPL-X motion, gravity-aligned, with camera rotation from SimpleVO — on the same frames and the same
tracked dancer boxes. It runs in its own isolated environment (`data/engines/gvhmr`, Python 3.10,
torch 2.3.0; never the app's environment) through `backend/engines/gvhmr/worker.py`; MediaPipe results
are kept separately (`precision3d.json` vs `precision3d_gvhmr.json`). Setup: `scripts/setup_gvhmr.sh`,
then download yourself (licence-gated, non-commercial research use):
SMPL-X — smpl-x.is.tue.mpg.de → "SMPL-X v1.1 (NPZ+PKL, 830 MB)" (`models_smplx_v1_1.zip`, use
`models/smplx/SMPLX_NEUTRAL.npz` → `data/models/body_models/smplx/`); SMPL — smpl.is.tue.mpg.de →
"version 1.1.0 for Python 2.7 (female/male/neutral, 300 shape PCs)" (`SMPL_python_v.1.1.0.zip`,
`basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl` → `data/models/body_models/smpl/SMPL_NEUTRAL.pkl`); and
from GVHMR's Google Drive folder `gvhmr_siga24_release.ckpt`, `hmr2/epoch=10-step=25000.ckpt`,
`vitpose-h-multi-coco.pth` → `data/models/gvhmr/{gvhmr,hmr2,vitpose}/`. On Apple Silicon upstream code
runs unmodified through `backend/engines/gvhmr/mac_shim.py` (it hard-codes CUDA): ViTPose-H and HMR2 on
the GPU (MPS), the GVHMR network and SMPL-X on the CPU (torch 2.3's MPS backend asserts in it). On a
Linux/NVIDIA machine the same worker runs on CUDA with the official wheels (the shim does nothing).
**System page.** Detected hardware, model status (a device counts only after a real warm-up
inference succeeded), model files, storage use, privacy facts. Light/dark theme.

## Not in this release

Webcam recording / Practice Studio · multi-person (group) tracking · SAM 2 segmentation ·
RTMPose · SAM 3D Body · GVHMR / WHAM (need the licence-gated SMPL body models) · GPU
acceleration · beat/count labels · progress-over-time charts. The API reports these backends as
unavailable with the reason; the UI does not offer them. See [docs/ROADMAP.md](docs/ROADMAP.md).

## What runs on this hardware (Apple M1, 8 GB)

| Component | Runs on | Verified by |
|---|---|---|
| MediaPipe Pose Landmarker (lite/full/heavy) | **CPU** (XNNPACK) | warm-up validation + real inference in tests and the browser run |
| FFmpeg transcoding | CPU (libx264) | ingest tests incl. 121 s 1080p WebM |
| GPU (MPS / Core ML / MediaPipe GPU delegate) | **not used** | detected and shown as "not used in this release" |

## Measured on this machine

All numbers are measured, not estimated.

| Measurement | Result |
|---|---|
| MediaPipe accuracy vs. human annotations, PCK@0.2 (99 COCO val images, 12 limb/torso joints) | lite **0.789** · full **0.855** · heavy **0.884** |
| MediaPipe latency per image, full frame (median) | lite 20 ms · full 26 ms · heavy 77 ms |
| Pose analysis throughput, full model, incl. decoding and tracking | ≈ 20 frames/s (1080p) · ≈ 30 frames/s (720p) |
| Whole "Analyze & compare" for two 5 s clips (2 analyses + alignment + feedback) | ≈ 11–13 s (comparison step itself 0.6 s) |
| Ingest of a 121 s 1080p VP9 WebM → working H.264 | 21 s |
| Synchronized playback, performance vs. matched position | ≤ 36 ms drift (browser test) |
| Audio sync offset recovery (true offset −0.60 s) | −0.59 s (correlation 0.86) |

Details and caveats: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Tests

```bash
make test             # backend fast suite + frontend unit tests
make test-models      # real MediaPipe inference + end-to-end comparisons on real dance footage
make typecheck build  # TypeScript check + production build
make lint
# Browser end-to-end (headless Google Chrome), against a running ./start.sh:
cd frontend && node e2e/run.mjs setup && node e2e/run.mjs compare
```

`make test-models` and the browser test need the openly licensed sample clips:
`backend/.venv/bin/python scripts/fetch_samples.py` (Wikimedia Commons; attribution is written to
`data/samples/ATTRIBUTION.md`). The browser driver has four phases (`setup`, `persisted`,
`compare`, `reopen`); restart the app between `setup`/`persisted` and `compare`/`reopen` to test
persistence. Precision 3D: `cd backend && .venv/bin/python -m pytest -q -s tests/test_e2e_pipeline.py
-k precision3d` (real Thorough + Heavy inference and the flip test on two zero-difference controls, a
brief occlusion and changes injected at a known count; ≈ 7 min on an M1) and, in the browser,
`node e2e/run.mjs precision3d` then — after a restart — `node e2e/run.mjs precision3d reopen`.

## Troubleshooting

* **`./start.sh` says the Python environment is missing** → run `./scripts/setup.sh`.
* **"Python cannot load its SQLite library"** (Homebrew Python) → `brew install sqlite`.
* **Port 8000 already in use** → another DanceVision (or program) is running; stop it, or
  `DANCEVISION_PORT=8010 ./start.sh`.
* **"Pose model unavailable"** → `make models` (downloads the MediaPipe models once).
* **A video fails to process** → the error says why; re-export it as MP4 (H.264) if FFmpeg cannot
  read it, then use **Retry processing** or upload again.
* **Many gaps / "dancer not found"** → draw the dancer box on a clear frame inside the trim, and
  trim to a section where the dancer is not hidden behind others. Small dancers in wide shots are
  harder; a closer camera helps.
* **"Timing feedback omitted"** → the two videos have no matching audio (or one has none). Pose
  differences are still measured; timing needs a shared reference.
* Data lives in `data/` (override with `DANCEVISION_DATA_DIR`). Logs are printed by `./start.sh`.
* **Stopping**: Ctrl-C in the terminal running `./start.sh` stops everything; running jobs end as
  *interrupted* and can be retried. If it was started in the background (e.g.
  `nohup ./start.sh > data/dancevision.log 2>&1 &`), stop it with `pkill -TERM -f "bash ./start.sh"` (a background launch ignores Ctrl-C/SIGINT).

## Privacy

The server binds to 127.0.0.1 and sends nothing anywhere. The only network access is downloading
model files when you run setup / `make models`. The MediaPipe library contains Google usage-logging
code paths; DanceVision itself sends no video, pose or usage data. See [docs/PRIVACY.md](docs/PRIVACY.md).

## Limitations (0.1)

* Measurements are **2D image-plane angles**: comparable only when both videos are filmed from a
  similar angle (a warning is shown when the estimated camera angles differ). No depth/forward-back
  analysis, no chest isolation / body-roll analysis yet.
* Tracking assumes the selected dancer is **isolated**: when someone crosses in front, those
  frames become gaps; after a long occlusion the dancer is re-acquired only near the last seen spot.
  Dancers in identical clothing cannot be told apart during crossings (the frames are then gaps or
  ambiguous, not guessed).
* MediaPipe misses small people in wide shots; the dancer should fill a reasonable part of the frame.
* Timing feedback requires the same music in both videos (or manual sync); beat/count labels are not
  implemented.
* CPU only; analysis runs at ≈ 20–30 frames per second, so long videos take proportionally longer.

## Repository

```
backend/   FastAPI app (app/), tests (tests/)      frontend/  React + TypeScript UI, e2e/ browser test
scripts/   setup, models, samples, benchmarks      docs/      architecture, data formats, methods
start.sh   one-command launcher                    data/      local data (git-ignored)
```

Docs: [ARCHITECTURE](docs/ARCHITECTURE.md) · [DATA_FORMATS](docs/DATA_FORMATS.md) ·
[ANALYSIS_METHODS](docs/ANALYSIS_METHODS.md) · [MODELS](docs/MODELS.md) ·
[BENCHMARKS](docs/BENCHMARKS.md) · [PRIVACY](docs/PRIVACY.md) · [ROADMAP](docs/ROADMAP.md)
