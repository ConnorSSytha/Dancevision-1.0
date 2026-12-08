# DanceVision architecture

DanceVision is a local-first web application: a **FastAPI** backend (Python 3.11) that does all
video processing, computer vision and motion analysis, and a **React + TypeScript** frontend
(Vite, Tailwind CSS v4, React Three Fiber) served from the same machine. Nothing leaves the
computer except user-triggered model downloads.

```
Browser (React SPA) ──REST /api/*──► FastAPI ──► services / vision / analysis
        ▲                               │
        └──── WebSocket /api/ws ◄── JobManager (persistent background jobs)
                                        │
             SQLite (metadata)  +  data/ (videos, pose arrays, masks, results, models)
```

## Repository layout (release 0.1)

```
start.sh                    one-command launcher (prod: UI+API on :8000; --dev: API + Vite :5173)
backend/
  app/
    main.py                 app factory: lifespan (DB, job runner, handlers, startup checks), errors, SPA
    core/                   config.py (env settings), errors.py (AppError family), hardware.py
    database/               session.py (SQLite/WAL), models.py (ORM)
    schemas/                Pydantic API models — the single source of truth for TS types
    api/                    routers: projects, videos, analyses, comparisons, progress, system,
                            settings, jobs, ws (WebSocket job events)
    services/               jobs.py (JobManager), ingest.py (ingest_video job), media.py (ffprobe/
                            ffmpeg), frames.py (frame-accurate decoding), storage.py (paths, safe
                            deletion), serializers.py, preferences.py, job_handlers.py
    vision/
      registry.py           ManagedBackend base + BackendRegistry (load/unload/validate/devices)
      backends.py           registers shipped backends; lists planned ones as unavailable
      assets.py             model weight catalog + downloader (pinned URLs + sha256)
      pose/                 skeleton.py (canonical DV21), sequence.py (PoseSequence),
                            mediapipe_backend.py, tracking.py (selected-dancer tracking),
                            quality.py (coverage, gaps, warnings)
      pipeline.py           pose_analysis job
      analysis_service.py   create/reuse (cache) analyses
      jobs.py               pose_analysis / validate_models / download_model handlers
    analysis/
      signal.py             masking, spike removal, gap filling, One Euro filter
      features2d.py         2D angles, body-relative limb directions, resampling
      audio.py              audio onset envelopes + overlap-normalised cross-correlation
      dtw.py                constrained DTW
      feedback.py           deterministic findings
      compare.py            the comparison (pure function)
      jobs.py               comparison job
  tests/
frontend/
  src/
    services/               http.ts (errors), api.ts (typed client), jobs.ts (WebSocket store)
    hooks/                  queries.ts (React Query), useJobs.ts, useLatestAnalyses.ts
    types/                  api.gen.ts (generated), api.ts (aliases), skeleton.ts
    lib/                    format, pose sampling, trim, alignment mapping, RLE
    components/ui/          UI kit
    components/video/       VideoPlayer, PoseOverlay, MaskOverlay, BoxDrawLayer
    components/project/     upload, video panel, trim editor, compare panel, job progress
    components/comparison/  synced playback hook, timeline, findings, summary, feature chart
    pages/                  Dashboard, ProjectWorkspace, ComparisonStudio, Settings (System)
  e2e/run.mjs               browser end-to-end test (headless Chrome via playwright-core)
scripts/                    setup, models, samples, OpenAPI/TS generation, benchmarks
docs/                       this documentation
data/                       (git-ignored) database, videos, results, models, samples
```

Planned modules (RTMPose/YOLOX, SAM 3D Body, 3D viewer, Practice Studio) are described in
docs/ROADMAP.md; their backends are listed by the registry as unavailable in this release.

Thorough Analysis has two mask trackers behind one interface (`GuideResult`, app/vision/sam2_guide.py):
SAM 2.1 (default, in-process via Transformers) and opt-in Meta SAM 3 (app/vision/sam3_engine.py →
`backend/engines/sam3/worker.py`, a subprocess in its own Python 3.12 CUDA environment, like GVHMR).
SAM 3 mode adds the identity gate (app/vision/identity_gate.py). `/api/system/status` reports both
trackers from their own checks.

## Core contracts

### Schemas → TypeScript
`backend/app/schemas/*.py` define every request/response. `./scripts/gen_api_types.sh` exports
OpenAPI and regenerates `frontend/src/types/api.gen.ts`; `frontend/src/types/api.ts` aliases the
generated types. **Change a schema → regenerate → fix TS errors.** Models used both as input and
output appear as `X` (response shape, defaults required) and `XInput` (request shape).

### Errors
Raise `AppError` subclasses (`NotFoundError`, `ValidationError`, `ConflictError`, `MediaError`,
`ModelUnavailableError`, `InferenceError`) with a user-facing `message` and a recovery `hint`.
HTTP responses are always `{"error": {"code", "message", "hint", "details"}}`. Never return
fabricated data on failure; never silently skip a failed stage — fail the job or record a warning.

### Jobs
Long work runs in `JobManager` (`app/services/jobs.py`). A module registers handlers in its
`register(manager)` function (wired in `app/services/job_handlers.py`):

```python
def register(manager: JobManager) -> None:
    manager.register("pose_analysis", run_pose_analysis, lane="compute", on_finish=mark_failed)

def run_pose_analysis(ctx: JobContext, payload: dict) -> dict:
    ctx.progress(0.1, stage="Decoding frames")
    ctx.check_cancelled()          # call regularly (every frame/batch)
    ctx.warn("Feet not visible in 40% of frames")   # non-fatal, shown to the user
    raise AppError("...", hint="...")              # fails the job with message + hint
    return {"analysis_id": ...}                    # stored as job.result
```

Lanes: `compute` (1 worker — model inference), `light` (2 workers — ffmpeg, comparisons,
downloads). `depends_on=[job_id, ...]` makes a job wait for others (fails if they fail).
`on_finish(job)` runs when a job ends failed/cancelled/interrupted so the owner can update its
entity status. Handlers do their own DB writes with `session_scope()`.

| Job type | Owner module | Lane | target_id |
|---|---|---|---|
| ingest_video | app.services.ingest | light | video id |
| pose_analysis | app.vision.jobs (handler in app.vision.pipeline) | compute | analysis id |
| validate_models | app.vision.jobs | compute | – |
| download_model | app.vision.jobs | light | asset id |
| comparison | app.analysis.jobs | light | comparison id |

`on_retry(job)` runs after a failed/cancelled job is re-queued so the owner can put its entity
back into a "processing" state. Planned job types (SAM 2 `segmentation`, `beat_analysis`) are not
registered in release 0.1.

### Model backends
Every ML model is a `ManagedBackend` (`app/vision/registry.py`) registered in
`app/vision/backends.py`. Rules:
* Import heavy packages lazily inside methods; `check_installed()` reports missing packages.
* `candidate_devices()` lists devices to *try*; `validate(device)` runs a real warm-up inference;
  only validated devices are used (`resolve_device(preference)`). GPU presence is never proof.
* `ensure_loaded(variant, device)` / `unload()`; `run_with_oom_fallback(...)` retries on CPU after
  an accelerator OOM and reports a warning.
* Release 0.1 ships one backend, `mediapipe_pose`, on the CPU (its GPU delegate is not offered
  until it has been validated). `rtmpose`, `yolox_detector` and `sam3d_body` are listed in
  `DEFERRED_BACKENDS` and reported by `/api/system/status` as "planned for a later release"; the
  Thorough trackers `sam2` and `sam3` are reported from `sam2_status()` / `sam3_status()`.

Device strings: MediaPipe `cpu`; planned backends will use ONNX Runtime `coreml|cuda|cpu` and
PyTorch `mps|cuda|cpu`.

### Frames and time
All analysis runs on the **working video** (`working.mp4`): constant frame rate, first frame at
t = 0, upright, H.264. Frame *i* is shown at *i / fps*. All API times are absolute seconds on the
working-video timeline (never segment-relative). Decode frames with
`app.services.frames.FrameReader` + `plan_frames`.

### Pose data
`PoseSequence` (`app/vision/pose/sequence.py`) holds one dancer's 2D/3D canonical keypoints plus
raw native outputs. Canonical skeleton: `app/vision/pose/skeleton.py` (21 joints, COCO-17 + heels
+ toes; dancer-centric left/right). Joints a backend lacks stay NaN with `provided=False`.

## Hardware acceleration (verified behaviour)
At startup the backend detects hardware in the background (`app/core/hardware.py`, without
importing PyTorch) and queues a `validate_models` job that runs a real warm-up inference of each
installed backend on each candidate device. The System page shows, per backend, which devices
passed, their latency, and errors. A device is used only after its warm-up succeeded; in release
0.1 that is always the CPU, and every analysis records the device it actually ran on.

## Privacy
Binds to 127.0.0.1. No telemetry from DanceVision. Network use = model downloads the user
triggers (`make models`, or the System page). Third-party note: the MediaPipe binary contains Google's usage-logging code paths
(`play.googleapis.com/log`); see docs/PRIVACY.md for what we verified.

## Running tests
```
cd backend && .venv/bin/python -m pytest -q                       # everything
cd backend && .venv/bin/python -m pytest -q -m "not models and not slow"   # fast suite only
cd frontend && npm run typecheck && npm test && npm run build
cd frontend && npm run e2e -- setup   # browser E2E against a running app (see e2e/run.mjs)
```
Tests use an isolated temp data dir per test (`tests/conftest.py`). Tests marked `models`/`slow`
need the MediaPipe weights (`make models`) and the sample clips in `data/samples`
(`scripts/fetch_samples.py`); they are skipped with a reason when those files are missing.
