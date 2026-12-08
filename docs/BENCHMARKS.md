# Benchmarks (measured on the development machine)

Machine: Apple M1, 8 GB unified memory, macOS 15, Python 3.11.18, MediaPipe 1.2.3, FFmpeg 7.1.1.
All inference on the **CPU** (MediaPipe XNNPACK). Every number below was measured; none is estimated.

## 2D keypoint accuracy against human annotations

`backend/.venv/bin/python scripts/benchmark_pose.py --variant {lite,full,heavy}` after
`scripts/bench_data.py` (fetches COCO 2017 val person keypoints with HTTP range requests and 99
images with exactly one annotated person, ≥ 15 labelled keypoints, person ≥ 12 % of the image).

PCK@0.2: a keypoint is correct when within 0.2 × torso diameter (annotated left shoulder → right
hip) of the human annotation. Scored joints: shoulders, elbows, wrists, hips, knees, ankles.

| MediaPipe model | PCK@0.2 | Images with no detection | Latency median / p90 |
|---|---|---|---|
| lite | 0.789 | 1 / 99 | 20.3 / 21.5 ms |
| **full** (default) | **0.855** | 1 / 99 | 26.4 / 27.7 ms |
| heavy | 0.884 | 1 / 99 | 76.7 / 87.7 ms |

Per joint (full): shoulders 0.96–0.97, elbows 0.93–0.94, wrists 0.87–0.92, hips 0.81–0.84,
knees 0.72–0.79, ankles 0.71–0.79.

Caveats: COCO photos are not dance video; 99 images is a small sample; MediaPipe's hip landmarks
are defined differently from COCO's, so hip error includes a definition offset. Latency is for a
full image including person detection (the pipeline runs on a crop around the dancer, which is
similar or faster).

## Pipeline timings (browser end-to-end run, `frontend/e2e/run.mjs`)

| Step | Input | Time |
|---|---|---|
| Ingest (probe + transcode + verify + thumbnail) | 121.4 s, 1920×1080 VP9 WebM | 21.1 s |
| Ingest | 10.4 s, 960×720 H.264 MP4 | 0.9 s |
| Startup model validation (MediaPipe warm-up on CPU) | — | 0.8–1.0 s |
| Pose analysis, full model (decode + crop + MediaPipe + tracking) | 150 frames of 1080p | 7.5 s (20 frames/s) |
| Pose analysis, full model | 147 frames of 720p | 4.9 s (30 frames/s) |
| Comparison (features + audio sync + DTW + findings) | 5 s vs 4.9 s | 0.6 s |

## Tracking and comparison behaviour on real footage

Footage: public-domain Hiplet clip (six dancers, same choreography). Verified by
`backend/tests/test_pose_pipeline.py` and `backend/tests/test_e2e_pipeline.py`:

* Isolated dancer (dancer 2, 0.5–3.0 s): tracked in > 90 % of frames.
* Crossing dancers (dancer 3 passes in front of dancer 2 from ~3.5 s): the two independently tracked
  dancers never share a box (no identity swap); dancer 2's occlusion appears as reported gaps.
* Dancer 4 vs dancer 5 (two files, different framing): 100 % / 96.6 % of frames tracked; audio
  sync recovered the 0.6 s offset as −0.593 s (correlation 0.865); mean timing deviation 79 ms;
  mean limb-angle difference 24.9° on 97 % comparable frames.
* Same dancer, trims offset by 0.5 s: timing < 0.1 s, difference < 10° (resolution/crop only).
* Horizontally mirrored copy: mirroring detected automatically, difference < 8°.

## Synchronized playback

In headless Chrome, while the reference plays, the performance video stays within **36 ms** of the
movement-matched position (10 samples over 2.5 s). Pose overlays were verified at pixel level:
the drawn skeleton covers the analyzed shoulder/hip landmarks (4/4) in both players.

## Not measured

GPU inference (not used), RTMPose / SAM 2 / SAM 3D Body (not in this release), 3D accuracy
(no 3D ground truth used; 3D is not used for feedback in this release).
