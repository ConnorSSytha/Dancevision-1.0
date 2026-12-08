# Data formats and storage layout

All data lives under `data/` (configurable with `DANCEVISION_DATA_DIR`). The SQLite database
stores metadata and paths **relative to the data directory**; large artefacts are files.

```
data/
  dancevision.db
  models/                                   model weights (see backend/app/vision/assets.py)
  samples/                                  optional CC-licensed test clips (scripts/fetch_samples.py)
  tmp/                                      scratch (safe to delete when idle)
  cache/
  projects/<project_id>/
    videos/<video_id>/
      original.<ext>                        the uploaded/recorded file, byte-for-byte
      working.mp4                           normalized copy used for playback and analysis
      thumbnail.jpg
      audio_beats.json                      cached beat analysis (optional)
    segmentations/<segmentation_id>/
      masks.npz                             SAM 2 masks (below)
    analyses/<analysis_id>/
      pose.npz                              PoseSequence (below)
      mesh.npz                              optional SAM 3D Body meshes
    comparisons/<comparison_id>/
      result.json                           ComparisonResult (schemas/comparison.py)
```

Deleting a project/video/analysis removes its rows *and* its directory.

## Working video guarantees (`working.mp4`)
Produced by the `ingest_video` job from the untouched original:

* H.264 (libx264, `yuv420p`, CRF ≈ 20, preset veryfast), `+faststart`, keyframe at least every
  1 s (`-g round(fps)`) so browsers seek responsively.
* **Constant frame rate** = the source's average frame rate (rounded to a sane rational, capped at
  60 fps), using `-fps_mode cfr`; **first frame at t = 0** (timestamps reset). Therefore frame
  `i` is presented at `i / fps` in both the browser and the analysis pipeline, and a time `t` on
  the working video corresponds to the same moment `t` in the original (within ½ frame).
* **Upright**: rotation metadata (phone videos) is applied to pixels; output has no rotation tag.
* Even dimensions; longest side ≤ 1920 px (larger sources are downscaled; the original is kept).
* Audio (if present): AAC 48 kHz stereo; otherwise no audio stream.
* `Video.fps/frame_count/width/height/duration_s` describe the working file (verified with ffprobe
  after transcoding). The original's ffprobe summary is kept in `Video.media_info["original"]`.

## pose.npz (PoseSequence, format_version 1)
NumPy `.npz` (compressed). `T` frames, `J = 21` canonical joints.

| key | shape / dtype | meaning |
|---|---|---|
| `timestamps` | (T,) float64 | working-video seconds (absolute) |
| `frame_indices` | (T,) int64 | working-video frame index |
| `image_size` | (2,) int64 | (width, height) of the working video |
| `kp2d` | (T,J,2) float32 | pixels, x right / y down; NaN = missing |
| `conf2d` | (T,J) float32 | 0..1; 0 where missing |
| `detected` | (T,) bool | tracked dancer found in this frame |
| `bbox` | (T,4) float32 | tracked dancer box x1,y1,x2,y2 (px); NaN if none |
| `provided` | (J,) bool | joint exists in the 2D backend's skeleton |
| `frame_status` | (T,) uint8 | 0 tracked · 1 low_confidence (shoulders/hips visibility < 0.5) · 2 lost (dancer not found) · 3 ambiguous (another person overlaps; not guessed) · 4 not_processed |
| `kp3d` | (T,J,3) float32 | optional; estimated metres; X right, Y up, Z toward camera; origin = hip midpoint |
| `conf3d`, `provided_3d` | (T,J), (J,) | optional |
| `raw__<name>` | any | native landmark rows and recovery evidence. `raw__mediapipe_image` (T,33,5) stores working-video x,y and model z,visibility,presence. When a 2D retry was accepted, its original prediction supplies the replaced rows. `raw__mediapipe_world` (T,33,5) stores estimates in metres in MediaPipe axes. |
| `header_json` | uint8 bytes | JSON: format_version, joint_names, source_2d, source_3d, meta |

`meta` records: backend, model variant + file, device actually used, processing params
(fps, max resolution, bbox source, segmentation id), filter parameters, confidence semantics,
mapping notes, raw skeleton names, warnings.

SAM-guided Thorough analyses store optional `raw__leg_retry_*` arrays. The reasons bit set and
recovered and uncertain masks use the order left knee, right knee, left ankle, right ankle.
Per-frame model and crop codes and working-video bounds identify the accepted source.
`raw__joint_recovery_unavailable` is the canonical joint veto for scoring. The pose API can
decode this evidence by frame. The existing required arrays and format version are unchanged.

**3D coordinates are estimates from a single camera.** MediaPipe world landmarks are
hip-centred per frame (global translation is not represented) and their depth axis is less
reliable than the image-plane axes. Analysis code must treat depth-dependent quantities as lower
reliability and never present them as measurements.

## masks.npz (SAM 2 track) — planned, not produced by release 0.1
| key | shape / dtype | meaning |
|---|---|---|
| `timestamps` | (N,) float64 | working-video seconds of the sampled frames |
| `frame_indices` | (N,) int64 | |
| `masks` | (N, Hm, Wm) bool, stored packed (`np.packbits`, axis=-1) as `masks_packed` + `mask_shape` | binary masks at reduced resolution (longest side ≤ 512 px) |
| `boxes` | (N,4) float32 | mask bounding boxes in working-video px (NaN if empty) |
| `scores` | (N,) float32 | SAM 2 object score / IoU prediction |
| `lost` | (N,) bool | tracking judged lost (empty/tiny mask, abrupt jump, low score) |
| `header_json` | | model, device, prompts, sample_fps, video size |

The API returns masks as row-major RLE (`schemas/segmentation.py`).

## result.json (comparison)
Serialized `ComparisonResult` (see `backend/app/schemas/comparison.py`). Times prefixed `ref_`
are on the reference video timeline, `perf_` on the performance timeline (absolute seconds).
