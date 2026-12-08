# Pose coverage: standard vs Thorough Analysis

Measured on 2026-11-24 on this machine (Apple M1, 8 GB, CPU MediaPipe `pose_landmarker_full`) with
`scripts/pose_coverage.py`, which runs the real pose-analysis job through the API in an isolated data
folder (the user's data is never touched). Every mode is evaluated on the **same frames and
denominator**.

## Metric definitions (fixed before measuring)

* **Evaluation frames E** — every frame of the normalised working video inside the analysed range.
  The same E and denominator |E| for every mode; frames a mode did not analyse count as not covered.
* **Present** — a pose is attributed to the selected dancer (frame status tracked or low_confidence).
* **Reliable joint** — present, landmark confidence ≥ 0.5 (the comparison engine's threshold) and
  inside the image. **Knee / ankle coverage** = frames where that joint is reliable / |E|.
* **Full body** — all 12 limb joints (shoulders, elbows, wrists, hips, knees, ankles) reliable.
* **Unresolved gaps** — maximal runs of frames in E without the dancer (count, seconds).
* **Confirmed identity switches** — frames whose attributed pose belongs to someone else, checked
  against ground truth: synthetic intruder (the dancer is behind the intruder 1.65–2.23 s, so any
  pose there is the intruder's), synthetic occlusion (the dancer stands still in a known region), the
  two-dancer clip (the two selected dancers' tracks must never coincide, IoU ≥ 0.5). "—" = clip with
  one dancer and no ground truth (checked visually). **Tracker warnings** (ambiguous frames +
  identity-switch suspects) are counted separately; they are not confirmed switches.
* **Runtime** — the analysis job's wall time and frames analysed.

## Fixtures (movement cases)

| case | file | what it tests | working video |
|---|---|---|---|
| portrait_box_ref | portrait_jt.mp4 | user's portrait clip, reference dancer box (kicks, turn, crossed legs; wide trousers) | 576×1024 @ 30.00 fps |
| portrait_box_perf | portrait_jt.mp4 | user's portrait clip, performance dancer box | 576×1024 @ 30.00 fps |
| portrait_nobox | portrait_jt.mp4 | user's portrait clip, no box | 576×1024 @ 30.00 fps |
| kathak_turns | kathak_turns.mp4 | Kathak spins (turns, back views, flaring skirt) | 1920×1080 @ 29.97 fps |
| occlusion | occlusion_synth.mp4 | brief occlusion: full body 1.0-1.4 s, lower body 2.4-2.9 s (synthetic) | 1920×1080 @ 29.97 fps |
| intruder_same | intruder_same.mp4 | another dancer (same costume) enters and covers the dancer 1.6-2.3 s (synthetic) | 1920×1080 @ 29.97 fps |
| intruder_recolored | intruder_recolored.mp4 | another dancer (different colours) enters and covers the dancer (synthetic) | 1920×1080 @ 29.97 fps |
| hiplet_crossing | hiplet_crossing.mp4 | six dancers; dancer 3 crosses in front of the selected dancer 2 from ~3.3 s | 1920×1080 @ 29.97 fps |
| portrait_kicks_60fps | portrait_kicks_60fps.mp4 | portrait 5.5-8.5 s at 60 fps (leg lift, sweep kick) | 576×1024 @ 60.00 fps |
| kathak_60fps | kathak_60fps.mp4 | Kathak at 1280x720, 60 fps | 1280×720 @ 60.00 fps |

Synthetic clips are built by `build_fixtures.sh` (session scratchpad, `pose/`) from the public
samples and the user's clip; the portrait clip is the user's upload (read-only copy).

## Results

| case | mode | present % | knee L / R % | ankle L / R % | full body % | unresolved gaps | confirmed switches | tracker warnings | runtime |
|---|---|---|---|---|---|---|---|---|---|
| portrait_box_ref | Standard | 25.5 | 7.6 / 9.7 | 6.5 / 8.9 | 5.8 | 14 (11.5 s) | — | 3 | 8.69 s (463 fr) |
| portrait_box_ref | Thorough (IMAGE) | 98.9 | 87.3 / 82.9 | 75.0 / 78.2 | 57.0 | 2 (0.17 s) | — | 1 | 24.07 s (463 fr) |
| portrait_box_ref | Thorough (VIDEO, not shipped) | 99.8 | 89.0 / 85.5 | 80.8 / 82.3 | 60.7 | 1 (0.03 s) | — | 1 | 22.17 s (463 fr) |
| portrait_box_perf | Standard | 79.3 | 28.7 / 27.9 | 23.1 / 25.9 | 17.7 | 34 (3.2 s) | — | 8 | 13.16 s (463 fr) |
| portrait_box_perf | Thorough (IMAGE) | 98.9 | 87.3 / 82.9 | 75.2 / 78.4 | 57.0 | 2 (0.17 s) | — | 1 | 24.68 s (463 fr) |
| portrait_box_perf | Thorough (VIDEO, not shipped) | 99.8 | 89.0 / 85.5 | 80.8 / 82.3 | 60.7 | 1 (0.03 s) | — | 1 | 23.63 s (463 fr) |
| portrait_nobox | Standard | 82.9 | 41.2 / 39.3 | 34.8 / 35.9 | 24.0 | 34 (2.63 s) | — | 2 | 15.38 s (463 fr) |
| portrait_nobox | Thorough (IMAGE) | 98.9 | 87.3 / 82.7 | 75.0 / 78.2 | 57.0 | 2 (0.17 s) | — | 1 | 23.37 s (463 fr) |
| portrait_nobox | Thorough (VIDEO, not shipped) | 99.8 | 89.0 / 85.5 | 80.8 / 82.3 | 60.7 | 1 (0.03 s) | — | 1 | 20.8 s (463 fr) |
| kathak_turns | Standard | 75.4 | 49.2 / 54.8 | 44.7 / 49.2 | 27.4 | 15 (1.47 s) | — | 2 | 5.25 s (179 fr) |
| kathak_turns | Thorough (IMAGE) | 91.1 | 81.0 / 84.9 | 82.1 / 83.8 | 51.4 | 6 (0.53 s) | — | 2 | 9.78 s (179 fr) |
| kathak_turns | Thorough (VIDEO, not shipped) | 97.8 | 92.2 / 88.3 | 91.1 / 91.1 | 52.0 | 3 (0.13 s) | — | 4 | 9.14 s (179 fr) |
| occlusion | Standard | 84.0 | 11.8 / 31.1 | 27.7 / 43.7 | 2.5 | 7 (0.63 s) | 0 | 1 | 3.44 s (119 fr) |
| occlusion | Thorough (IMAGE) | 89.1 | 26.9 / 74.8 | 52.9 / 79.0 | 0.8 | 2 (0.43 s) | 0 | 1 | 9.09 s (119 fr) |
| occlusion | Thorough (VIDEO, not shipped) | 89.9 | 17.6 / 85.7 | 48.7 / 86.6 | 0.0 | 1 (0.4 s) | 0 | 0 | 9.81 s (119 fr) |
| intruder_same | Standard | 85.7 | 13.5 / 48.7 | 34.4 / 72.3 | 0.0 | 3 (0.57 s) | 2 | 2 | 3.59 s (119 fr) |
| intruder_same | Thorough (IMAGE) | 86.6 | 37.8 / 80.7 | 63.9 / 84.0 | 1.7 | 2 (0.53 s) | 2 | 1 | 9.42 s (119 fr) |
| intruder_same | Thorough (VIDEO, not shipped) | 91.6 | 42.9 / 70.6 | 66.4 / 82.3 | 0.0 | 3 (0.33 s) | 21 | 1 | 9.43 s (119 fr) |
| intruder_recolored | Standard | 81.5 | 10.9 / 47.1 | 29.4 / 61.3 | 0.0 | 5 (0.73 s) | 1 | 1 | 3.46 s (119 fr) |
| intruder_recolored | Thorough (IMAGE) | 85.7 | 32.8 / 80.7 | 58.8 / 84.9 | 0.0 | 2 (0.57 s) | 1 | 1 | 10.57 s (119 fr) |
| intruder_recolored | Thorough (VIDEO, not shipped) | 86.6 | 30.2 / 85.7 | 59.7 / 86.6 | 0.0 | 1 (0.53 s) | 1 | 0 | 9.24 s (119 fr) |
| hiplet_crossing | Standard | 55.9 | 55.9 / 48.2 | 55.9 / 52.3 | 42.0 | 4 (2.87 s) | 0 | 0 | 16.87 s (195 fr) |
| hiplet_crossing | Thorough (IMAGE) | 53.8 | 53.8 / 46.2 | 53.8 / 52.8 | 40.0 | 1 (3.0 s) | 0 | 0 | 9.75 s (195 fr) |
| hiplet_crossing | Thorough (VIDEO, not shipped) | 45.1 | 44.6 / 39.5 | 45.1 / 44.1 | 25.1 | 8 (3.57 s) | 2 | 5 | 14.46 s (195 fr) |
| portrait_kicks_60fps | Standard | 28.3 | 19.4 / 12.2 | 13.9 / 10.6 | 5.6 | 51 (2.15 s) | — | 1 | 2.69 s (90 fr) |
| portrait_kicks_60fps | Thorough (IMAGE) | 100.0 | 71.1 / 55.6 | 62.2 / 49.4 | 30.0 | 0 (0 s) | — | 0 | 10.43 s (180 fr) |
| portrait_kicks_60fps | Thorough (VIDEO, not shipped) | 99.4 | 69.4 / 55.0 | 59.4 / 50.0 | 32.2 | 1 (0.02 s) | — | 1 | 10.86 s (180 fr) |
| kathak_60fps | Standard | 42.8 | 7.2 / 30.0 | 21.7 / 38.3 | 1.7 | 77 (1.72 s) | — | 5 | 2.69 s (90 fr) |
| kathak_60fps | Thorough (IMAGE) | 97.2 | 43.9 / 90.0 | 81.7 / 96.7 | 1.1 | 5 (0.08 s) | — | 5 | 12.31 s (180 fr) |
| kathak_60fps | Thorough (VIDEO, not shipped) | 100.0 | 46.1 / 100.0 | 82.2 / 100.0 | 0.0 | 0 (0 s) | — | 0 | 12.52 s (180 fr) |

Movement windows of the user's portrait clip (kicks 176–196, 232–246, 430–462; turn 208–231;
crossed legs 394–414, 30 fps frame indices; "knees"/"ankles" = both reliable):

| case | mode | move | present % | knees % | ankles % | full body % |
|---|---|---|---|---|---|---|
| portrait_box_ref | Standard | kick (69 fr) | 0.0 | 0.0 | 0.0 | 0.0 |
| portrait_box_ref | Standard | turn (24 fr) | 0.0 | 0.0 | 0.0 | 0.0 |
| portrait_box_ref | Standard | crossed_legs (21 fr) | 0.0 | 0.0 | 0.0 | 0.0 |
| portrait_box_ref | Thorough (IMAGE) | kick (69 fr) | 94.2 | 73.9 | 68.1 | 42.0 |
| portrait_box_ref | Thorough (IMAGE) | turn (24 fr) | 100.0 | 0.0 | 0.0 | 0.0 |
| portrait_box_ref | Thorough (IMAGE) | crossed_legs (21 fr) | 100.0 | 71.4 | 61.9 | 61.9 |
| portrait_nobox | Standard | kick (69 fr) | 75.4 | 53.6 | 42.0 | 31.9 |
| portrait_nobox | Standard | turn (24 fr) | 75.0 | 0.0 | 0.0 | 0.0 |
| portrait_nobox | Standard | crossed_legs (21 fr) | 100.0 | 33.3 | 38.1 | 33.3 |
| portrait_nobox | Thorough (IMAGE) | kick (69 fr) | 94.2 | 73.9 | 68.1 | 42.0 |
| portrait_nobox | Thorough (IMAGE) | turn (24 fr) | 100.0 | 0.0 | 0.0 | 0.0 |
| portrait_nobox | Thorough (IMAGE) | crossed_legs (21 fr) | 100.0 | 71.4 | 61.9 | 61.9 |

## Why the standard mode dropped the dancer (portrait clip)

Traced frame by frame through timestamp → search crop → keep region → raw MediaPipe candidates →
tracker decision → overlay:

1. **Leg dropouts begin at the track box.** The box is the extent of landmarks with visibility ≥ 0.3;
   legs hidden by wide trousers fall below that, so the box shrinks to the upper body. The keep
   region (box ± 15 % vertically) then greys out the legs, the next frame's legs become even less
   visible, and the box stays collapsed (405 of 463 frames with the reference box).
2. **Full-body dropouts begin when the collapsed keep region no longer contains the dancer** (kicks,
   turns): MediaPipe finds nobody in the masked crop (290 frames), or the only candidate is rejected
   by the overlap/size checks against the collapsed box.
3. **The colour check rejected the same dancer** when the torso's look changed (27–61 frames).
A full-frame MediaPipe pass finds the dancer in all 463 frames, so the losses were caused by the
crop/keep logic, not by the model.

## IMAGE vs VIDEO running mode

Both were run on the same media, frames, trims and selections. VIDEO mode needs strictly increasing
timestamps and keeps temporal state, so each tracking pass gets its own session, the backward pass
from the dancer prompt gets a fresh session with timestamps counted backwards from the selected
frame, and a session is restarted after the dancer was lost for 0.5 s. VIDEO gave slightly higher
coverage on single-dancer clips (portrait full body 60.7 % vs 57.0 %), but it follows the wrong person
more often when people overlap (21 confirmed switch frames with the same-costume intruder, 2 in the
six-dancer crossing, where IMAGE had 2 and 0). **Thorough Analysis therefore uses IMAGE mode**;
VIDEO remains a measured alternative in the recovery settings (`running_mode`).

## Recovery acceptance

Weak frames (dancer lost, or tracked with unreliable knees/ankles) are retried with a 2× unmasked
crop around the box interpolated from confirmed neighbours, then the full frame. A retry is accepted
only if it overlaps the expected box, has a plausible size, no other person competes for the
position, its clothing matches one of the dancer's stored looks, and its torso continues the
dancer's track (within half a torso length of the interpolated torso; leg retries must coincide with
the tracked torso). Ambiguous frames (another person overlapping) are not retried; they stay
unresolved. Reliable joints stay visible in partially occluded frames; joints below 0.5 confidence
are drawn dashed and excluded from scores and feedback.

## Reproduce

```bash
backend/.venv/bin/python scripts/pose_coverage.py --fixtures <fixtures folder> \
    --modes standard,thorough,thorough-video --out report.json
```
