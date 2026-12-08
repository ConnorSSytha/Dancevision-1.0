# Motion analysis methods

## Implemented in release 0.1 (2D)

Release 0.1 implements the **2D subset** of this specification (`backend/app/analysis/`):

* **Preprocessing** (`signal.py`): joints with MediaPipe visibility < 0.5 or in untracked frames are
  excluded; out-and-back spikes (> 0.35 × torso length, sequential against the last kept sample)
  removed; gaps ≤ 0.1 s interpolated and flagged; One Euro filter with **min_cutoff 1.7 Hz,
  β = 2.0**, d_cutoff 1 Hz in body-length units. β = 2.0 was chosen by measurement: it keeps 97 % of
  a 0.25 s arm swing and 94 % of a 2 Hz dance movement while cutting stationary jitter by ~78 %
  (β = 0.3, the original value below, flattened a 2 Hz movement to 76 % — too smooth for dance).
* **Features** (`features2d.py`), 2D image plane: arm height (upper arm vs. torso-down), elbow bend,
  leg lift, knee bend, torso tilt, and body-relative unit directions of 8 limb segments in a torso
  frame (so torso lean is not counted as an arm difference). View estimate from shoulder-width /
  torso-length. Resampled to 15 Hz without bridging gaps.
* **Timing baseline** (`compare.py`, `audio.py`): manual sync offset or anchors; otherwise the two
  videos' audio onset envelopes (log spectral flux) are cross-correlated with an overlap-normalised
  Pearson correlation that allows partial overlap at both ends. Accepted only if correlation ≥ 0.4
  and the peak is ≥ 1.3 × the best peak more than 0.25 s away. **Without a baseline, timing
  feedback is omitted** (trims alone are not a defensible timing reference) and the reason is shown.
* **Compared stretch** (`compare.py`): with a baseline both trims lie on one musical timeline, so only
  the stretch both trims cover is aligned and measured (a warning names it); trims sharing < 1 s of
  music fail with a hint. Before aligning, a global motion-lag search (limb-direction similarity on
  the 15 Hz grids, ±4 s around the musical expectation) checks whether the performer is consistently
  off the music; a lag ≥ 1 s that matches ≥ 25 % better is used to *place* the alignment, while timing
  is still measured against the music (so a learner 2.2 s behind is reported as 2.2 s late instead
  of being paired with the wrong moves). **Without a baseline** the same search (unrestricted) decides
  whether the trims start on different moves; otherwise they are assumed to start together.
* **Alignment** (`dtw.py`): constrained DTW around the expected mapping (band 1.5 s / 12 % with a
  baseline, 2.5 s / 25 % without), steps (1,1),(1,2),(2,1) with symmetric weights (2, 3, 3), open
  begin/end ≤ 1 s. Skipped frames are charged the 75th-percentile cost and paths are normalised over
  the full extent — without this, DTW dropped poorly matching frames at the ends to lower its
  average cost. Mirror: both orientations aligned, mirrored kept if ≥ 10 % cheaper. If the chosen
  path rides the edge of the band (not a clip boundary) for ≥ 1 s, the band is doubled once (up to
  min(½ clip, 8 s)) and the alignment repeated. The local tempo is a moving average renormalised at
  the edges (no zero padding).
* **Unreliable alignment**: frames where a pose is missing/unreliable in either video, where the
  local tempo is pinned at a slope limit for ≥ 1 s, or where the path still sits on the band edge for
  ≥ 0.5 s. A high DTW cost alone is **not** treated as unreliable — it mostly reflects the pose
  differences we want to report.
* **Comparison**: per matched frame, angle between corresponding limb directions. The summary,
  region scores and difference strips use only frames where both poses are reliable **and** the
  alignment is reliable; coverage is reported per region. Timing errors (summary, findings and the
  timeline curve) exist only where the alignment is reliable and the expected moment lies inside
  the performance trim.
* **Findings** (`feedback.py`): rules for arm height (15°), elbow bend (20°), leg lift (15°), knee
  bend (15°), torso tilt (10°), and — only with a timing baseline — sustained timing deviation
  (≥ 150 ms for ≥ 1 s). 1 s windows, 0.5 s hop, ≥ 70 % coverage and ≥ 70 % sign consistency, merged,
  ranked, capped (20 visible, 4 per rule). Confidence = landmark visibility × view factor (0.7 when
  the camera angles differ) × alignment factor; below the user threshold (0.5) findings are returned
  with `suppressed=true`. When the comparison was mirrored, messages, tips, `side` and `region` name
  the performer's own limb ("Your right arm …, matched with the reference's left arm, mirrored");
  `joints` keep the reference's names and the Studio swaps them for the performance overlay.

Not yet implemented (the remainder of this document is the specification for later releases): 3D /
depth features, chest isolation and body-roll analysis, limb-specific timing, beat/count labels,
footwork.

## Practice workflow additions (2026-11)

**Thorough Analysis** (opt-in `AnalysisCreate.mode = "thorough"`) defaults to MediaPipe Heavy on
each frame within the working-video trim. The initial tracker uses a full-skeleton box, a
leg-inclusive keep region, a bank of the dancer's looks, and torso continuity. Retries use wider
crops or full frames. An explicit API model override can still request Full and its conditional
Heavy retry for a controlled comparison. The analysis cache keys the effective model in both modes
and adds Thorough's mode and recovery settings for that mode.

**Timing baselines, in order of precedence.** (1) A manual offset (`anchors`, e.g. one beat marked in
each clip; `offset = perf_time − ref_time`). (2) **Same source**: both originals have the same SHA-256
and the working timelines are compatible (same fps, frame count and duration; frame i at i/fps), so
the same moment has the same working time — offset 0, confidence 1, and the frames are paired by
source timestamp (identity) over the intersection of the two trims instead of by DTW.
(3) Audio onset cross-correlation, trusted only when correlation ≥ 0.40 and the best peak beats every
other peak ≥ 0.25 s away by ≥ 1.30×. Every distinct candidate offset (correlation, overlapping audio
seconds) is reported; repeated music typically yields candidates one repeat apart (e.g. the user's
clip: 0.00 s at r = 1.00 vs ±1.37 s at r = 0.82 → ratio 1.22, ambiguous). Sign convention everywhere:
`perf_time = ref_time + global_offset_s` — the Studio preview uses the same formula.

**Music clock vs movement matching.** Pose pairing for playback and pose differences follows the
movement (DTW) — except for same-source clips — while early/late feedback is measured only against
the expected music clock (`expected_perf_times_s`) and only where the pose is reliable in both videos
and the expected moment lies in the performance trim. When the baseline is missing or ambiguous, or
too few such moments exist, timing is omitted with the specific reason.

**Non-destructive re-alignment.** `POST /comparisons/{id}/realign` on a completed comparison keeps
the saved result and link; the comparison job writes the new result to a temporary file and replaces
`result.json` (and the stored options) only on success. Progress or failure is reported as
`pending_realign`; on failure the previous result stays.

**Another take.** A new comparison against the same reference stores `options.baseline`
(comparison id, practised feature and reference interval). `GET /comparisons/{id}/take-comparison`
compares the same feature (= the same reference limb, side and unit) over the same reference
interval in both comparisons, on the reference-time samples where the reference and **both** takes
are reliable for that feature (per-feature validity is persisted in `series.features[*].valid`; for
older results it is derived from non-null values, pose reliability and unreliable sections). The
judgment (closer / similar within 3° / further) is withheld when the takes differ in mirroring (the
same reference limb would be a different side of the body) or when fewer than 60 % (or 8) of the
interval's samples are shared.

## Music confirmation, 8-counts, SAM 2 guidance and repairs (2026-11)

**Ambiguous music.** When the strongest audio offset correlates ≥ 0.40 but beats every other peak by
less than 1.30×, the timing summary sets `needs_confirmation` and lists the candidates (offset,
correlation, overlapping audio). The wording only says the match is ambiguous — it does not claim
the music repeats. The Studio previews the strongest candidate client-side (nothing is saved); the
user auditions candidates, confirms one in a click (`anchors` + `sync_confirmation: "candidate"`) or
marks the same beat in both clips (`sync_confirmation: "beat"`). Early/late feedback needs a confirmed
or independently reliable baseline AND reliable pose at ≥ 1 s and ≥ 25 % of the compared moments.
A performance shorter than half the reference is now located inside it (previously "too short").

**Beats and 8-counts** (`analysis/beats.py`). Onset envelope → tempo from its autocorrelation
(60–180 BPM, log-normal preference around 110 BPM) → beats by dynamic programming (Ellis 2007;
each beat lands on a strong onset about one period after the previous one, so beats follow gradual
tempo changes); envelope frames are centred on their analysis window. Offered as a suggestion only
when reliable (tempo peak ≥ 0.25, onset strength on beats ≥ 1.3× the mean, interval variation ≤ 20 %).
Sections: eight beats each from Count 1 — the suggested beats, or an even spacing from Count 1 and a
second marked beat (the number of beats between them is fixed when the marker is placed). The
layout and the user's markers are saved per comparison in `practice.json` (the result is untouched).

**SAM 2 guidance** (`vision/sam2_guide.py`). SAM 2.1 Hiera-Tiny (Transformers, local weights; MPS
half precision ≈ 1.5 s per frame on an M1, so it samples ~5 Hz) follows the dancer from the user's box,
forward and backward from that frame in streaming sessions whose old outputs are pruned (constant
time and memory). Each sample gives the mask box; between unflagged samples ≤ 2 strides apart the box
is interpolated. MediaPipe then runs on every frame on that box padded by 25 % with all original
pixels; among the candidates the one whose torso lies in the box and ≥ 50 % of whose confident
joints fall on the (dilated) mask is the dancer. Flags: centroid jump > 35 % of the box diagonal,
area change > 1.8×, object score ≤ 0 (lost) — flagged samples do not guide. A lost or flagged
observation breaks the span of interpolated guide boxes. The selected dancer's torso appearance
helps confirm that the masks and MediaPipe crops still follow the same person.

**Thorough knee and ankle retries** (`vision/leg_recovery.py`). The existing retry pass checks
low visibility, clipping, isolated motion jumps, and low-confidence joints far outside an
observed, unflagged mask that agrees with the torso. It uses original pixels in wider and
full-frame crops. Full and Lite runs can use MediaPipe Heavy as a targeted last retry, and
Heavy runs keep using Heavy for both crops. Candidates must agree with the
selected torso and have visible joints, plausible projected leg lengths, and nearby observed
support for the anatomical side. The mask contributes evidence at the frame where SAM 2 sampled
it. Between samples the guide box supports tracking and no silhouette test is applied. Disagreeing
predictions and joints with inadequate support are withheld. Accepted replacements retain their
MediaPipe coordinates. Upper-body annotations stay in place during joint retries, and independently
cropped 2D replacements do not contribute world landmarks. The coaching veto survives mirror
transforms and remains active in 2D and 3D comparisons.

The analysis stores per-joint reasons and outcomes, whether a retry ran, and the model and crop used for an
accepted retry. Inspect them with `GET /api/analyses/{id}/poses?include_recovery=true`. Guided
Thorough analyses have a separate joint-recovery cache version. Saved pose files and comparisons
from before the change remain readable.

### Local Thorough recovery audit

Both runs used the same 20 fps working clips, dancer boxes, MediaPipe Full and optional Heavy
settings, and local SAM 2.1 Hiera-Tiny checkpoint (SHA-256
`48c14467e5cf9e51870511feb72c89688e82dd74523142c0538b663e193ac2a7`). The baseline used the
previous retry pass and the same guide-box handling. SAM 2 and MediaPipe ran on CPU. The solo
excerpt is from Stanky Leg Tutorial. The Hiplet group crop contains a fast kick at the left
edge, crossed legs after re-entry, an exit where the blue dancer's torso and legs leave the
crop, and an occlusion behind the purple dancer. Approximate pixel labels and the repeatable
new-pipeline check are in `backend/tests/test_leg_recovery_footage.py`.

| Clip and measure | Previous retry pass | Joint review |
|---|---:|---:|
| Solo knees and ankles with usable confidence | 100/100 each | 100/100 each |
| Solo mean visible knee / ankle placement error | 11.5 / 23.3 px | 11.5 / 23.3 px |
| Group knees with usable confidence | 195/236 | 124/236 |
| Group ankles with usable confidence | 193/236 | 127/236 |
| Group labeled knees measurable on the selected dancer | 2/8 | 6/8 |
| Group labeled ankles measurable on the selected dancer | 2/9 | 8/9 |
| Group mean visible knee / ankle placement error where measurable | 16.8 / 10.0 px | 13.0 / 13.9 px |
| Wrong-dancer poses among 14 reviewed group frames | 4 | 0 |
| Group left/right swaps among clearly separated measured pairs | 0/2 | 0/4 |
| Total analysis time, solo / group | 31.68 / 78.68 s | 32.16 / 81.03 s |
| Group retry stage time | 6.23 s | 3.14 s |

Coverage counts both sides on every frame and can include a confident pose from the wrong dancer.
Placement error is mean Euclidean distance in working-video pixels for visible points on the
selected dancer. On the shared group support (two knees and two ankles), placement error was
unchanged. The group identity review went from four target poses, four wrong dancers, four
indeterminate poses and two gaps to seven target poses and seven gaps. Solo had zero swaps in
12 distinguishable knee or ankle pairs in either run. The group was tracked again after the exit,
while the clipped kick and the late occlusion still produced gaps.

The new pass accepted one whole-body retry on the group clip and withheld all four knees and
ankles there. Neither clip supplied a newly accepted knee or ankle, so this audit establishes
better identity selection and more measurable target landmarks on the labeled group frames.
Accuracy on naturally occurring joint replacements remains unmeasured. In a separate control,
the left knee in solo frame 18 was deliberately displaced outside the observed mask. MediaPipe
Full's wider-crop retry replaced it, reducing error against the hand label from 156.0 to 4.4 px.
The mixed-crop joint had no world coordinate. Synthetic tests exercise a Heavy replacement,
side conflicts, clipping, and preservation of unrelated joints. Runtime is from one run per
revision.

### Thorough model benchmark

Run `make benchmark-thorough` with the local sample clips and the Full, Heavy, and SAM 2.1
Hiera-Tiny weights installed. The test uploads each clip once into a temporary project, then runs
Full with the current conditional Heavy retry and the default Heavy at the same 20 fps. Source
frames, trims, dancer boxes, and SAM settings are identical within each pair. SAM uses the
checkpoint recorded in the recovery audit above. Both models and SAM ran on CPU. The solo
excerpt is from Stanky Leg Tutorial. The Hiplet group crop includes a fast kick, crossed legs,
and a dancer crossing in front of the target. See `backend/tests/test_thorough_model_benchmark.py`
for the locked hand labels.

| Measure | Full with conditional Heavy retry | Heavy on every frame |
|---|---:|---:|
| Solo mean knee / ankle placement error | 11.50 / 23.33 px | 11.11 / 22.68 px |
| Solo usable knees / ankles | 100/100 / 100/100 | 100/100 / 100/100 |
| Group mean knee / ankle placement error | 11.47 / 14.76 px | 11.96 / 14.94 px |
| Group usable knees / ankles | 124/236 / 127/236 | 120/236 / 121/236 |
| Group labeled knees / ankles measurable on target | 12/17 / 16/20 | 12/17 / 16/20 |
| Group wrong-dancer poses in 19 reviewed frames | 0 | 0 |
| Left/right swaps in scorable pairs, solo / group | 0/12 / 0/10 | 0/12 / 0/10 |
| High-visibility misplacements, solo / group | 3/24 / 1/27 | 3/24 / 1/26 |
| Total analysis time, solo / group | 30.94 / 96.87 s | 35.78 / 84.98 s |
| Combined analysis time outside SAM tracking | 10.05 s | 19.49 s |

Placement error is mean Euclidean distance on the same hand-labeled, measurable points in each
model. Usable coverage counts finite landmarks with visibility ≥ 0.50. A high-visibility
misplacement is more than 25 working-video pixels from a hand label at visibility ≥ 0.80.
At the fast kick (frame 17), Heavy put the right ankle 43.3 px from the hand label at 0.867
visibility. Full was 38.3 px away at 0.619. Full's high-visibility outlier was the right ankle in
a crossed-leg frame (frame 72, 25.6 px at 0.936). No switches appeared on the reviewed group
frames, and both pipelines withheld poses on nine of those frames.

Full made 15 retries that switched to Heavy on the group clip and zero on the solo clip. Heavy made zero
model-switching retries. Total time includes SAM, pose tracking, retries and saving. SAM took
117.76 s across the Full runs and 101.27 s across the Heavy runs. The group Full run overlapped
lightweight checks, which may have contributed to the SAM difference. Excluding SAM, Heavy took 9.44 s longer across the two
clips. The small solo gain and slightly worse group error and coverage do not justify that extra
pose work on accuracy alone for these clips.

### SAM 3 tracker and the identity gate (opt-in, 2026-12)

`analysis.tracker = "sam3"` (Thorough + Heavy only) asks for Meta SAM 3 instead of SAM 2.1 as the mask
tracker. SAM 3 runs in its own CUDA environment (`vision/sam3_engine.py` → `backend/engines/sam3/worker.py`,
pins in docs/MODELS.md) on the same ~5 Hz samples, forward and backward from the selection frame, and
returns the same `GuideResult`; crops, MediaPipe Heavy on every frame and the Heavy retries are unchanged.
Where SAM 3 cannot run the job falls back to SAM 2.1 (then to MediaPipe tracking), keeps Heavy and the gate,
and records `tracker_fallback_reason`.

SAM 3 mode adds an **identity gate** (`vision/identity_gate.py`, version 2) between the masks and the crops:
* the anchor look is an HSV histogram (12×4×4) inside the eroded mask on the selection frame and on unbroken
  samples within 0.6 s of it, plus looks confirmed later (at most one per second, bank of 8);
* a verified sample stops verification when the tracker loses the dancer, when the mask jumps away from the
  last *verified* sample (> 35 % of the box diagonal, or area × 1.8), or when its look is > 0.50 from every
  banked look (Bhattacharyya); this replaces the tracker's own jump flags, which compare with the last
  trusted sample and therefore stay set for every later sample once a dancer moves on;
* after a break, two consecutive samples that look right (≤ 0.40) and do not jump between themselves
  re-verify the dancer (retroactively from the first); everything else guides nothing — those frames are
  gaps (`lost` or `ambiguous`), never filled by the crop tracker — except frames less than half a sample
  interval from a verified sample, which keep that sample's box (the usual crop checks still apply);
* an unverified stretch that reaches the clip start or end, or lasts ≥ 1 s, is listed as an anchor request
  ("Fix tracking here"). Re-acquisitions record `reappeared_s`, `verified_s`, `delay_s` and `gap_s`.

**Jump check — the default SAM 2.1 mode since 2026-12-01** (`recovery.jump_check`, the gate in mode
"jumps"). Only the jump handling above: a sample that jumps away from the last *trusted* sample stops
guiding, and a moved mask is trusted again after two stable samples that look like the anchor. It replaces
the cascading flags of `sam2_guide.flag_changes`, which compare every later sample with the last trusted
one before a jump. Unlike the gate it does not break on a look change alone, accepts the first mask after
a loss as before, holds no frames as gaps (the crop tracker still covers unguided frames) and makes no
anchor requests. It changes the cache key of default Thorough analyses; earlier analyses keep their results.

The look thresholds (0.50 / 0.40) were chosen before measuring and then checked, unchanged, on the SAM 2.1
masks of the benchmark clips (same-dancer distances: median 0.18–0.23, 90th percentile 0.23–0.36, maximum
0.47). The gate's *logic* was revised once on these same clips (version 1 → 2: jumps judged against the last
verified sample; boundary frames hold a verified box) after a first run exposed both problems, so the group
clip is not an independent test of version 2.

### Tracker benchmark: SAM 2.1 vs SAM 3 with Heavy

Run `make benchmark-trackers` (`scripts/benchmark_trackers.py`). It runs the real `pose_analysis` job through the API in an isolated data folder on three clips, with identical clip, dancer box, frame plan and MediaPipe Heavy settings per pair. Only `tracker` differs. SAM 2.1 masks are computed once per clip and dancer and reused (their time is added back).
- **group_labeled:** the hand-labeled Hiplet crop: exit, return, occlusion, kick.
- **crossing:** Hiplet 0.5–5.5 s, two dancers; overlapping tracks count as switches.
- **solo:** a copy of the user's Download (11).mp4.

Measured on the Apple M1 on 2026-12-01 (run `data/benchmarks/sam3/run-20261201`, gate version 2). **SAM 3 itself did not run** (no CUDA, no checkpoint). The "SAM 3 request" column is the request's recorded fallback: SAM 2.1 masks + the identity gate + Heavy.

| Measure | SAM 2.1 + Heavy, old default | **SAM 2.1 + jump check + Heavy, new default** | SAM 3 request (fallback + gate) |
|---|---:|---:|---:|
| Group: frames with pose / all 12 limb joints | 57.6 % / 16.9 % | 62.7 % / 20.3 % | 63.6 % / 20.3 % |
| Group: knees L/R, ankles L/R reliable | 47.5/54.2, 49.2/53.4 % | 48.3/55.1, 52.5/54.2 % | 49.2/55.1, 53.4/55.1 % |
| Group: 19 labeled frames correct / wrong dancer / no pose | 10 / 0 / 9 | 12 / 0 / 7 | 12 / 0 / 7 |
| Group: reacquire after the labeled return | 0.15 s | 0.15 s | 0.10 s |
| Group: knee / ankle error vs labels | 11.96 px (12 pts) / 14.94 px (16) | 12.22 px (14) / 13.97 px (18) | 12.40 px (14) / 13.96 px (18) |
| Group: total time | 63.4 s | 71.9 s | 64.4 s |
| Crossing: wrong-dancer switch events, max track IoU | 0, 0.306 | 0, 0.306 | 0, 0.306 |
| Crossing: pose on dancer 2 / 3 | 96.0 / 97.3 % | identical | identical |
| Solo: pose / knees L/R / ankles L/R | 99.1 / 58.8/68.8 / 67.6/69.4 % | identical | identical |
| Solo: total time | 199.9 s | 187.6 s | 188.1 s |

- The group gain (new default: frames 112–117, none lost; the gate also keeps frame 61) comes from judging jumps against the last trusted sample. SAM 2.1's own jump flags had cascaded from 2.1 s (20 in a row), which switched mask guidance off for the rest of the clip.
- The new default's extra 8.5 s on the group clip is real work: more frames get mask-guided Heavy and mask-checked leg retries.
- The kick (frame 19), a half-visible dancer at the frame edge, and a fast turn on the solo clip lose the pose under both configs with a good mask; that is a MediaPipe Heavy limit.
- Contact sheet: `data/benchmarks/sam3/run-20261201/visuals/contact_sheet.png` (local; real frames). Discussion and open decisions: `Dancevision/Benchmarks/SAM 2.1 vs SAM 3 + Heavy.md`.

**Fix tracking here** (`vision/repair.py`). A new analysis copies the original and re-tracks one
interval (gap ± 1 s) forward and backward from a corrected box with Thorough tracking; the comparison
is re-computed with it non-destructively; `use-analysis` switches back. Playback estimates for gaps
≤ 0.25 s bounded by reliable poses of the same dancer (torso continuity) are drawn dashed by the
frontend only — never stored, scored or used for feedback.

## Motion events (experimental, format 2)

`GET /api/comparisons/{id}` returns each dancer's events on their own working-video clock. Their
original anatomical sides, frame numbers, support ranges and sample counts, model and pose-pipeline
version, units, coordinate frames, and unavailability reasons are stored with the comparison. Raw
landmarks need visibility ≥ 0.55 and must be inside the image on a tracked frame. The existing spike
check removes isolated out-and-back jumps. Candidate windows split at missing samples or gaps over
120 ms. Playback pose estimates are excluded. Coverage counts eligible observed samples and records
clipping, uncertain identity and other joint failures separately.

- **Landing.** The heel/toe midpoint descends at ≥ 0.7 torso lengths/s and then stays below 0.35
  torso lengths/s for at least 120 ms. This marks apparent foot contact in the image. A clear pelvis
  low point within 0.5 s of that plant must dip by at least 0.08 torso lengths from the contact frame.
  The result also records projected pelvis height over that foot. Straightening starts at the first
  visible pelvis rise of ≥ 0.03 torso lengths with ≥ 6° of knee opening over at least 75 ms. When
  support ends early, the result records why the measurement is missing.
- **Extension.** A local elbow-angle peak needs 12° of prominence. Reach is projected shoulder-to-wrist
  distance in torso lengths. Hold duration is the observed span within 5° of the peak. The centre of
  a flat peak over 150 ms is a representative frame and has no timing measurement.
- **Path.** Between consecutive same-side plants or extensions, the foot midpoint or wrist is recorded
  relative to the pelvis in torso-aligned 2D axes. The path requires continuously supported observed
  joints. Paired paths report length and net-displacement differences, and RMS displacement error
  after matching nearest observed frames at equal fractions of each path's duration. The 2D payload
  records calibrated floor travel as unavailable.
- **Rotation.** The opt-in Precision 3D result includes `event_rotations` tied to the comparison
  result that supplied the events. Torso and pelvis yaw are measured relative to each clip's typical
  facing at its own event frame. Numeric comparisons require Precision 3D's numeric reliability
  level and sufficiently low flip-test disagreement in both event frames. Missing estimates and
  unreliable depth have explicit reasons. The separate Precision 3D `floor` data describes the
  engine's floor-travel estimate.

The comparison job saves reliable reference audio beats when available. A confirmed event clock
records the full musical overlap before movement alignment can select a different repetition.
The API applies the latest `practice.json` layout to those beats or to manually spaced counts.
Count 1 edits relabel and
re-pair saved observations without running inference or rewriting `result.json`. Pairs must share
a phrase, kind and corresponding anatomical side. On mirrored comparisons the sides are swapped.
The search is bounded to 350 ms and uses a reliable movement match to help resolve repetitions.
Candidates must be mutually closest with a 100 ms margin over competitors. Low points pair only
when their plants pair. With no usable reference count grid, the events remain available without
pairs. With ambiguous or unavailable music sync, reliable movement alignment can support form
pairs and timing is withheld. When the clips share a confirmed clock, timing is the performance
event minus its expected performance timestamp. Form uses each dancer's own event and 2D geometry
requires comparable views. Saved results with version 1 events or without an event block remain
readable. This data does not enter coaching.

### Local footage audit

Three attributed recordings were hand-labelled by stepping through frames before inspecting any
detector output. The audit uses only the listed observable windows and a ±120 ms one-to-one
tolerance. Misses include inadequate pose coverage. False events are unmatched candidates inside
the reviewed windows. Kathak and Whine Up were kept out of tuning in their entirety. Hiplet alone
was used to check pairing on repeated movements. The detectors' thresholds were set without fitting
to these annotations. The labels and local MediaPipe Full CPU run are in
`backend/tests/test_motion_events_footage.py`. Source attribution is in `data/samples/ATTRIBUTION.md`.

| Recording and reviewed event | Labels | Original detector matched / missed / false | Format 2 matched / missed / false | Matched timing MAE, original → format 2 | Measurable frames, format 2 |
|---|---:|---:|---:|---|---:|
| Hiplet repeated phrase, left elbow peak | 6 | 5 / 1 / 0 | 6 / 0 / 0 | 38 → 41 ms | 75 / 75 |
| Hiplet, right foot plant | 2 | 0 / 2 / 0 | 0 / 2 / 0 | — | 43 / 43 |
| Hiplet, right landing low point | 2 | 0 / 2 / 0 | 0 / 2 / 0 | — | 38 / 38 |
| Kathak profile view, left elbow peak | 1 | 0 / 1 / 1 | 0 / 1 / 0 | — | 26 / 27 |
| Whine Up, right elbow peak | 1 | 0 / 1 / 0 | 0 / 1 / 0 | — | 0 / 8 |
| Whine Up, right foot plant | 1 | 0 / 1 / 0 | 0 / 1 / 0 | — | 0 / 7 |

The format 2 Hiplet elbow matches averaged 14 ms early relative to the manual labels. The Whine Up
crossing obscured the selected dancer on all four sampled frames and yielded no events there.
The identical Hiplet pose sequence produced six paired labelled peaks with zero timing and angle
differences. Retiming the sequence by −200 ms and +200 ms recovered the direction in six of six
pairs each, with 0 ms error at the reported precision. These are controlled retimings of observed
poses. Separate synthetic sequences recovered all 12 event-timing directions, four of four
shallow/deep landing directions, and four of four reach directions. Synthetic tests also cover
same-clip and altered paths, timing after an alignment jumps to another repetition, mirroring,
clipped or unreliable frames, ambiguous sync, phrase boundaries, and orientation reliability.

Real early/late and shallow/deep takes of matched choreography are still needed. The profile
sample is from a different session and supplies no paired same-move camera-angle control. Foot and
landing detection missed every labelled example in this small audit. Straightening, reach, hold,
body-relative paths, and event-level rotation need labelled footage before coaching can use them.

## Precision 3D (opt-in, 2026-11)

**What runs.** `POST /api/comparisons/{id}/precision3d` (Studio: *Run Precision 3D*) needs a music
clock — an offset confirmed by the user, a confident audio match, or the same recording — and
requests a Thorough + **Heavy** analysis of both videos with the same settings (completed analyses
are reused, so the reference is analysed once for all takes). A `precision3d` job (compute lane)
waits for them, then per analysis builds and caches `motion3d.npz` and `motion3d_job.json`, and
writes `precision3d.json` next to the comparison result. Failed stages fail the job with the reason
(never skipped); *Try again* re-requests what is missing.

**3D model.** GVHMR (first choice) and WHAM (fallback) cannot run here: both need the licence-gated
SMPL-X / SMPL body models (registration at smpl-x.is.tue.mpg.de and smpl.is.tue.mpg.de) plus their code
and checkpoints; `motion3d_status()` lists every missing file. The working backend is MediaPipe Pose
Landmarker Heavy *world landmarks* (estimated metric 3D per frame, hip-centred) on the Thorough
tracking (SAM 2-guided crops, retries of weak spans). `motion3d_job.json` records the working video
(sha256), frame plan, per-frame dancer boxes and selection, so a future GPU worker can run another
model on exactly the same frames and crops and write the same `motion3d.npz` format
(`dancevision.motion3d/1`: timestamps, frame indices, joints (T, 21, 3), validity, pelvis/torso
rotation and yaw, floor position, quality flags — occluded, identity uncertain, lost, recovered —
segment lengths and the model version incl. the model file's sha256).

**Flip test.** On a real clip and its mirrored copy MediaPipe's world landmarks were *not*
mirror-consistent (pelvis yaw +35° vs −16° where −35° was expected; the 3D elbow angle differed by
19° on average), and the first version produced a false "turn your upper body" correction on that
same-clip control. Frame-to-frame noise cannot reveal such a bias. So every tracked frame is analysed
again on the horizontally mirrored crop (padded square around the tracked box; the detection matching
the tracked dancer's 2D joints), mirrored back (x → −x, left/right swapped), and **averaged** with the
original estimate; the per-frame **disagreement** between the two is kept as the evidence of how far
each metric can be trusted.

**Metrics** (body-relative, normalised by each dancer's own segment lengths): knee bend, elbow
extension, sideways and forward torso lean, landing depth (pelvis height over the lower foot relative
to the dancer's own standing height — 90th percentile over the clip — in leg lengths), forward reach
(wrist ahead of the shoulder along the torso's forward axis / arm length), step depth (front foot
ahead of the pelvis / leg length), torso and pelvis turn (each segment's yaw relative to its own
typical direction over the clip). Landing depth and the turns are measured from each dancer's own
baseline because the flip test showed the model's *constant* part to be inconsistent: on the Hiplet
clips one estimate put a ~30° turn in the hips and none in the shoulders, the other the reverse
(shoulder-vs-hip twist differing by ~50°), and the vertical leg extent differed by ~8 % of the leg.
A constant difference between two dancers cannot be separated from that bias with one camera. Floor travel (sideways, from the image and the dancer's height)
is reported separately; distance to the camera is not measured. Moments are paired on the **music
clock** (`expected_perf_times_s`), so a late dancer shows up as a different posture at the count.
Frames with uncertain identity or no pose are left out.

**What may be shown** (per metric, for this pair of views and this coverage):

* `hidden` — coverage < 40 %, or the flip-test disagreement (median, both videos combined) exceeds the
  smallest difference worth correcting;
* `numeric` — coverage ≥ 60 %, noise ≤ ⅓ of that threshold, flip disagreement ≤ ½ of it, and for
  depth-dominant metrics (forward lean, reach, step depth, turns) both views side-on or three-quarter;
* `direction` — otherwise (only which way to change).

A **correction** is the clearest consistent difference at one count (≥ 3 samples, ≥ 60 % covered,
same sign in ≥ 70 % of them, mean ≥ threshold) that is also ≥ 2× the flip-test disagreement *at that
count*. It names the 8-count and count (the Studio's own layout, `beat_grid` mirrors
`frontend/src/lib/counts.ts`), the body part (the performer's own side when compared mirrored), the
direction, an amount only when `numeric`, and a loop around the count. Everything is labelled
"estimated 3D"; the 2D feedback stays on the page.

**Replay.** Both dancers on the reference grid paired by the music clock, each turned by their own
median facing direction to face a common virtual camera and scaled to one body height; the Studio
draws them side by side or overlaid, follows the video playhead, and can be turned (front, ¾, side,
top, drag).

**GVHMR engine (optional).** `POST …/precision3d {"engine": "gvhmr"}` runs GVHMR (Shen et al.,
SIGGRAPH Asia 2024; code commit ee960bb, unmodified) in its own environment through
`backend/engines/gvhmr/worker.py`: the analysis's frames and the *selected dancer's* tracked boxes
(gaps interpolated and smoothed as upstream) → ViTPose-H 2D keypoints → HMR2 ViT-H features → SimpleVO
camera rotation → GVHMR → SMPL-X (neutral, 10 betas) → COCO-17 joints (GVHMR's regressor) + heel/big-toe
vertices, in DanceVision's camera axes, hip-centred. The flip test runs the whole pipeline again on the
mirrored video (camera rotation mirrored, not re-estimated). GVHMR's gravity-aligned world trajectory
gives the floor travel (furthest distance from the start). The worker writes a run record — engine,
code commit and whether upstream files were modified, sha256 of every checkpoint and of SMPL-X, the
device each stage actually used, versions, timings — which becomes the result's `model`, so a saved
result says which engine actually ran; both clips must show the same engine and weights. On an M1:
the ViT stages run on MPS, the GVHMR network and SMPL-X on the CPU (torch 2.3's MPS backend asserts
inside the network); 4 s of 1080p video (120 frames, with the flip pass) took 332 s (ViTPose 184 s,
HMR2 117 s, frames 13 s, SimpleVO 5 s, GVHMR + SMPL-X 3.5 s). Against upstream's own demo on the same
clip the worker's joints differ by 0.5 cm (median; 82 % of frames within 5 cm for every joint; larger
only mid-spin where a limb is hidden); GVHMR's flip disagreement there was 2.8 cm (median per joint).

**Measured (2026-11-24, Apple M1 CPU, Hiplet 1080p clips of 4.5 s, frontal views;
`tests/test_e2e_pipeline.py -k precision3d`).** No multi-view or motion-capture ground truth exists on
this machine, so no absolute 3D error is claimed. What was measured:

| | |
|---|---|
| Runtime per clip | Thorough + Heavy with SAM 2: 42–54 s · flip test: 11.5–12.8 s (≈ 90 ms/frame) · 3D comparison: < 0.1 s · a cached reference adds 0 s |
| Coverage | pose in 100 % of compared frames, all limbs 98–100 %, flip test matched 100 % |
| Controls (true difference 0) | clip vs its mirrored copy, and the same dancer framed differently: **no correction** |
| Reproducibility (same dancer, different framing; mean \|diff\|) | knee 1.0/1.8°, elbow 0.6/1.1°, sideways lean 0.4°, forward lean 1.1°, landing 0.004 leg, torso turn 0.9°, pelvis turn 1.8°, reach 0.02–0.03 arm, step 0.009 leg |
| Flip-test disagreement (both videos) | knee 4.7–9.2°, **elbow 16–30°**, sideways lean 3.7–7.5°, forward lean 3.6–3.8°, landing 0.04–0.07 leg, **reach 0.64–0.82 arm**, **step 0.18–0.26 leg**, torso turn 4.0–4.5°, pelvis turn 4.9–8.0° |
| Brief occlusion (legs covered 0.4 s) | 100 % of the covered frames flagged, legs excluded there, no correction |
| Changes injected at 8-count 1, count 5 into the real motion | deeper landing → found (knee, "bend less", ≈ 38°, numeric; landing depth itself hidden); right-arm forward reach → not found (reach and elbow hidden in frontal views); torso turned 35° left → found (upper body, "turn further to your right", direction only) |
| Different dancers (4 vs 5) | "8-count 1, count 8 · left knee: bend your left knee less (about 41°)" — matches the frames (reference on straight legs, dancer 5 deeply bent) |

So in **frontal views**: knee bend (and sometimes sideways lean) may show numbers; forward/sideways
lean, torso/pelvis turn and landing depth give directions; elbow extension, forward reach and step
depth are hidden (the 2D feedback covers elbows). Side or three-quarter footage — where depth metrics
could earn numbers — was not available for testing.

This document specifies how DanceVision turns two pose sequences (reference R, performance P)
into an alignment, measured differences, and confidence-aware feedback. Every number shown to
the user is computed by these deterministic methods — no language model produces measurements.

Principles
* Report geometric quantities (degrees, seconds, body-relative lengths), not an arbitrary score.
* Every feature and finding carries a reliability estimate with human-readable reasons.
* Single-camera depth is an estimate. Depth-dependent quantities get lower reliability and are
  labelled "estimated".
* Never smooth away intentional fast movement; never invent missing joints.

## 0. Pre-processing (per sequence) — `analysis/motion/preprocess.py`

1. **Confidence masking.** For feature computation a joint is *valid* in a frame when
   `conf >= 0.3` (2D) / `conf3d >= 0.3` (3D) and the frame is `detected`. Invalid → NaN.
2. **Spike removal.** A joint sample is an outlier when it jumps away by more than
   `0.35·L` (L = sequence body scale, §1) relative to the average of its neighbours *and* comes back
   (out-and-back within ≤ 2 frames). Sustained fast motion is untouched. Outliers → NaN, counted.
3. **Short-gap filling.** Gaps ≤ 3 frames (≤ 100 ms) are linearly interpolated and flagged
   `interpolated` (reliability × 0.8 for those frames). Longer gaps stay NaN.
4. **One Euro filter** (Casiez et al. 2012) per coordinate, `min_cutoff = 1.7 Hz`, `beta = 0.3`
   (per body-scale unit), `d_cutoff = 1.0 Hz`, run forward on the time grid. The adaptive cutoff
   rises with speed, so fast movements keep their amplitude. Acceptance test: a 0.25 s, 90° arm
   swing loses < 10 % of its peak-to-peak amplitude; stationary jitter is reduced > 40 %.
   Both raw and filtered series are kept; features use filtered.
5. **Resampling.** Features are evaluated on the original frame times, then resampled to a common
   analysis grid (default 15 Hz) for alignment/comparison with NaN-aware linear interpolation.

## 1. Body frames and normalization — `analysis/geometry/`

Notation (3D, estimated, camera axes X right, Y up, Z toward camera): `lh, rh, ls, rs` hips and
shoulders; pelvis `p = (lh+rh)/2`; chest (shoulder centre) `s = (ls+rs)/2`; `U = (0,1,0)` world up
(assumes an upright camera — warn when the median torso vector deviates > 35° from U).

* **Body scale** `L` = median over valid frames of `|s − p|` (3D) and `L2d` likewise in pixels.
  A *sequence-level* constant: per-frame normalization would erase chest contraction/extension.
* **Heading frame** (yaw-only; removes facing direction, keeps gravity):
  `x̂ = normalize((lh − rh) − ((lh − rh)·U) U)` (dancer's left, horizontal),
  `ŷ = U`, `ẑ = x̂ × ŷ` (dancer's forward, horizontal). Facing the camera ⇒ `x̂ ≈ +X`, `ẑ ≈ +Z`.
  Express vectors as `[v·x̂, v·ŷ, v·ẑ]`.
* **Pelvis yaw** (facing relative to camera) = `atan2(ẑ·X, ẑ·Z)` in degrees; 0 = facing camera,
  ±180 = back to camera, ±90 = profile. **Camera view class** per frame: |yaw| < 30° frontal,
  > 150° back, 60–120° side, else three_quarter.
* **Depth fraction** of a heading-frame axis `a` = `|a·Z|` (0 = in image plane, 1 = along the
  camera axis). Used by reliability (§3).
* **Angles** are computed with `atan2(|u×v|, u·v)` (numerically stable).

## 2. Features — `analysis/motion/features.py`

Each feature is a per-frame series with: `key, label, unit, region, side, values (T,),
validity (T,) bool, depth_dependence (T,) in [0,1], joints (list)`. Units: `deg`, `body_lengths`
(÷L), `ratio`. "−median" means the sequence median is subtracted (movement relative to the
dancer's own neutral), computed over valid frames.

Limb geometry (3D; 2D versions with suffix `_2d` from image-plane vectors)
| key | definition | region |
|---|---|---|
| `elbow_flexion_{l,r}` | 180° − ∠(shoulder−elbow, wrist−elbow); 0 = straight | arm |
| `knee_flexion_{l,r}` | 180° − ∠(hip−knee, ankle−knee) | leg |
| `shoulder_elevation_{l,r}` | ∠(elbow − shoulder, −(s − p)); 0 = arm down along torso, 90 = horizontal, 180 = overhead | arm |
| `hip_flexion_{l,r}` | ∠(knee − hip, −(s − p)) | leg |
| `dir_{segment}` | unit vector of each LIMB_SEGMENT (upper arm, forearm, thigh, shin, foot) in the heading frame | arm/leg/foot |
| `wrist_height_{l,r}` | ((wrist − s)·U)/L | arm |
| `ankle_height_{l,r}` | ((ankle − p)·U)/L | leg |

Torso, chest, pelvis (dance-specific)
| key | definition | depth-dependence |
|---|---|---|
| `torso_twist` | yaw(shoulder axis) − yaw(hip axis), wrapped to ±180°, + = shoulders turned to the dancer's left | `|x̂_shoulder·X|`: rotation about the vertical is hardest to see when the shoulder line is parallel to the image plane (dancer facing/back to camera) — small rotations then mostly change depth; easiest in profile |
| `torso_lean_forward` | atan2((s−p)·ẑ, (s−p)·U) | depth fraction of ẑ |
| `torso_lean_side` | atan2((s−p)·x̂, (s−p)·U) | depth fraction of x̂ |
| `pelvis_yaw` | facing direction (above) | `|x̂_hip·X|` (same reasoning as torso_twist) |
| `pelvis_tilt` | elevation angle of the hip axis above horizontal (lateral hip drop) | depth fraction of x̂ |
| `shoulder_tilt` | same for the shoulder axis | same |
| `chest_forward` | ((s − p)·ẑ)/L − median — upper-torso displacement forward(+)/back(−) relative to the pelvis: **chest extension (+) / contraction (−) proxy** | depth fraction of ẑ |
| `chest_lateral` | ((s − p)·x̂)/L − median — side-to-side chest isolation | depth fraction of x̂ |
| `torso_length` | \|s − p\|/L (contraction < 1, lengthening > 1) | mixed (0.5) |
| `head_forward` | ((head − s)·ẑ)/L − median; head = ear midpoint (fallback nose) | depth fraction of ẑ |
| `shoulder_shrug_{l,r}` | ((shoulder − p)·U)/L − median (shoulder isolation up/down) | low |
| `shoulder_forward_{l,r}` | ((shoulder − p)·ẑ)/L − median (protraction/retraction) | depth fraction of ẑ |
| `pelvis_shift_lateral` | ((p − mid_ankle)·x̂)/L − median (hips over feet, side) | depth fraction of x̂ |
| `pelvis_shift_forward` | ((p − mid_ankle)·ẑ)/L − median | depth fraction of ẑ |
| `pelvis_screen_x`, `pelvis_screen_y` | 2D pelvis position (px)/L2d − median: whole-body/hip translation in the image (camera-dependent; not depth) | 0 |
| `stance_width` | \|(la − ra)·x̂\|/L | depth fraction of x̂ |

We do **not** claim sternum displacement, spinal curvature, weight distribution or ground contact
forces: those are not observable from these landmarks/RGB footage.

Motion energy (for isolations, body rolls, timing): speed of a feature/vector, `|d/dt|`, computed
with central differences on the analysis grid, NaN-aware.

### Dance-specific analyses (windowed) — `analysis/motion/dance.py`
* **Chest isolation**: `E_chest` = mean speed of `(s − p)` in the heading frame /L;
  `E_pelvis` = mean speed of `(p − mid_ankle)` in the heading frame /L + mean speed of
  (`pelvis_screen_x`, `pelvis_screen_y`). Isolation index `I = E_chest / (E_chest + E_pelvis + ε)`.
  Reference windows (1.0 s, hop 0.25 s) with `E_chest` above its 70th percentile and
  above 0.15 L/s, and `I ≥ 0.6`, are *chest-isolation windows*; windows with `I ≤ 0.4` and high
  `E_pelvis` are *hip-isolation windows*.
* **Body roll**: chain head → chest → pelvis → knees; per link the forward displacement
  `((x − mid_ankle)·ẑ)/L` high-passed (subtract 2 s moving median). In reference windows (1.5 s)
  where ≥ 3 links move (std > 0.03 L), estimate consecutive-link lags by normalized
  cross-correlation (|lag| ≤ 0.4 s). Consistent positive lags down the chain = top-down roll;
  negative = bottom-up. Compare order and lags with the performance's aligned window.
* **Torso rotation**: range (p95−p5) of `torso_twist` per window; rotation windows where the
  reference range ≥ 15°.
* **Footwork**: foot plants = local minima of ankle speed below 0.3 L/s lasting ≥ 80 ms, only
  where heel/toe/ankle confidence is adequate; compare plant timing and stance width. If feet are
  unreliable (> 40 % of frames invalid), footwork findings are not generated and a warning says so.

## 3. Reliability model — `analysis/motion/reliability.py`

Per frame and feature, `r = c_joints × f_view × f_stability × f_interp`, then per finding
`confidence = mean_window(r_ref) ∧ mean_window(r_perf)` (min of the two) × `f_align` × `f_backend`:
* `c_joints`: min confidence of the feature's joints (0..1).
* `f_view = 1 − 0.6 × depth_dependence` (depth-only axis ⇒ 0.4).
* `f_stability`: from local jitter (median |acceleration| over ±0.2 s / L): 1 below 2 L/s², linearly
  down to 0.5 at 10 L/s².
* `f_interp`: 0.8 on interpolated samples.
* `f_align`: 1 − fraction of the window inside an unreliable alignment section (min 0.3).
* `f_backend`: 0.85 when reference and performance were analysed with different pose backends.

Levels: high ≥ 0.7, medium ≥ 0.45, low otherwise. Findings with `confidence < threshold`
(user setting, default 0.5) are returned with `suppressed = true` and hidden by default.
`reliability_reasons` lists every factor below 0.85 in plain words, e.g. "right wrist occluded in
38 % of frames", "forward/back motion estimated from single-camera depth (dancer faces camera)".

## 4. Temporal alignment — `analysis/alignment/`

**Expected mapping** (on-tempo): `g(t_ref) = perf_start + offset + (t_ref − ref_start) × ρ`, where
ρ = expected tempo ratio (`options.expected_tempo_ratio`, else `1 / practice_playback_rate`, else 1).
Offset sources, in priority: manual `sync_offset_s` → manual anchors → recording metadata
(`recording_offset_s`, Practice Studio) → audio cross-correlation (both have audio, peak
confidence ≥ 0.5) → trims (segments start together, offset 0). The chosen source is reported.

**Descriptor** per analysis-grid frame: 8 limb direction unit vectors (upper arm, forearm, thigh,
shin × 2) in the heading frame (24 dims), `torso_twist/60°`, `torso_lean_forward/45°`,
`torso_lean_side/45°`, plus first differences (velocity) weighted 0.5. Distance = mean over
dimensions valid in both frames (cosine distance per unit vector); if < 40 % of dims are valid,
cost = 95th percentile of costs (neither attracts nor blocks the path).

**Constrained DTW**: band of half-width `W = max_warp_s` (default max(1.5 s, 12 % of duration))
around `g`, not around the diagonal. Step pattern with slope limits [½, 2]: predecessors
(i−1, j−1), (i−1, j−2), (i−2, j−1); vectorized per row. Open begin/end within 1.0 s. Anchors:
DTW is solved piecewise between consecutive anchors (path forced through them).

**Mirror**: `mirror="auto"` runs DTW on P and P.mirrored(); mirrored is chosen if its mean path cost
is ≥ 10 % lower; the evidence string reports both costs. `on`/`off` force it.

**Outputs**: monotone piecewise-linear `f(t_ref)` sampled on the reference grid; local tempo ratio
(slope of f, smoothed over 0.5 s); local cost. **Unreliable sections**: cost z-score > 2.5 (median/
MAD) for ≥ 0.3 s; slope pinned at a limit for ≥ 1 s (warp saturation); frames where reliability
< 0.3 on either side. Merged and reported with reasons.

**Why slow execution is not "perfect timing"**: DTW matches poses regardless of speed, so the
timing error is measured *against the expected mapping*, not the DTW path:
`timing_error(t_ref) = f(t_ref) − g(t_ref)` (positive = late). The summary reports mean |error|,
median signed error, p90, and the fraction within 100 ms. Observed tempo ratio = slope of a robust
line fit of f.

**Limb-specific timing**: for each region with clear movement (speed peaks above the region's
75th percentile), cross-correlate reference region speed with performance speed sampled along
`g` (±0.5 s) in 2 s windows; the lag at the peak (if normalized correlation ≥ 0.5) is the limb's
timing offset → "Your arm movement occurred later than the reference" when lag ≥ 120 ms
consistently.

## 5. Comparison metrics — `analysis/motion/compare.py`

On aligned frame pairs (ref grid time t, perf at f(t)):
* Segment direction difference (deg) for each limb segment and for the torso (`s − p`) and
  shoulder-axis vectors in the heading frame.
* `overall_pose_difference_deg`: mean over reliable frames of the mean segment difference.
* `region_scores`: left/right arm (upper arm + forearm), left/right leg (thigh + shin), torso,
  feet when available: mean and p90 difference, reliable fraction.
* `pose_match_fraction`: fraction of reliable frames where every compared segment is within 20°.
* Signed feature differences (perf − ref) for every scalar feature, for findings and charts.

## 6. Feedback — `analysis/feedback/`

Windows: 1.0 s with 0.5 s hop on the reference grid (or beat-aligned counts when beats are
reliable). For each feature rule, compute window statistics, keep windows where the difference is
large **and consistent** (≥ 70 % of valid frames share the sign), merge adjacent windows with the
same rule and sign, then score `magnitude × confidence × duration` and keep the top findings
(max 25 unsuppressed; per-rule max 5).

| rule (kind) | trigger | message template |
|---|---|---|
| arm elevation (angle) | \|Δ shoulder_elevation\| ≥ 15° | "Your {side} arm remained {lower/higher} than the reference during this movement ({Δ}°)." |
| elbow (angle) | \|Δ elbow_flexion\| ≥ 20° | "Your {side} elbow was {more bent/straighter} than the reference ({Δ}°)." |
| knee (angle) | \|Δ knee_flexion\| ≥ 15° | "Your {side} knee was {more bent/straighter} …" |
| leg lift (angle) | \|Δ hip_flexion\| ≥ 15° | "Your {side} leg was lifted {less/more} …" |
| limb direction (position) | segment difference ≥ 25° without a scalar rule explaining it | "Your {side} {forearm/…} pointed in a different direction ({Δ}° off)." |
| torso rotation (amplitude) | ref twist range ≥ 15° and perf/ref range ≤ 0.65 or ≥ 1.5 | "Your torso rotation was {smaller/larger} {during count N}." |
| chest extension/contraction (amplitude) | ref chest_forward range ≥ 0.06 L; ratio ≤ 0.65 / ≥ 1.5 | "Your chest movement showed {less/more} estimated forward extension than the reference." |
| chest isolation (isolation) | ref chest-isolation window; perf E_pelvis/ref E_pelvis ≥ 1.8 and I drops ≥ 0.2 | "Your pelvis moved more than the reference during this chest isolation." |
| hip isolation (isolation) | ref hip-isolation window; perf E_chest/ref E_chest ≥ 1.8 | "Your chest moved more than the reference during this hip isolation." |
| hip amplitude (amplitude) | pelvis_shift_lateral or pelvis_screen_x range ratio ≤ 0.65 / ≥ 1.5 | "Your hip movement was {smaller/larger} than the reference." |
| shoulder isolation (amplitude) | shrug range ratio ≤ 0.6 / ≥ 1.6 with ref range ≥ 0.04 L | "Your {side} shoulder moved {less/more} than the reference." |
| body roll (sequence) | order differs, or lag ratio ≤ 0.5 | "Your body roll started from the {segment} instead of the {segment}." / "Your body roll was more compressed: {link} delay {x}s vs {y}s." |
| lean (angle) | \|Δ torso_lean_*\| ≥ 12° | "You leaned {more/less} {forward/back/to the side} than the reference." |
| facing (orientation) | \|Δ pelvis_yaw\| ≥ 30° for ≥ 0.5 s | "You faced a different direction ({Δ}° turned)." |
| region timing (timing) | lag ≥ 120 ms (late) or ≤ −120 ms (early), corr ≥ 0.5 | "Your {region} movement occurred {later/earlier} than the reference ({lag} ms)." |
| overall timing (timing) | \|timing_error\| ≥ 150 ms sustained ≥ 1 s | "You were {behind/ahead of} the reference timing by about {x} ms here." |
| footwork (footwork) | plant time lag ≥ 150 ms or stance width ratio outside [0.7, 1.4] | "Your {side} foot landed {later/earlier} …" / "Your stance was {narrower/wider} …" |

Severity by magnitude: angles minor < 20°, moderate < 35°, major ≥ 35°; ratios minor within
[0.5, 2] band edges, major beyond; timing minor < 150 ms, moderate < 300 ms, major ≥ 300 ms.

Every finding includes: reference and performance time ranges, body region/side, measurement
(statistic, ref value, perf value, difference, unit), confidence + level + reasons,
`estimated_depth`, a `detail` sentence explaining how it was measured, `joints` to highlight, and a
practice suggestion (ref range ± 0.5 s, playback 0.75× — 0.5× for major — focus joints, and a
rule-specific tip). Count labels ("count 4", "counts 3–4 of phrase 2") are used only when the
reference beat track is reliable, and are marked as estimated.

## 7. Audio — `analysis/audio/`
Mono 22.05 kHz PCM via ffmpeg → STFT (2048/512) → log-magnitude spectral flux onset envelope →
tempo by autocorrelation over 60–200 BPM with a log-normal prior (centre 115 BPM) → dynamic-
programming beat tracker (Ellis 2007) → confidence from autocorrelation peak salience and beat/
onset agreement (`available=false` below 0.3). Audio sync between two recordings: z-normalized
onset-envelope cross-correlation within ±10 s; confidence = peak prominence vs the next peak.

## 8. Validation
Unit tests build synthetic skeletons with known motions (arm raise of known angle, torso twist of
known range, chest displacement, time-warped copies, mirrored copies, injected spikes/gaps) and
assert recovered values, alignment accuracy (≤ 1 grid frame on known warps), mirror detection,
suppression behaviour and message selection. Integration tests run the full pipeline on real
footage (two dancers performing the same choreography in data/samples).
