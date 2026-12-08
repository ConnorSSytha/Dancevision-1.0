# Frontend specification

> **Release 0.1 implements:** Dashboard, Project Workspace (upload, processing progress/retry, trim,
> dancer box selection, Analyze & compare, comparisons list), Comparison Studio (synchronized
> players, pose overlays, gap badges, timeline, findings with replay, feature chart, summary) and a
> System page. Practice Studio (webcam), Progress History, the 3D viewer, SAM 2 tools and the
> re-align panel described below are planned for later releases and are not in the UI.

React 19 + TypeScript (strict) + Vite 8 + Tailwind CSS v4 + React Query v5 + React Router v8.
Icons: lucide-react. React Three Fiber v9 / drei v10 / three r187 are installed for the planned 3D
viewer but are not imported in release 0.1 (so they add nothing to the bundle). No other UI
libraries.

## Conventions
* Server state only through hooks in `src/hooks/queries.ts` (add hooks there if needed — keep the
  query-key scheme). Never call `fetch` directly; use `src/services/api.ts`.
* Types only from `src/types/api.ts` (generated from the backend). Do not hand-write API types.
* Live job progress: `useJob(id)`, `useLatestJobForTarget(id)`, `useActiveJobs()` from
  `src/hooks/useJobs.ts`. The WebSocket bridge already invalidates queries on job state changes.
* UI primitives from `@/components/ui` (Button, Card, Badge, StatusPill, ReliabilityBadge,
  SeverityBadge, ProgressBar, EmptyState, ErrorBanner, Callout, Stat, Tabs, SegmentedControl,
  Input, Select, Switch, Slider, Modal, ConfirmDialog, PageHeader, SectionTitle, Kbd).
* Video: `VideoPlayer` (+ `usePlayerShortcuts`), `PoseOverlay`, `MaskOverlay` from
  `@/components/video/*`. Overlays align to the letterboxed content box and mirror with the video.
  `stageToVideo` converts clicks to working-video pixels (accounts for mirroring).
* Colors: semantic tokens only (`bg-surface`, `text-muted`, `border-border`, `text-accent`…).
  **Reference = `ref` (teal), performance = `perf` (coral)** everywhere (overlays, 3D, charts,
  legends). Severity: minor = info, moderate = warn, major = bad. Reliability: high = ok,
  medium = warn, low = neutral. In canvas/WebGL code resolve tokens with `resolveColor("--dv-ref")`.
* Every async view has loading, empty and error states (ErrorBanner shows the backend's hint).
* Desktop-first layout (≥ 1280 px wide), must not break at 1024 px.
* Times: `formatTime` (m:ss.ff); differences with units (°, ms, ×). Never present an
  "accuracy %"; `pose_match_fraction` must be labelled with its definition ("frames with every limb
  within 20° of the reference").
* Label estimated 3D/depth honestly: "Estimated 3D from a single camera — depth is approximate".

## Routes
| path | page | status |
|---|---|---|
| `/` | Dashboard | release 0.1 |
| `/projects/:projectId` | Project Workspace | release 0.1 |
| `/settings` | System (Settings) | release 0.1 |
| `/projects/:projectId/compare/:comparisonId` (`?t=<refTime>&finding=<id>`) | Comparison Studio | release 0.1 |
| `/projects/:projectId/practice` (`?section=12.5-18&rate=0.75&take=<videoId>`) | Practice Studio | planned |
| `/projects/:projectId/progress` | Progress History | planned |

## Pages

### Dashboard
New project (modal: name, description → navigate to workspace). Project cards: reference
thumbnail, name, take/comparison counts, latest + best overall pose difference (°) and latest
timing error, last activity, open/practice/delete (ConfirmDialog). Recent practice sessions
(links to the Comparison Studio). Improvement snapshot per project. System card: active
accelerator, backends (validated device + latency, or unavailable reason), link to Settings.
First-run empty state explaining the 3 steps (reference → your take → compare).

### Project Workspace
Workflow stepper: 1 Reference video · 2 Choose dancer · 3 Trim · 4 Your performance (upload or
record) · 5 Analyze & compare — each step shows done/pending.
* **Reference**: drag-and-drop upload (mp4/mov/m4v/webm/mkv; upload progress, then ingest job
  progress). Player with pose overlay (latest completed analysis) and SAM 2 mask overlay (selected
  completed segmentation), frame stepping, speed, mirror.
* **Trim**: range bar over the duration with draggable handles, "set start/end at playhead",
  numeric inputs, frame step; saved with `PATCH /videos/{id}` (`trim_start_s/trim_end_s`).
* **Choose dancer**: "Detect people at this frame" (`detect-people`) draws numbered boxes; click
  one to save `DancerSelection {method:"detected_person", box, person_index, time_s}`; or "Draw
  box" (drag on the stage; use `stageToVideo`) → saved as `method:"box"`. If SAM 2 is available:
  "Preview mask" (`segment-preview`) shows the mask, "Track dancer with SAM 2" creates a
  segmentation over the trim (job progress, quality: tracked fraction, lost segments listed with
  timestamps; click a lost segment to seek; "Add correction here" = draw a new box at that frame →
  `corrections`). If SAM 2 is unavailable show the reason (from system status) instead of the
  button.
* **Analysis controls**: backend (MediaPipe / RTMPose), variant, use SAM 2 track (when completed),
  processing fps (every frame / 15 / 10), max resolution, device preference; Analyze → job
  progress. Analyses list: status, backend/model, device used, processing time, frames,
  quality (detection rate, mean confidence, low-confidence joints, camera view, warnings), cached
  badge, delete.
* **Performances (takes)**: upload dropzone, "Record in Practice Studio" button; take cards
  (thumbnail, label, source, date, duration, status, trim + dancer selection editors, latest
  comparison summary). "Analyze & compare" → `POST /projects/{id}/comparisons` with
  `reference_video_id`, `performance_video_id`, analysis config, `options.mirror = "auto"` →
  navigate to the Comparison Studio (it shows the progress of the analysis + comparison chain).
* **Comparisons**: list with status/progress, overall pose difference, timing error, findings
  count, open/delete.
* Project actions: rename/description, delete derived data (ConfirmDialog), delete project.

### Practice Studio
Two panes: reference player (mirror ON by default — dancers usually learn facing the video;
speed; A–B loop of the practice section from the query string or adjustable handles) and webcam
preview (camera from Settings/`enumerateDevices`, preview mirrored per preference, resolution per
preference; microphone optional — recording audio enables audio-based sync).
Record flow: countdown overlay (preference seconds) → start `MediaRecorder` and reference playback
from the section start at the chosen rate simultaneously → stop automatically at the section end
(or Stop) → review the take (play it back) → Save / Discard / Save & compare. Saving uploads with
`source="webcam"`, `role="performance"`, `reference_video_id`, `practice_playback_rate`,
`practice_section_start_s/end_s`, and `recording_offset_s` = the reference time at which recording
started. Save & compare creates a comparison restricted to the section and navigates to it.
MediaRecorder mime preference: `video/mp4;codecs=avc1.42E01E,mp4a.40.2` → `video/mp4` →
`video/webm;codecs=vp9,opus` → `video/webm`. Note that the recorded file is not mirrored even when
the preview is. Handle errors: permission denied (instructions), no camera, recorder unsupported.
Loop-practice mode (no recording): reference section loops while the webcam preview shows.
Recent takes in this project listed with links to their comparisons.

### Progress History
Reference selector (when several). Custom SVG charts (responsive, hover tooltips, keyboard
accessible, consistent colors): overall pose difference per take (lower is better), timing error
per take, pose-match fraction, per-region differences (multi-line with region toggles), feature
trends (`feature_trends`). Sessions table (date, label, section, metrics, findings, link).
Recurring findings ("most frequent issues") with occurrences and links. Empty state when < 1
completed comparison; explain that at least 2 takes are needed for a trend.

### Settings
Sections: **Hardware** (CPU, RAM, accelerators + memory, library versions, ONNX Runtime providers,
per-backend validation table: device, ok, latency, error; "Re-validate" → `validate_models` job),
**Models** (backend cards: available / reason, variants, loaded + Unload; assets: downloaded, size,
license, gated notes, Download (job progress) / Delete), **Inference** (default backend, variants,
RTMPose box source, 3D backend, per-backend device preference auto/cpu/accelerator, CUDA index,
processing fps, max resolution, SAM 2 variant + sample fps, reliability threshold), **Capture**
(camera + mic select with live preview, mirror preview, countdown, resolution), **Storage** (data
dir, usage breakdown, free space, delete everything with typed confirmation "DELETE"),
**Privacy** (local-only explanation, network features, third-party notes, allow model downloads),
**Appearance** (dark/light theme stored in `localStorage["dv-theme"]` and applied to
`document.documentElement.dataset.theme`). Dirty-state tracking + Save.

### Comparison Studio
* The Studio uses a compact top bar to give the equal-sized videos the full page width. A shared
  transport sits immediately below both videos, with movement/music playback, pose overlays,
  mirroring, frame step, speed, looping, and **Clear selection**. The header has project navigation,
  comparison details, upload for another take, and deletion.
* The timeline groups numbered beat buttons into 8-counts over the reference audio waveform. Selecting a group or a beat seeks
  both clips. The current beat, playback loop, markers, findings, and hatched tracking gaps remain
  visible while using the tools below. Click a gap to start a tracking repair.
* Tools show in **Coaching**, **Music sync**, **Tracking**, **Measurements**, and **Precision 3D**
  tabs. The same video elements are used in every tab. Music sync puts auditionable offsets next
  to the manual beat editor and shows waveform excerpts decoded from the two local clips when
  available. The take upload and comparison workflow lives with Coaching. Measurements shows the
  detailed timeline layers, summary, and feature chart.
* Active job chain → progress view (stages, progress bars, cancel); failed → error + hint + Retry.
* **Synchronized side-by-side videos** (reference left, performance right) with pose overlays.
  The reference player is the master clock; the performance player follows `perf = f(ref)` from
  `result.alignment`: the DTW path `ref_times_s → perf_times_s` smoothed with a ±0.4 s moving average
  (the raw 15 Hz path is a staircase that made the follower stutter), piecewise-linear between knots,
  clamped at the ends. Paused / ended master (pause, play, seek, rate-change and ended events all
  trigger a sync): the follower pauses on exactly the mapped frame. Playing: drift is removed through
  the follower's playbackRate (target = speed × local slope − drift / 0.5 s, clamped to ½–2× the
  target so 0.25× practice stays slow); only drift > 0.2 s or leaving the aligned range seeks, never
  while a seek is pending (`components/comparison/useSyncedFollower.ts`).
  Overlays draw the pose of the frame on screen — frame ⌊t·fps⌋, the backend's `frame_index_at`
  rule — never a blend with the next frame; frames that are lost / ambiguous / not processed have no
  skeleton and show a gap badge; low-confidence frames are drawn dashed (`lib/pose.ts`). Sync mode toggle: **Movement-matched** (`f`) vs **Real time** (`expected_perf_times_s`,
  shows timing differences). Shared transport: play/pause, frame step, speed, loop selection.
  Optional "ghost" reference skeleton on the performance video (reference 2D pose at the aligned
  time, similarity-transformed so hips/shoulders match the performer). Mask overlays when the
  analyses used SAM 2. Mirror display toggle.
* **3D view** (`src/three/SkeletonViewer3D.tsx`): reference + performance skeletons from `kp3d` at
  the synchronized times; each centred at its pelvis, optional equal-torso scaling and "align
  facing" (yaw); side-by-side or overlaid; presets Front / Side / Three-quarter / Top; orbit
  rotate/zoom/pan; highlighted joints for the selected finding; joint trajectory trails (±1 s) for
  a chosen joint; floor grid; persistent label "Estimated 3D from a single camera — depth is
  approximate". If SAM 3D Body meshes exist (`has_mesh`), a mesh toggle; otherwise no mesh UI.
  Animation driven in `useFrame` from the player time source (no React state per frame).
* **Timeline** (reference time axis over the compared segment): playhead (click/drag to seek),
  finding markers (color by severity, region icon), unreliable alignment sections hatched,
  beats/count ticks when available, per-region difference heat strips (`series.region_diff_deg`),
  timing-error line (`series.timing_error_s`).
* **Findings panel**: filters (region chips, severity, kind, "show low-confidence" toggle for
  suppressed), sort by time / importance. Card: message, ref/perf time ranges, measurement (ref vs
  perf with units, difference), ReliabilityBadge + expandable reasons, "estimated depth" tag, detail,
  tip. Actions: Replay (seek + loop the practice range at the suggested speed), Show in 3D
  (highlight joints), Practice (→ Practice Studio with section + rate).
* **Summary**: overall pose difference, pose-match fraction (with definition), timing mean |error|,
  median signed (behind/ahead), observed vs expected tempo, reliable fraction, camera views
  (warn if they differ), warnings.
* **Feature charts** tab: `series.features` pairs (ref vs perf on the reference axis).
* **Re-align panel**: mirror auto/on/off, manual offset (±10 s slider + numeric), "mark these two
  moments as matching" (adds an anchor from the current ref/perf times), section restriction,
  Re-run → `POST /comparisons/{id}/realign`.

## Practice pair and shared transport (2026-11)

* `components/video/VideoPair.tsx` — reference | performance in two equal-size areas. Side by side the
  stage height is shared (the largest height at which either clip fills its column, capped at 68 % of
  the viewport), so two portrait clips have identical visible image heights; narrow containers stack
  at full width. Expanding a side is CSS-only (no remount): playheads, overlays and drafts survive.
  Players opt in with `stageClassName={PAIR_STAGE_CLASS}`; controls never sit over the image.
* `components/project/PairColumn.tsx` — workspace editor for one side (player, pose overlay, dancer
  selection as a draft box in video pixels + Save, trim editor). Keyboard shortcuts drive the active
  side only. `VideoPanel` is now the compact list row (status, retry, "Show in pair", delete).
* `components/comparison/SharedTransport.tsx` — the Studio's only playback controls: play/pause,
  seek (scrub value kept locally until the player reaches it), frame steps, loop, speed, mirror of
  your video, Movement/Music sync toggle. It drives the reference; `useSyncedFollower` moves your
  video through the active mapping and re-syncs after the follower's own seek completes.
* `components/comparison/BeatSyncPanel.tsx` + `lib/beatSync.ts` — mark the same beat in each clip
  (clips unlinked meanwhile), preview the offset client-side, adjust by frame/0.1 s, save
  (`anchors`), show `pending_realign`.
* `components/comparison/TryNextCard.tsx` + `lib/coaching.ts`, `AnotherTakeCard.tsx`,
  `TakeComparisonCard.tsx` — local coaching tip with replay, upload of another take from the Studio,
  and the take-vs-take result.
* `VideoPlayer` seeks and steps by frame index (`floor(t·fps + ε)`, the overlays' rule), so stepping
  back one frame always lands on the previous frame.
* `components/comparison/BeatSyncPanel.tsx` — "Confirm music sync" block for ambiguous audio
  (auto-preview of the strongest candidate, audition, one-click confirm), plus the same-beat picker.
* `components/comparison/CountsLane.tsx` + `lib/counts.ts` — 8-count sections under the timeline
  (same horizontal scale), Count 1 / second-beat / custom markers (drag, rename), section loop and
  reliable findings; saved through `PUT /comparisons/{id}/practice`.
* `components/comparison/FixTrackingPanel.tsx` — opened from a timeline gap; box on a nearby frame →
  `POST /comparisons/{id}/repair`; progress of the repair and the re-computation; the tracking badge
  offers "use original tracking". `lib/pose.ts gapEstimateAt` + `PoseOverlay estimate` draw the
  dashed playback-only estimate for very short gaps.
* `components/comparison/Precision3DPanel.tsx` + `lib/precision3d.ts` — opt-in Precision 3D
  (`GET/POST /comparisons/{id}/precision3d`, polled while its job runs): progress of both Thorough +
  Heavy analyses and the 3D job, the one correction (count, body part, direction, *Loop this count* →
  the Studio's `loopSection`, music clock), the metric table (numbers only for `numeric`), and the 3D
  replay canvas (orthographic virtual camera, presets and drag, follows the reference playhead,
  highlights the correction's joints at its count). Stale/counts-changed results say so.
* The throttled playhead clocks (`usePlayerTime`, the player's time readout) apply the last update of
  a burst after the throttle window, so a paused seek never leaves a stale time behind.
