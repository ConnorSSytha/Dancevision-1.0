#!/usr/bin/env node
/**
 * Browser end-to-end journey for DanceVision (headless Google Chrome via playwright-core), run
 * against the production build started with ./start.sh. Every run creates a FRESH project, so
 * existing data is left untouched.
 *
 *   node e2e/run.mjs setup      new project; actionable upload errors; upload, play, seek, trim, select dancers
 *   node e2e/run.mjs persisted  (after restarting the app) project, videos and trims are still there
 *   node e2e/run.mjs compare    Analyze & compare (real CPU MediaPipe); Comparison Studio: synchronized
 *                               play/seek/pause, overlays on the displayed frame, gaps, findings, timing
 *   node e2e/run.mjs reopen     (after restarting the app) the saved comparison reopens by URL with
 *                               videos, trims, overlays and findings — without re-running inference
 *
 * Env: BASE_URL (default http://127.0.0.1:8000), REF_VIDEO, PERF_VIDEO, E2E_STATE, E2E_SHOTS.
 * Exit code 0 = all checks passed.
 */
import { chromium } from "playwright-core";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";

const BASE = process.env.BASE_URL ?? "http://127.0.0.1:8000";
const ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname), "../..");
const REF = process.env.REF_VIDEO ?? path.join(ROOT, "data/samples/hiplet_voa.webm");
const PERF = process.env.PERF_VIDEO ?? path.join(ROOT, "data/benchmarks/e2e/performance_dancer5.mp4");
const STATE = process.env.E2E_STATE ?? path.join(ROOT, "frontend/test-results/e2e-state.json");
const SHOTS = process.env.E2E_SHOTS ?? path.join(ROOT, "frontend/test-results/e2e");
const PHASE = process.argv[2] ?? "setup";

// Dancer boxes measured on the frame at t = 1.0 s (see backend/tests/test_e2e_pipeline.py).
// Dancers 4 and 5 are line dancers performing the same choreography; both stay isolated until ~5.5 s.
const REF_DANCER_BOX = [1240, 545, 1378, 806]; // dancer 4 in the 1920x1080 reference
const REF_SELECT_TIME = 1.0;
const PERF_SELECT_TIME = 0.4; // = reference t 1.0 (the performance clip starts 0.6 s later)
// Dancer 5 in the 960x720 crop: ((1476-1200)*960/720, (506-380)*720/540, ...).
const PERF_DANCER_BOX = [368, 168, 633, 580];
const REF_TRIM = [0.5, 5.5];
const PERF_TRIM = [0.0, 4.9];

fs.mkdirSync(SHOTS, { recursive: true });
fs.mkdirSync(path.dirname(STATE), { recursive: true });
const results = [];
const check = (name, ok, detail = "") => {
  results.push({ name, ok, detail });
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${detail ? ` — ${detail}` : ""}`);
  if (!ok) throw new Error(`check failed: ${name} ${detail}`);
};
const note = (msg) => console.log(`NOTE  ${msg}`);
const loadState = () => (fs.existsSync(STATE) ? JSON.parse(fs.readFileSync(STATE, "utf8")) : {});
const saveState = (s) => fs.writeFileSync(STATE, JSON.stringify({ ...loadState(), ...s }, null, 2));
const shot = (page, name, fullPage = false) => page.screenshot({ path: path.join(SHOTS, `${name}.png`), fullPage });

async function api(pathname, init) {
  const r = await fetch(BASE + pathname, init);
  if (!r.ok) throw new Error(`${pathname} -> ${r.status} ${await r.text()}`);
  return r.status === 204 ? null : r.json();
}

/** Frame on screen at time t (frame i is displayed from i/fps), as the app's overlay computes it. */
const displayedFrame = (t, fps) => Math.max(0, Math.floor(t * fps + 1e-3));

/** The playback mapping the Studio uses: DTW path smoothed over ±0.4 s (lib/alignment.ts). */
function playbackMapping(alignment) {
  const xs = alignment.ref_times_s;
  const raw = alignment.perf_times_s;
  const n = Math.min(xs.length, raw.length);
  const dt = (xs[n - 1] - xs[0]) / (n - 1);
  const h = Math.max(0, Math.round(0.4 / (dt > 0 ? dt : 1 / 15)));
  const ys = [];
  for (let i = 0; i < n; i++) {
    const w = Math.min(h, i, n - 1 - i);
    let s = 0;
    for (let k = i - w; k <= i + w; k++) s += raw[k];
    ys.push(s / (2 * w + 1));
  }
  for (let i = 1; i < n; i++) if (ys[i] < ys[i - 1]) ys[i] = ys[i - 1];
  return (t) => {
    if (t <= xs[0]) return ys[0];
    if (t >= xs[n - 1]) return ys[n - 1];
    let lo = 0;
    let hi = n - 1;
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      if (xs[mid] <= t) lo = mid;
      else hi = mid;
    }
    return ys[lo] + ((ys[hi] - ys[lo]) * (t - xs[lo])) / (xs[hi] - xs[lo]);
  };
}

async function launch() {
  const browser = await chromium.launch({
    channel: "chrome",
    headless: true,
    args: ["--autoplay-policy=no-user-gesture-required", "--mute-audio"],
  });
  const context = await browser.newContext({ viewport: { width: 1600, height: 1000 } });
  const page = await context.newPage();
  const consoleErrors = [];
  const failed = [];
  const ranges = [];
  const writes = [];
  page.on("console", (m) => m.type() === "error" && consoleErrors.push(m.text()));
  page.on("pageerror", (e) => consoleErrors.push(`pageerror: ${e.message}`));
  page.on("request", (r) => {
    if (r.url().includes("/api/") && r.method() !== "GET") writes.push(`${r.method()} ${new URL(r.url()).pathname}`);
  });
  page.on("response", (r) => {
    const u = r.url();
    if (r.status() >= 500) failed.push(`${r.status()} ${u}`);
    if (u.includes("/media") && r.status() === 206) ranges.push(r.headers()["content-range"]);
  });
  return { browser, page, consoleErrors, failed, ranges, writes };
}

async function videoPlays(page, panel, expectedDuration) {
  const video = page.locator(`[data-testid=pair-column-${panel}] video`).first();
  await video.waitFor({ state: "attached", timeout: 30_000 });
  const info = await video.evaluate(async (v) => {
    if (v.readyState < 1) await new Promise((res) => v.addEventListener("loadedmetadata", res, { once: true }));
    v.muted = true;
    const seekTo = Math.min(5, v.duration / 2);
    v.currentTime = seekTo;
    await new Promise((res) => v.addEventListener("seeked", res, { once: true }));
    const afterSeek = v.currentTime;
    await v.play();
    await new Promise((res) => setTimeout(res, 1200));
    v.pause();
    return { duration: v.duration, afterSeek, advanced: v.currentTime - afterSeek, w: v.videoWidth, h: v.videoHeight, err: v.error && v.error.message };
  });
  check(`${panel} video loads (no media error)`, !info.err, info.err ?? `${info.w}x${info.h}`);
  check(`${panel} video duration`, Math.abs(info.duration - expectedDuration) < 0.25, `${info.duration.toFixed(2)} s`);
  check(`${panel} video seeks`, info.afterSeek > 0.5, `currentTime after seek ${info.afterSeek.toFixed(2)} s`);
  check(`${panel} video plays`, info.advanced > 0.5, `advanced ${info.advanced.toFixed(2)} s in 1.2 s`);
  return info;
}

async function typeTrim(page, panel, start, end) {
  const root = page.locator(`[data-testid=pair-column-${panel}]`);
  await root.getByLabel("Trim start seconds").fill(String(start));
  await root.getByLabel("Trim start seconds").press("Enter");
  await root.getByLabel("Trim end seconds").fill(String(end));
  await root.getByLabel("Trim end seconds").press("Enter");
}

async function saveTrim(page, panel) {
  const root = page.locator(`[data-testid=pair-column-${panel}]`);
  await root.getByRole("button", { name: "Save trim" }).click();
  await root.locator("[data-testid=trim-editor]").getByText("saved", { exact: true }).waitFor({ timeout: 15_000 });
}

async function trimInputs(page, panel) {
  const root = page.locator(`[data-testid=pair-column-${panel}]`);
  return [await root.getByLabel("Trim start seconds").inputValue(), await root.getByLabel("Trim end seconds").inputValue()];
}

async function selectDancer(page, panel, timeS, box, videoSize) {
  const root = page.locator(`[data-testid=pair-column-${panel}]`);
  const video = root.locator("video").first();
  await video.evaluate(async (v, t) => {
    v.pause();
    v.currentTime = t;
    await new Promise((res) => v.addEventListener("seeked", res, { once: true }));
  }, timeS + 0.5 / 29.97);
  await root.getByRole("button", { name: /Select dancer|Redraw dancer box/ }).click();
  const layer = root.locator("[data-testid=box-draw-layer]");
  await layer.waitFor();
  // Map working-video pixels to screen pixels (object-fit: contain inside the stage).
  const bb = await layer.boundingBox();
  const scale = Math.min(bb.width / videoSize[0], bb.height / videoSize[1]);
  const ox = bb.x + (bb.width - videoSize[0] * scale) / 2;
  const oy = bb.y + (bb.height - videoSize[1] * scale) / 2;
  const [x1, y1, x2, y2] = box;
  await page.mouse.move(ox + x1 * scale, oy + y1 * scale);
  await page.mouse.down();
  await page.mouse.move(ox + ((x1 + x2) / 2) * scale, oy + ((y1 + y2) / 2) * scale, { steps: 5 });
  await page.mouse.move(ox + x2 * scale, oy + y2 * scale, { steps: 5 });
  await page.mouse.up();
  // The drawn box is a draft (kept in video pixels) until it is saved.
  await root.locator("[data-testid=box-draft]").waitFor({ timeout: 5_000 });
  await root.locator("[data-testid=save-selection]").click();
  await root.locator("[data-testid=dancer-selection]").getByText("selected", { exact: true }).waitFor({ timeout: 15_000 });
}

// ------------------------------------------------------------------------------------------ setup
async function phaseSetup() {
  const { browser, page, consoleErrors, failed, ranges } = await launch();
  try {
    await page.goto(BASE);
    await page.getByRole("heading", { name: "Projects" }).waitFor();
    check("app opens on the Dashboard", true, BASE);
    await shot(page, "01-dashboard");
    const projectName = `E2E journey ${new Date().toISOString().slice(0, 19).replace("T", " ")}`;
    await page.getByRole("button", { name: "New project" }).first().click();
    await page.locator("#project-name").fill(projectName);
    await page.locator("#project-desc").fill("Browser journey: reference = dancer 4 (Hiplet clip), performance = dancer 5 (separate crop)");
    await page.getByRole("button", { name: "Create project" }).click();
    await page.waitForURL(/\/projects\/[0-9a-f]{32}$/);
    const projectId = page.url().split("/").pop();
    check("new project created from the Dashboard", !!projectId, `${projectName} (${projectId})`);

    // Actionable errors: an unsupported file is refused with a reason before anything is uploaded…
    const notes = path.join(SHOTS, "notes.txt");
    fs.writeFileSync(notes, "this is not a video");
    await page.locator("[data-testid=file-input-performance]").setInputFiles(notes);
    const refused = page.getByRole("alert").filter({ hasText: "Upload failed" });
    await refused.waitFor({ timeout: 10_000 });
    const refusedText = (await refused.innerText()).replace(/\s+/g, " ");
    check("unsupported file refused with a reason", /video|format|support/i.test(refusedText), refusedText.slice(0, 160));
    // …and a damaged video fails processing with a message, a recovery hint, Retry and Delete.
    const corrupt = path.join(SHOTS, "damaged_take.mp4");
    fs.writeFileSync(corrupt, crypto.randomBytes(256 * 1024));
    await page.locator("[data-testid=file-input-performance]").setInputFiles(corrupt);
    const failedPanel = page.locator("[data-testid=video-panel-performance]").filter({ hasText: "could not be processed" });
    await failedPanel.waitFor({ timeout: 90_000 });
    const failText = (await failedPanel.getByRole("alert").innerText()).replace(/\s+/g, " ");
    check("damaged video fails with an actionable message", /could not|damaged|Re-export|codec/i.test(failText), failText.slice(0, 200));
    const canRetry = await failedPanel.getByRole("button", { name: "Retry processing" }).isVisible();
    const canDelete = await failedPanel.getByRole("button", { name: "Delete", exact: true }).isVisible();
    check("failed processing offers Retry and Delete", canRetry && canDelete);
    await shot(page, "02-actionable-errors", true);
    await failedPanel.getByRole("button", { name: "Delete", exact: true }).click();
    await page.getByRole("dialog").getByRole("button", { name: "Delete video" }).click();
    await failedPanel.waitFor({ state: "detached", timeout: 15_000 });
    const cleaned = await api(`/api/projects/${projectId}`);
    check("failed upload removed without leftovers", cleaned.videos.length === 0, `${cleaned.videos.length} videos left`);
    const errorPathConsole = consoleErrors.splice(0); // the deliberate failures may log resource errors

    // Reference: the original 121 s WebM, uploaded through the UI.
    await page.locator("[data-testid=file-input-reference]").setInputFiles(REF);
    const sawUpload = await page
      .locator("[data-testid=upload-progress], [data-testid=job-progress]")
      .first()
      .waitFor({ timeout: 20_000 })
      .then(() => true)
      .catch(() => false);
    check("upload/processing progress shown", sawUpload);
    await shot(page, "03-reference-processing");
    await page.locator("[data-testid=pair-column-reference] video").waitFor({ timeout: 300_000 });
    await videoPlays(page, "reference", 121.42);
    check("browser streams with HTTP Range requests (206)", ranges.length > 0, ranges[0] ?? "");
    await typeTrim(page, "reference", ...REF_TRIM);
    await saveTrim(page, "reference");
    await selectDancer(page, "reference", REF_SELECT_TIME, REF_DANCER_BOX, [1920, 1080]);
    await shot(page, "04-reference-trimmed");

    // Performance: a different clip (960x720 crop around dancer 5, starts 0.6 s later).
    await page.locator("[data-testid=file-input-performance]").setInputFiles(PERF);
    await page.locator("[data-testid=pair-column-performance] video").waitFor({ timeout: 180_000 });
    await videoPlays(page, "performance", 10.41);
    // Typed-but-unsaved trim edits must survive saving the dancer box.
    await typeTrim(page, "performance", ...PERF_TRIM);
    await selectDancer(page, "performance", PERF_SELECT_TIME, PERF_DANCER_BOX, [960, 720]);
    const kept = await trimInputs(page, "performance");
    check("unsaved trim edit kept while the dancer is selected", kept[0] === "0.00" && kept[1] === "4.90", kept.join("–"));
    await saveTrim(page, "performance");
    await shot(page, "05-workspace-ready", true);

    const project = await api(`/api/projects/${projectId}`);
    const ref = project.videos.find((v) => v.role === "reference");
    const perf = project.videos.find((v) => v.role === "performance");
    check("both videos processed", ref.status === "ready" && perf.status === "ready", `${ref.width}x${ref.height} @ ${ref.fps} fps, ${perf.width}x${perf.height} @ ${perf.fps} fps`);
    check("reference trim saved", ref.trim_start_s === REF_TRIM[0] && ref.trim_end_s === REF_TRIM[1], `${ref.trim_start_s}–${ref.trim_end_s}`);
    check("performance trim saved", perf.trim_start_s === PERF_TRIM[0] && perf.trim_end_s === PERF_TRIM[1], `${perf.trim_start_s}–${perf.trim_end_s}`);
    check("dancer selections saved", !!ref.dancer_selection && !!perf.dancer_selection, `${JSON.stringify(ref.dancer_selection?.box)} / ${JSON.stringify(perf.dancer_selection?.box)}`);
    saveState({ projectId, projectName, referenceVideoId: ref.id, performanceVideoId: perf.id });
    if (errorPathConsole.length) note(`console messages during the deliberate error checks: ${errorPathConsole.length}`);
    check("no console errors", consoleErrors.length === 0, consoleErrors.slice(0, 3).join(" | "));
    check("no server errors", failed.length === 0, failed.slice(0, 3).join(" | "));
  } finally {
    await browser.close();
  }
}

// -------------------------------------------------------------------------------------- persisted
async function phasePersisted() {
  const { projectId, projectName } = loadState();
  const { browser, page, consoleErrors, failed } = await launch();
  try {
    await page.goto(`${BASE}/`);
    await page.getByText(projectName).first().waitFor({ timeout: 20_000 });
    check("project listed on the Dashboard after restart", true, projectName);
    const { performanceVideoId } = loadState();
    await page.goto(`${BASE}/projects/${projectId}?perf=${performanceVideoId}`);
    await page.locator("[data-testid=pair-column-reference] video").waitFor({ timeout: 30_000 });
    const r = await trimInputs(page, "reference");
    check("reference trim shown after restart", r[0] === "0.50" && r[1] === "5.50", r.join("–"));
    const p = await trimInputs(page, "performance");
    check("performance trim shown after restart", p[0] === "0.00" && p[1] === "4.90", p.join("–"));
    await videoPlays(page, "reference", 121.42);
    await videoPlays(page, "performance", 10.41);
    await shot(page, "06-after-restart", true);
    check("no console errors", consoleErrors.length === 0, consoleErrors.slice(0, 3).join(" | "));
    check("no server errors", failed.length === 0, failed.slice(0, 3).join(" | "));
  } finally {
    await browser.close();
  }
}

// ------------------------------------------------------------------------------- studio helpers
/** Pause, seek the reference (master) to t, let the follower settle; report both players. */
async function seekMaster(page, t) {
  return page.evaluate(async (t) => {
    const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
    const [m, f] = document.querySelectorAll("[data-testid=synced-players] video");
    m.pause();
    await sleep(60);
    const done = new Promise((r) => m.addEventListener("seeked", r, { once: true }));
    m.currentTime = t;
    await done;
    const t0 = performance.now();
    await sleep(80);
    while ((f.seeking || m.seeking || f.readyState < 2) && performance.now() - t0 < 4000) await sleep(30);
    await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    await sleep(100);
    const info = (v) => {
      const c = v.parentElement.querySelector("[data-testid=pose-overlay]");
      const badge = v.parentElement.parentElement.querySelector("[data-testid=gap-badge]");
      return { time: v.currentTime, paused: v.paused, frame: c?.dataset.poseFrame ?? null, status: c?.dataset.poseStatus ?? null, badge: badge?.textContent ?? null };
    };
    return { ref: info(m), perf: info(f) };
  }, t);
}

/** Seek ONE player directly (the master stays paused) and report its overlay. */
async function seekPlayer(page, index, t) {
  return page.evaluate(
    async ({ index, t }) => {
      const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
      const v = document.querySelectorAll("[data-testid=synced-players] video")[index];
      v.pause();
      const done = new Promise((r) => v.addEventListener("seeked", r, { once: true }));
      v.currentTime = t;
      await done;
      await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
      await sleep(100);
      const c = v.parentElement.querySelector("[data-testid=pose-overlay]");
      const ctx = c.getContext("2d");
      const d = ctx.getImageData(0, 0, c.width, c.height).data;
      let drawn = 0;
      for (let i = 3; i < d.length; i += 4) if (d[i] !== 0) drawn++;
      const badge = v.parentElement.parentElement.querySelector("[data-testid=gap-badge]");
      return { time: v.currentTime, frame: c.dataset.poseFrame, status: c.dataset.poseStatus, drawnPixels: drawn, badge: badge?.textContent ?? null };
    },
    { index, t },
  );
}

/** Pixel check: the skeleton is drawn on the landmarks of the frame on screen. */
async function overlayOnLandmarks(page, playerIndex, analysisId) {
  const poses = await api(`/api/analyses/${analysisId}/poses?include_3d=false`);
  return page.evaluate(
    ({ poses, playerIndex }) => {
      const v = document.querySelectorAll("[data-testid=synced-players] video")[playerIndex];
      const stage = v.parentElement;
      const canvas = stage.querySelector("[data-testid=pose-overlay]");
      const fi = poses.frame_indices;
      const ts = poses.timestamps;
      const fps = (fi[fi.length - 1] - fi[0]) / (ts[ts.length - 1] - ts[0]);
      const frame = Math.floor(v.currentTime * fps + 1e-3);
      const k = fi.indexOf(frame);
      if (k < 0) return { frame, k, results: [], farAlpha: 0, detected: false };
      const names = poses.joint_names;
      const scale = Math.min(stage.clientWidth / v.videoWidth, stage.clientHeight / v.videoHeight);
      const ox = (stage.clientWidth - v.videoWidth * scale) / 2;
      const oy = (stage.clientHeight - v.videoHeight * scale) / 2;
      const dpr = window.devicePixelRatio || 1;
      const ctx = canvas.getContext("2d");
      const results = [];
      for (const j of ["left_shoulder", "right_shoulder", "left_hip", "right_hip"]) {
        const p = poses.kp2d[k][names.indexOf(j)];
        if (!p) continue;
        const img = ctx.getImageData(Math.round((ox + p[0] * scale) * dpr) - 2, Math.round((oy + p[1] * scale) * dpr) - 2, 5, 5).data;
        let alpha = 0;
        for (let q = 3; q < img.length; q += 4) alpha = Math.max(alpha, img[q]);
        results.push({ j, alpha });
      }
      const far = ctx.getImageData(2, 2, 3, 3).data; // a corner far from the dancer must stay empty
      let farAlpha = 0;
      for (let q = 3; q < far.length; q += 4) farAlpha = Math.max(farAlpha, far[q]);
      return { frame, k, t: v.currentTime, results, farAlpha, detected: poses.detected[k], status: poses.frame_status?.[k] };
    },
    { poses, playerIndex },
  );
}

async function checkSeekTogether(page, label, detail, refFps, perfFps) {
  const map = playbackMapping(detail.result.alignment);
  const xs = detail.result.alignment.ref_times_s;
  const span = xs[xs.length - 1] - xs[0];
  for (const frac of [0.2, 0.55, 0.85]) {
    const r = await seekMaster(page, xs[0] + frac * span);
    const expected = map(r.ref.time);
    const err = Math.abs(r.perf.time - expected);
    check(`${label}: performance seeks with the reference (paused, t=${r.ref.time.toFixed(2)} s)`, err <= 1 / perfFps + 0.005 && r.perf.paused,
      `perf ${r.perf.time.toFixed(3)} s vs mapped ${expected.toFixed(3)} s (|Δ| ${(err * 1000).toFixed(0)} ms)`);
    const fr = displayedFrame(r.ref.time, refFps);
    const fp = displayedFrame(r.perf.time, perfFps);
    check(`${label}: overlays follow the displayed frames`, r.ref.frame === String(fr) && r.perf.frame === String(fp),
      `reference frame ${r.ref.frame} (on screen ${fr}), performance frame ${r.perf.frame} (on screen ${fp})`);
  }
}

async function checkOverlayPixels(page, label, detail) {
  for (const [name, idx, aid] of [["reference", 0, detail.reference_analysis_id], ["performance", 1, detail.performance_analysis_id]]) {
    const o = await overlayOnLandmarks(page, idx, aid);
    const hits = o.results.filter((r) => r.alpha > 0).length;
    check(`${label}: ${name} skeleton drawn on the dancer's landmarks`, !o.detected || (hits >= 3 && o.farAlpha === 0),
      `${hits}/${o.results.length} torso landmarks covered on frame ${o.frame} (${o.status})`);
  }
}

async function openStudioTab(page, name) {
  const tab = page.getByRole("tab", { name, exact: true });
  await tab.click({ timeout: 60_000 });
  await page.waitForFunction((id) => document.getElementById(id)?.getAttribute("aria-selected") === "true", await tab.getAttribute("id"));
}

// ---------------------------------------------------------------------------------------- compare
async function phaseCompare() {
  const { projectId } = loadState();
  const { browser, page, consoleErrors, failed } = await launch();
  try {
    await page.goto(`${BASE}/projects/${projectId}`);
    await page.locator("[data-testid=compare-panel]").getByRole("button", { name: "Analyze & compare" }).click();
    await page.waitForURL(/\/compare\/[0-9a-f]{32}$/, { timeout: 20_000 });
    const comparisonId = page.url().split("/").pop();
    const sawProgress = await page.locator("[data-testid=comparison-progress]").waitFor({ timeout: 10_000 }).then(() => true).catch(() => false);
    check("live analysis progress shown", sawProgress);
    await shot(page, "07-comparison-progress");
    await page.locator("[data-testid=synced-players]").waitFor({ timeout: 600_000 });
    const detail = await api(`/api/comparisons/${comparisonId}`);
    const s = detail.result.summary;
    check("comparison completed with real measurements", detail.status === "completed" && s.overall_pose_difference_deg > 0,
      `${s.overall_pose_difference_deg}° mean difference, ${s.frames_compared} frames, ${(s.reliable_fraction * 100).toFixed(0)}% comparable`);
    const refA = await api(`/api/analyses/${detail.reference_analysis_id}`);
    const perfA = await api(`/api/analyses/${detail.performance_analysis_id}`);
    check("both pose analyses ran locally on the CPU with MediaPipe",
      refA.device === "cpu" && perfA.device === "cpu" && refA.backend === "mediapipe" && perfA.backend === "mediapipe",
      `${refA.model_name} · detection ${refA.quality.detection_rate} / ${perfA.quality.detection_rate} · ${refA.frames_processed}+${perfA.frames_processed} frames`);

    // Findings come from this comparison; timing appears only when the data supports it.
    const cards = page.locator("[data-testid=finding-card]");
    const nCards = await cards.count();
    check("findings rendered from the comparison result", nCards === s.n_findings, `${nCards} cards = ${s.n_findings} findings (+${s.n_suppressed} low-confidence hidden)`);
    const visible = detail.result.findings.filter((f) => !f.suppressed).sort((a, b) => a.ref_start_s - b.ref_start_s);
    if (nCards > 0) {
      const firstText = (await cards.first().innerText()).replace(/\s+/g, " ");
      check("finding text matches the saved result", firstText.includes(visible[0].message), visible[0].message);
    }
    await openStudioTab(page, "Measurements");
    const timingCard = page.locator("[data-testid=timing-summary]");
    const timingText = (await timingCard.innerText()).replace(/\s+/g, " ");
    const timingCards = await page.locator("[data-testid=finding-card][data-kind=timing]").count();
    if (s.timing.available) {
      check("timing shown because both videos share the music", (await timingCard.getAttribute("data-available")) === "true" && /timing vs\. the music/i.test(timingText) && s.timing.offset_source === "audio",
        `offset ${s.timing.global_offset_s} s (audio, correlation ${s.timing.offset_confidence}); mean |error| ${s.timing.mean_abs_timing_error_s} s`);
    } else {
      check("timing omitted without a shared timing reference", /not assessed/i.test(timingText) && timingCards === 0, s.timing.omitted_reason ?? "");
    }
    await openStudioTab(page, "Coaching");
    await page.locator("[data-testid=comparison-timeline]").waitFor();
    await page.waitForTimeout(500);

    const refVideo = await api(`/api/videos/${detail.reference_video_id}`);
    const perfVideo = await api(`/api/videos/${detail.performance_video_id}`);
    // Seek together (paused) + overlays on the displayed frames.
    await checkSeekTogether(page, "Studio", detail, refVideo.fps, perfVideo.fps);
    await checkOverlayPixels(page, "Studio", detail);
    await shot(page, "08-comparison-studio", true);

    // Overlays disappear where there is no pose.
    const xs = detail.result.alignment.ref_times_s;
    const outside = Math.min(refVideo.duration_s - 0.5, xs[xs.length - 1] + 3);
    const out = await seekPlayer(page, 0, outside);
    check("no skeleton outside the analyzed range", out.drawnPixels === 0 && /Outside/.test(out.badge ?? ""), `t=${out.time.toFixed(2)} s: ${out.drawnPixels} px drawn, badge "${out.badge}"`);
    let gapChecked = false;
    for (const [name, idx, aid, fps] of [["performance", 1, detail.performance_analysis_id, perfVideo.fps], ["reference", 0, detail.reference_analysis_id, refVideo.fps]]) {
      const poses = await api(`/api/analyses/${aid}/poses?include_3d=false`);
      const k = (poses.frame_status ?? []).findIndex((st) => st === "lost" || st === "ambiguous");
      if (k < 0) continue;
      // Your video follows the reference; to inspect one of its own frames, unlink the two clips
      // first ("Move each video separately", as when marking a beat).
      if (idx === 1) {
        await openStudioTab(page, "Music sync");
        await page.click("[data-testid=toggle-marking]");
      }
      const g = await seekPlayer(page, idx, (poses.frame_indices[k] + 0.5) / fps);
      const hidden = g.drawnPixels === 0 && g.status === poses.frame_status[k] && /no pose/.test(g.badge ?? "");
      const estimate = g.drawnPixels > 0 && g.status === "estimate" && /playback only/.test(g.badge ?? "");
      check(`${name} tracking gap is blank or labeled as a playback-only estimate`, hidden || estimate,
        `frame ${g.frame} (${g.status}): ${g.drawnPixels} px drawn, badge "${g.badge}"`);
      await shot(page, `09-gap-${name}`);
      const tracked = poses.frame_status.findIndex((st, i) => st === "tracked" && Math.abs(i - k) > 3);
      if (tracked >= 0) {
        const tr = await seekPlayer(page, idx, (poses.frame_indices[tracked] + 0.5) / fps);
        check(`${name} skeleton drawn again on a tracked frame`, tr.drawnPixels > 0 && tr.status === "tracked", `frame ${tr.frame}: ${tr.drawnPixels} px`);
      }
      if (idx === 1) {
        await page.click("[data-testid=toggle-marking]");
        await openStudioTab(page, "Coaching");
      }
      gapChecked = true;
      break;
    }
    if (!gapChecked) note("no lost/ambiguous frames in these analyses — gap hiding checked outside the analyzed range only");

    // Play together: the performance follows the reference smoothly (rate, not constant seeking).
    const map = playbackMapping(detail.result.alignment);
    const play = await page.evaluate(async (start) => {
      const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
      const [m, f] = document.querySelectorAll("[data-testid=synced-players] video");
      m.pause();
      m.muted = true;
      const done = new Promise((r) => m.addEventListener("seeked", r, { once: true }));
      m.currentTime = start;
      await done;
      await sleep(300);
      let seeks = 0;
      const count = () => seeks++;
      f.addEventListener("seeking", count);
      await m.play();
      const samples = [];
      for (let k = 0; k < 12; k++) {
        await sleep(250);
        samples.push({ ref: m.currentTime, perf: f.currentTime, followerPlaying: !f.paused });
      }
      m.pause();
      await sleep(700);
      const p1 = { ref: m.currentTime, perf: f.currentTime, fPaused: f.paused };
      await sleep(400);
      const p2 = { perf: f.currentTime };
      f.removeEventListener("seeking", count);
      return { samples, seeks, p1, p2 };
    }, xs[0] + 0.3);
    const steady = play.samples.slice(2);
    const drifts = steady.map((x) => Math.abs(x.perf - map(x.ref)));
    check("both videos play together (movement-matched)", Math.max(...drifts) < 0.12 && steady.every((x) => x.followerPlaying),
      `max drift ${(Math.max(...drifts) * 1000).toFixed(0)} ms over ${play.samples.length} samples`);
    check("follower plays smoothly (no constant re-seeking)", play.seeks <= 2, `${play.seeks} follower seeks during 3 s of playback`);
    const pauseErr = Math.abs(play.p1.perf - map(play.p1.ref));
    check("pausing the reference pauses the performance", play.p1.fPaused && Math.abs(play.p2.perf - play.p1.perf) < 0.01 && pauseErr <= 1 / perfVideo.fps + 0.005,
      `follower paused at ${play.p1.perf.toFixed(3)} s (mapped ${map(play.p1.ref).toFixed(3)} s)`);

    // Replay a finding, then return to the full comparison.
    if (nCards > 0) {
      const speed = page.getByLabel("Playback speed (both videos)");
      await speed.selectOption("1.25");
      await cards.first().getByRole("button", { name: /Replay/ }).click();
      await page.getByText(/Looping/).waitFor({ timeout: 5000 });
      const t = await page.evaluate(() => document.querySelector("[data-testid=synced-players] video").currentTime);
      check("Replay jumps to the finding's practice range", t >= visible[0].practice.ref_start_s - 0.1 && t <= visible[0].practice.ref_end_s + 0.1,
        `t=${t.toFixed(2)} in ${visible[0].practice.ref_start_s}–${visible[0].practice.ref_end_s}`);
      await page.waitForTimeout(800);
      await shot(page, "10-replay-finding");
      const beforeClear = await page.evaluate(() => {
        const video = document.querySelector("[data-testid=synced-players] video");
        video.pause();
        return video.currentTime;
      });
      const clear = page.getByRole("button", { name: "Clear selection" });
      await clear.click();
      await clear.waitFor({ state: "hidden" });
      const afterClear = await measurePlayer(page, "player-reference");
      check("Clear selection exits the replay and restores the previous speed at the same playhead",
        (await page.getAttribute("[data-testid=transport-loop]", "aria-pressed")) === "false"
        && (await speed.inputValue()) === "1.25" && afterClear.paused && Math.abs(afterClear.t - beforeClear) < 0.05);
    }
    const jobs = await api(`/api/jobs?project_id=${projectId}&limit=1000`);
    saveState({
      comparisonId,
      comparisonUrl: `${BASE}/projects/${projectId}/compare/${comparisonId}`,
      findingCount: nCards,
      firstMessage: visible[0]?.message ?? null,
      overall: s.overall_pose_difference_deg,
      analyses: [detail.reference_analysis_id, detail.performance_analysis_id],
      jobIds: jobs.map((j) => j.id).sort(),
    });
    check("no console errors", consoleErrors.length === 0, consoleErrors.slice(0, 3).join(" | "));
    check("no server errors", failed.length === 0, failed.slice(0, 3).join(" | "));
  } finally {
    await browser.close();
  }
}

// ----------------------------------------------------------------------------------------- reopen
async function phaseReopen() {
  const st = loadState();
  const { browser, page, consoleErrors, failed, writes } = await launch();
  try {
    // Jobs of the project before reopening (later phases may have added takes to the project).
    const jobsBefore = (await api(`/api/jobs?project_id=${st.projectId}&limit=1000`)).map((j) => j.id).sort();
    await page.goto(st.comparisonUrl);
    await page.locator("[data-testid=synced-players]").waitFor({ timeout: 30_000 });
    const detail = await api(`/api/comparisons/${st.comparisonId}`);
    check("saved comparison reopens from its URL after restart", detail.status === "completed" && detail.result.summary.overall_pose_difference_deg === st.overall,
      `${st.comparisonUrl} · ${st.overall}° mean difference`);
    check("same pose analyses (no new inference)", detail.reference_analysis_id === st.analyses[0] && detail.performance_analysis_id === st.analyses[1]);
    const cards = page.locator("[data-testid=finding-card]");
    const n = await cards.count();
    check("same findings after restart", n === st.findingCount && (n === 0 || (await cards.first().innerText()).includes(st.firstMessage)), `${n} findings`);
    const vids = await page.evaluate(async () => {
      const vs = [...document.querySelectorAll("[data-testid=synced-players] video")];
      await Promise.all(vs.map((v) => (v.readyState >= 1 ? null : new Promise((r) => v.addEventListener("loadedmetadata", r, { once: true })))));
      return vs.map((v) => ({ w: v.videoWidth, err: v.error && v.error.message }));
    });
    check("both videos load after restart", vids.length === 2 && vids.every((v) => v.w > 0 && !v.err), JSON.stringify(vids));
    await page.waitForTimeout(500);
    const refVideo = await api(`/api/videos/${detail.reference_video_id}`);
    const perfVideo = await api(`/api/videos/${detail.performance_video_id}`);
    await checkSeekTogether(page, "After restart", detail, refVideo.fps, perfVideo.fps);
    await checkOverlayPixels(page, "After restart", detail);
    await shot(page, "11-reopened", true);
    const jobs = await api(`/api/jobs?project_id=${st.projectId}&limit=1000`);
    const ids = jobs.map((j) => j.id).sort();
    check("no inference re-run on reopen (no new jobs)", JSON.stringify(ids) === JSON.stringify(jobsBefore) && st.jobIds.every((id) => ids.includes(id)),
      `${ids.length} jobs before and after (the ${st.jobIds.length} jobs of the original comparison still there)`);
    check("reopening sent no write requests", writes.length === 0, writes.slice(0, 3).join(" | "));
    // Trims are still there in the workspace.
    await page.goto(`${BASE}/projects/${st.projectId}`);
    await page.locator("[data-testid=pair-column-reference] video").waitFor({ timeout: 30_000 });
    const r = await trimInputs(page, "reference");
    const p = await trimInputs(page, "performance");
    check("trims still saved after restart", r.join("–") === "0.50–5.50" && p.join("–") === "0.00–4.90", `reference ${r.join("–")}, performance ${p.join("–")}`);
    check("no console errors", consoleErrors.length === 0, consoleErrors.slice(0, 3).join(" | "));
    check("no server errors", failed.length === 0, failed.slice(0, 3).join(" | "));
  } finally {
    await browser.close();
  }
}

// ================================================================================ portrait pair
// The user's portrait clip (576x1024, 30 fps) uploaded twice into a FRESH project: the two uploads are
// the same source (identical SHA-256), trimmed differently. Read from disk only; the original project
// is never touched.
const PORTRAIT = process.env.PORTRAIT_VIDEO ?? path.join(ROOT, "data/projects/20f3898279ae423fbc6e795fa50e71f4/videos/ec30dfe28d1546f49a3e93eef592d694/original.mp4");
const PORTRAIT_SIZE = [576, 1024];
const PORTRAIT_REF_TRIM = [0.0, 12.0];
const PORTRAIT_PERF_TRIM = [1.0, 13.0];
const PORTRAIT_BOX = [120, 300, 450, 1000];
const PORTRAIT_REF_SELECT = 2.0;
const PORTRAIT_PERF_SELECT = 3.0;

/** Player geometry: stage, displayed image (object-fit: contain), overlay canvas, playback state. */
async function measurePlayer(page, testid) {
  return page.evaluate((tid) => {
    const root = document.querySelector(`[data-testid="${tid}"]`);
    if (!root || root.offsetParent === null) return null;
    const stage = root.querySelector("[data-testid=video-stage]");
    const v = root.querySelector("video");
    const s = stage.getBoundingClientRect();
    const k = Math.min(s.width / v.videoWidth, s.height / v.videoHeight);
    const img = { x: s.x + (s.width - v.videoWidth * k) / 2, y: s.y + (s.height - v.videoHeight * k) / 2, w: v.videoWidth * k, h: v.videoHeight * k };
    const c = root.querySelector("[data-testid=pose-overlay]")?.getBoundingClientRect();
    const r = root.getBoundingClientRect();
    return {
      stage: { x: s.x, y: s.y, w: s.width, h: s.height },
      root: { x: r.x, y: r.y, w: r.width, h: r.height },
      intrinsic: [v.videoWidth, v.videoHeight],
      img,
      canvas: c ? { x: c.x, y: c.y, w: c.width, h: c.height } : null,
      poseFrame: root.querySelector("[data-testid=pose-overlay]")?.dataset.poseFrame ?? null,
      t: v.currentTime,
      paused: v.paused,
      rate: v.playbackRate,
      mirrored: root.getAttribute("data-mirrored") === "true",
    };
  }, testid);
}
const r1 = (v) => Math.round(v * 10) / 10;
const geom = (m) => `stage ${r1(m.stage.w)}x${r1(m.stage.h)}, image ${r1(m.img.w)}x${r1(m.img.h)}`;
const pageOverflow = (page) =>
  page.evaluate(() => {
    const main = document.querySelector("main");
    return Math.max(document.documentElement.scrollWidth - document.documentElement.clientWidth, main ? main.scrollWidth - main.clientWidth : 0);
  });

/** Equal-size pair, whole frame at the clip's aspect ratio, controls never over the image. */
async function checkPair(page, where, aspect) {
  const a = await measurePlayer(page, "player-reference");
  const b = await measurePlayer(page, "player-performance");
  const cols = await page.getAttribute("[data-testid=video-pair]", "data-columns");
  check(`${where}: reference and performance side by side`, cols === "2" && Math.abs(a.stage.y - b.stage.y) < 1 && b.stage.x > a.stage.x + a.stage.w, `columns ${cols}`);
  check(`${where}: equal-size video areas`, Math.abs(a.stage.w - b.stage.w) < 1 && Math.abs(a.stage.h - b.stage.h) < 1, `${geom(a)} | ${geom(b)}`);
  check(`${where}: equal visible image height`, Math.abs(a.img.h - b.img.h) < 1, `${r1(a.img.h)} vs ${r1(b.img.h)} px`);
  for (const [name, m] of [["reference", a], ["performance", b]]) {
    const inside = m.img.x >= m.stage.x - 0.5 && m.img.y >= m.stage.y - 0.5 && m.img.x + m.img.w <= m.stage.x + m.stage.w + 0.5 && m.img.y + m.img.h <= m.stage.y + m.stage.h + 0.5;
    check(`${where}: whole ${name} frame visible at its aspect ratio`, inside && Math.abs(m.img.w / m.img.h - aspect) < 0.01, `${r1(m.img.w)}x${r1(m.img.h)} (aspect ${(m.img.w / m.img.h).toFixed(3)})`);
  }
  const width = await page.evaluate(() => document.querySelector("[data-testid=video-pair]").getBoundingClientRect().width);
  check(`${where}: the pair uses the available width`, a.root.w + b.root.w + 12 >= width - 1, `${r1(a.root.w)} + ${r1(b.root.w)} + 12 px gap of ${r1(width)} px`);
  check(`${where}: no horizontal scrolling`, (await pageOverflow(page)) <= 0);
  return { a, b };
}

async function checkNarrow(page, where) {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.waitForTimeout(600);
  const cols = await page.getAttribute("[data-testid=video-pair]", "data-columns");
  const a = await measurePlayer(page, "player-reference");
  const b = await measurePlayer(page, "player-performance");
  const width = await page.evaluate(() => document.querySelector("[data-testid=video-pair]").getBoundingClientRect().width);
  check(`${where} (390 px): videos stacked at full width`, cols === "1" && b.stage.y > a.stage.y + a.stage.h && Math.abs(a.root.w - width) < 1 && Math.abs(b.root.w - width) < 1, `columns ${cols}, player ${r1(a.root.w)} of ${r1(width)} px`);
  check(`${where} (390 px): whole frames visible`, Math.abs(a.img.w / a.img.h - PORTRAIT_SIZE[0] / PORTRAIT_SIZE[1]) < 0.01 && a.img.h <= a.stage.h + 0.5, geom(a));
  check(`${where} (390 px): no horizontal scrolling, sidebar folded into a menu`, (await pageOverflow(page)) <= 0 && (await page.locator("[data-testid=sidebar]").isHidden()) && (await page.locator("[data-testid=open-nav]").isVisible()));
  await shot(page, `${where.replace(/\W+/g, "-")}-narrow`);
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.waitForTimeout(500);
}

/** Video px -> page px for a measured player (accounts for mirroring). */
const toPagePx = (m, x, y) => {
  const fx = x / m.intrinsic[0];
  return [m.img.x + (m.mirrored ? 1 - fx : fx) * m.img.w, m.img.y + (y / m.intrinsic[1]) * m.img.h];
};
/** Draft box position in normalised image coordinates [x1, y1, x2, y2] (unmirrored image space). */
async function draftNorm(page, side) {
  const m = await measurePlayer(page, `player-${side}`);
  const r = await page.locator(`[data-testid=pair-column-${side}] [data-testid=box-draft]`).boundingBox();
  if (!r) return null;
  let x1 = (r.x - m.img.x) / m.img.w;
  let x2 = (r.x + r.width - m.img.x) / m.img.w;
  if (m.mirrored) [x1, x2] = [1 - x2, 1 - x1];
  return [x1, (r.y - m.img.y) / m.img.h, x2, (r.y + r.height - m.img.y) / m.img.h];
}
const nearBox = (n, box, size, tol = 0.006) => !!n && n.every((v, i) => Math.abs(v - box[i] / size[i % 2]) < tol);

async function portraitSelect(page, side, t, box, { exercise = false } = {}) {
  const root = page.locator(`[data-testid=pair-column-${side}]`);
  await root.locator("video").evaluate(async (v, t) => {
    v.pause();
    v.currentTime = t;
    await new Promise((res) => v.addEventListener("seeked", res, { once: true }));
  }, t + 0.5 / 30);
  await root.locator("[data-testid=select-dancer]").click();
  await root.locator("[data-testid=box-draw-layer]").waitFor();
  const m = await measurePlayer(page, `player-${side}`);
  const [x1, y1] = toPagePx(m, box[0], box[1]);
  const [x2, y2] = toPagePx(m, box[2], box[3]);
  await page.mouse.move(x1, y1);
  await page.mouse.down();
  await page.mouse.move((x1 + x2) / 2, (y1 + y2) / 2, { steps: 5 });
  await page.mouse.move(x2, y2, { steps: 5 });
  await page.mouse.up();
  await root.locator("[data-testid=box-draft]").waitFor({ timeout: 5000 });
  let n = await draftNorm(page, side);
  check(`${side}: drawn box lands on the dancer (video pixels)`, nearBox(n, box, PORTRAIT_SIZE), n?.map((v) => v.toFixed(3)).join(","));
  if (exercise) {
    const t0 = m.t;
    await page.click(`[data-testid=expand-${side}]`);
    await page.waitForTimeout(500);
    const big = await measurePlayer(page, `player-${side}`);
    const other = side === "reference" ? "performance" : "reference";
    n = await draftNorm(page, side);
    check(`${side}: expanded video is larger, the other is tucked away`, big.img.h > m.img.h + 50 && (await page.locator(`[data-testid=pair-${other}]`).isHidden()), `${r1(m.img.h)} -> ${r1(big.img.h)} px`);
    check(`${side}: unsaved box and playhead survive expanding`, nearBox(n, box, PORTRAIT_SIZE) && Math.abs(big.t - t0) < 1e-3, `box ${n?.map((v) => v.toFixed(3)).join(",")}, t ${big.t.toFixed(3)}`);
    await shot(page, `p-${side}-expanded-draft`);
    await page.click(`[data-testid=expand-${side}]`);
    await page.waitForTimeout(500);
    const back = await measurePlayer(page, `player-${side}`);
    n = await draftNorm(page, side);
    check(`${side}: box and playhead survive collapsing`, nearBox(n, box, PORTRAIT_SIZE) && Math.abs(back.t - t0) < 1e-3 && Math.abs(back.img.h - m.img.h) < 1, `box ${n?.map((v) => v.toFixed(3)).join(",")}`);
    await root.getByRole("button", { name: "Mirror", exact: true }).click();
    await page.waitForTimeout(300);
    const mir = await measurePlayer(page, `player-${side}`);
    n = await draftNorm(page, side);
    check(`${side}: mirrored view keeps the box on the dancer`, mir.mirrored && nearBox(n, box, PORTRAIT_SIZE), `box ${n?.map((v) => v.toFixed(3)).join(",")}`);
    await root.getByRole("button", { name: "Mirrored", exact: true }).click();
    await page.setViewportSize({ width: 1100, height: 800 });
    await page.waitForTimeout(500);
    n = await draftNorm(page, side);
    check(`${side}: box stays on the dancer after a window resize`, nearBox(n, box, PORTRAIT_SIZE), `box ${n?.map((v) => v.toFixed(3)).join(",")}`);
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.waitForTimeout(500);
  }
  await root.locator("[data-testid=save-selection]").click();
  await root.locator("[data-testid=dancer-selection]").getByText("selected", { exact: true }).waitFor({ timeout: 15_000 });
}

async function phasePortrait() {
  const { browser, page, consoleErrors, failed } = await launch();
  await page.setViewportSize({ width: 1440, height: 900 });
  try {
    check("portrait clip available", fs.existsSync(PORTRAIT), PORTRAIT);
    const name = `E2E portrait ${new Date().toISOString().slice(0, 19).replace("T", " ")}`;
    const project = await api("/api/projects", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ name, description: "Portrait pair: the same clip uploaded twice (same source), trimmed differently" }) });
    await page.goto(`${BASE}/projects/${project.id}`);
    await page.locator("[data-testid=file-input-reference]").setInputFiles(PORTRAIT);
    await page.locator("[data-testid=pair-column-reference] video").waitFor({ timeout: 120_000 });
    await page.locator("[data-testid=file-input-performance]").setInputFiles(PORTRAIT);
    await page.locator("[data-testid=pair-column-performance] video").waitFor({ timeout: 120_000 });
    await page.waitForFunction(() => [...document.querySelectorAll("[data-testid=video-pair] video")].every((v) => v.readyState >= 2), null, { timeout: 30_000 });
    await page.waitForTimeout(400);
    await checkPair(page, "Workspace", PORTRAIT_SIZE[0] / PORTRAIT_SIZE[1]);
    await shot(page, "p-workspace-desktop");
    await typeTrim(page, "reference", ...PORTRAIT_REF_TRIM);
    await saveTrim(page, "reference");
    await typeTrim(page, "performance", ...PORTRAIT_PERF_TRIM);
    await saveTrim(page, "performance");
    await portraitSelect(page, "reference", PORTRAIT_REF_SELECT, PORTRAIT_BOX, { exercise: true });
    await portraitSelect(page, "performance", PORTRAIT_PERF_SELECT, PORTRAIT_BOX);
    await checkNarrow(page, "Workspace");
    const p = await api(`/api/projects/${project.id}`);
    const ref = p.videos.find((v) => v.role === "reference");
    const perf = p.videos.find((v) => v.role === "performance");
    check("same source: identical original SHA-256", ref.sha256 === perf.sha256, ref.sha256.slice(0, 16));
    check("portrait trims and selections saved", ref.trim_start_s === 0 && ref.trim_end_s === 12 && perf.trim_start_s === 1 && perf.trim_end_s === 13 && !!ref.dancer_selection && !!perf.dancer_selection,
      `${ref.trim_start_s}-${ref.trim_end_s} / ${perf.trim_start_s}-${perf.trim_end_s}; boxes at ${ref.dancer_selection?.time_s} / ${perf.dancer_selection?.time_s} s`);
    saveState({ portrait: { projectId: project.id, name, referenceVideoId: ref.id, performanceVideoId: perf.id } });
    check("no console errors", consoleErrors.length === 0, consoleErrors.slice(0, 3).join(" | "));
    check("no server errors", failed.length === 0, failed.slice(0, 3).join(" | "));
  } finally {
    await browser.close();
  }
}

/** Wait until a comparison finished (polls the API); returns its detail. */
async function waitComparison(id, timeoutMs = 600_000) {
  const t0 = Date.now();
  for (;;) {
    const c = await api(`/api/comparisons/${id}`);
    if (!["queued", "running"].includes(c.status)) return c;
    if (Date.now() - t0 > timeoutMs) throw new Error(`comparison ${id} still ${c.status}`);
    await new Promise((r) => setTimeout(r, 1500));
  }
}

/** Shared transport: every control acts on both clips through the active mapping. */
async function checkTransport(page, perfFps) {
  const both = async () => ({ a: await measurePlayer(page, "player-reference"), b: await measurePlayer(page, "player-performance") });
  const frame = 1 / perfFps;
  const tr = await page.locator("[data-testid=shared-transport]").boundingBox();
  const pair = await page.locator("[data-testid=video-pair]").boundingBox();
  check("Studio: one full-width playback bar directly below the pair", Math.abs(tr.width - pair.width) < 2 && tr.y - (pair.y + pair.height) >= 0 && tr.y - (pair.y + pair.height) < 16,
    `bar ${r1(tr.width)} px wide, ${r1(tr.y - pair.y - pair.height)} px below`);
  check("Studio: players have no controls of their own", (await page.locator("[data-testid=synced-players] [data-testid=video-stage] ~ div button").count()) === 0);
  await page.locator("[data-testid=transport-seek]").fill("3");
  await page.waitForTimeout(700);
  let s = await both();
  // Same source, same moment: the performance shows the same working-video time as the reference.
  check("seek bar moves both clips", Math.abs(s.a.t - 3) < 0.05 && s.b.paused && Math.abs(s.b.t - s.a.t) < 0.15, `ref ${s.a.t.toFixed(3)} s, perf ${s.b.t.toFixed(3)} s`);
  const seekPerf = s.b.t;
  await page.click("[data-testid=transport-next]");
  await page.waitForTimeout(600);
  s = await both();
  check("next frame steps both clips", Math.round((s.a.t - 3) * 30) === 1 && Math.abs(s.b.t - seekPerf - frame) < frame * 0.75, `ref +${Math.round((s.a.t - 3) * 30)} frame, perf ${((s.b.t - seekPerf) / frame).toFixed(2)} frames`);
  await page.click("[data-testid=transport-prev]");
  await page.waitForTimeout(600);
  s = await both();
  check("previous frame steps both clips back", Math.abs(s.a.t - 3) < 0.02 && Math.abs(s.b.t - seekPerf) < frame * 0.75, `ref ${s.a.t.toFixed(3)}, perf ${s.b.t.toFixed(3)}`);
  await page.click("[data-testid=transport-play]");
  await page.waitForTimeout(1500);
  s = await both();
  check("play starts both clips", !s.a.paused && !s.b.paused && s.a.t > 3.8, `ref ${s.a.t.toFixed(2)} s, perf ${s.b.t.toFixed(2)} s`);
  await page.click("[data-testid=transport-play]");
  await page.waitForTimeout(500);
  s = await both();
  check("pause stops both clips", s.a.paused && s.b.paused);
  await page.selectOption("[data-testid=transport-rate]", "0.5");
  const t0 = s.a.t;
  await page.click("[data-testid=transport-play]");
  await page.waitForTimeout(2000);
  s = await both();
  await page.click("[data-testid=transport-play]");
  check("speed applies to both clips", s.a.rate === 0.5 && Math.abs(s.b.rate - 0.5) < 0.2 && s.a.t - t0 < 1.4, `ref rate ${s.a.rate}, perf rate ${s.b.rate.toFixed(2)}, ref advanced ${(s.a.t - t0).toFixed(2)} s in 2 s`);
  await page.selectOption("[data-testid=transport-rate]", "1");
  // Loop: the compared stretch repeats on both clips.
  const [lo, hi] = await page.evaluate(() => {
    const el = document.querySelector("[data-testid=transport-seek]");
    return [Number(el.min), Number(el.max)];
  });
  await page.click("[data-testid=transport-loop]");
  await page.locator("[data-testid=transport-seek]").fill((hi - 0.6).toFixed(2));
  await page.waitForTimeout(500);
  const nearEnd = await both();
  check("seek near the end of the stretch", Math.abs(nearEnd.a.t - (hi - 0.6)) < 0.05, `ref ${nearEnd.a.t.toFixed(3)} s`);
  await page.click("[data-testid=transport-play]");
  await page.waitForTimeout(1800);
  s = await both();
  check("loop repeats the stretch on both clips", !s.a.paused && s.a.t < lo + 1.6 && !s.b.paused && Math.abs(s.b.t - s.a.t) < 0.3, `range ${lo.toFixed(2)}–${hi.toFixed(2)} s; after wrapping ref ${s.a.t.toFixed(2)} s, perf ${s.b.t.toFixed(2)} s`);
  await page.click("[data-testid=transport-play]");
  await page.click("[data-testid=transport-loop]");
  await page.click("[data-testid=transport-mirror]");
  await page.waitForTimeout(300);
  s = await both();
  check("mirroring flips your video and its overlay together", s.b.mirrored && !s.a.mirrored && (await page.evaluate(() => getComputedStyle(document.querySelector("[data-testid=player-performance] [data-testid=video-stage] > div")).transform)) !== "none");
  await page.click("[data-testid=transport-mirror]");
  const before = (await both()).b;
  await page.click("[data-testid=expand-performance]");
  await page.waitForTimeout(500);
  const big = await measurePlayer(page, "player-performance");
  check("expanding your video keeps its playhead and overlay aligned", big.img.h > before.img.h + 50 && Math.abs(big.t - before.t) < 1e-3 && big.canvas && Math.abs(big.canvas.w - big.stage.w) < 1 && Math.abs(big.canvas.h - big.stage.h) < 1,
    `${r1(before.img.h)} -> ${r1(big.img.h)} px`);
  await page.click("[data-testid=expand-performance]");
  await page.waitForTimeout(500);
}

async function phasePortraitStudio() {
  const { portrait } = loadState();
  const { browser, page, consoleErrors, failed } = await launch();
  await page.setViewportSize({ width: 1440, height: 900 });
  try {
    await page.goto(`${BASE}/projects/${portrait.projectId}`);
    await page.locator("[data-testid=compare-panel]").getByRole("button", { name: "Analyze & compare" }).click();
    await page.waitForURL(/\/compare\/[0-9a-f]{32}$/);
    const cid = page.url().split("/").pop();
    const c = await waitComparison(cid);
    check("portrait comparison completed", c.status === "completed", c.error ?? "");
    await page.waitForFunction(() => [...document.querySelectorAll("[data-testid=synced-players] video")].length === 2 && [...document.querySelectorAll("[data-testid=synced-players] video")].every((v) => v.readyState >= 2), null, { timeout: 60_000 });
    await page.waitForTimeout(800);
    await checkPair(page, "Studio", PORTRAIT_SIZE[0] / PORTRAIT_SIZE[1]);
    await shot(page, "p-studio-desktop");
    const perfVideo = await api(`/api/videos/${c.performance_video_id}`);
    // Same recording uploaded twice, trimmed 0-12 s and 1-13 s: synced by source timestamps, offset 0,
    // and only the shared source interval (1-12 s) is compared.
    const t = c.result.summary.timing;
    check("same-source pair synced by source timestamps", t.available && t.offset_source === "source" && t.global_offset_s === 0,
      `offset ${t.global_offset_s} s (${t.offset_source}), mean |timing error| ${t.mean_abs_timing_error_s} s`);
    const rt = c.result.alignment.ref_times_s;
    check("only the shared trim interval is compared", rt[0] >= 0.93 && rt[0] <= 1.2 && rt.at(-1) <= 12.07 && rt.at(-1) >= 11.8, `${rt[0]}–${rt.at(-1)} s of the source`);
    await openStudioTab(page, "Music sync");
    check("Studio explains the source sync", await page.locator("[data-testid=beat-panel]").getByText("same recording · source timestamps").isVisible());
    await checkTransport(page, perfVideo.fps);
    await checkNarrow(page, "Studio");
    saveState({ portrait: { ...portrait, comparisonId: cid, comparisonUrl: `${BASE}/projects/${portrait.projectId}/compare/${cid}` } });
    check("no console errors", consoleErrors.length === 0, consoleErrors.slice(0, 3).join(" | "));
    check("no server errors", failed.length === 0, failed.slice(0, 3).join(" | "));
  } finally {
    await browser.close();
  }
}

// ================================================================================ manual beat sync
// A separate take with a repeated musical phrase: the portrait clip re-encoded from 2.0 s (a different
// file, so no source sync). Its music repeats every ~1.37 s, so audio alone is ambiguous; the user marks
// the same beat in both clips (reference 5.0 s = take 3.0 s -> offset -2.0 s), previews and saves it.
async function phaseBeat() {
  const { browser, page, consoleErrors, failed } = await launch();
  await page.setViewportSize({ width: 1440, height: 900 });
  try {
    const take = path.join(SHOTS, "portrait_take_from_2s.mp4");
    const { execFileSync } = await import("node:child_process");
    execFileSync("ffmpeg", ["-v", "error", "-y", "-ss", "2.0", "-i", PORTRAIT, "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-c:a", "aac", "-b:a", "128k", take]);
    const name = `E2E beat ${new Date().toISOString().slice(0, 19).replace("T", " ")}`;
    const project = await api("/api/projects", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ name, description: "Manual beat sync: separate take of a repeated phrase" }) });
    await page.goto(`${BASE}/projects/${project.id}`);
    await page.locator("[data-testid=file-input-reference]").setInputFiles(PORTRAIT);
    await page.locator("[data-testid=pair-column-reference] video").waitFor({ timeout: 120_000 });
    await page.locator("[data-testid=file-input-performance]").setInputFiles(take);
    await page.locator("[data-testid=pair-column-performance] video").waitFor({ timeout: 120_000 });
    await page.locator("[data-testid=compare-panel]").getByRole("button", { name: "Analyze & compare" }).click();
    await page.waitForURL(/\/compare\/[0-9a-f]{32}$/);
    const cid = page.url().split("/").pop();
    let c = await waitComparison(cid);
    check("separate-take comparison completed", c.status === "completed", c.error ?? "");
    const t0 = c.result.summary.timing;
    check("ambiguous repeated phrase: timing not assessed, candidates explained", !t0.available && /ambiguous/.test(t0.omitted_reason ?? "") && (t0.audio_candidates ?? []).length >= 2,
      `${t0.omitted_reason} | candidates ${(t0.audio_candidates ?? []).map((x) => `${x.offset_s}@${x.correlation}`).join(", ")}`);
    await page.waitForFunction(() => [...document.querySelectorAll("[data-testid=synced-players] video")].every((v) => v.readyState >= 2), null, { timeout: 60_000 });
    await openStudioTab(page, "Music sync");
    await page.locator("[data-testid=beat-panel] [data-testid=timing-reason]").waitFor();
    // 1. Unlink, put each clip on the same beat, mark both.
    await page.click("[data-testid=toggle-marking]");
    await page.locator("[data-testid=transport-seek]").fill("5");
    await page.waitForTimeout(500);
    await page.evaluate(async () => {
      const v = document.querySelector("[data-testid=player-performance] video");
      v.currentTime = (Math.floor(3.0 * 30 + 1e-3) + 0.5) / 30;
      await new Promise((r) => v.addEventListener("seeked", r, { once: true }));
    });
    await page.waitForTimeout(300);
    const unlinked = await measurePlayer(page, "player-performance");
    check("while marking, your video stays where you put it", Math.abs(unlinked.t - 3.017) < 0.02, `perf ${unlinked.t.toFixed(3)} s while the reference is at 5 s`);
    await page.click("[data-testid=mark-ref-beat]");
    await page.click("[data-testid=mark-perf-beat]");
    const draft = Number(await page.getAttribute("[data-testid=draft-offset]", "data-offset"));
    check("marked beats give the offset (your time = reference time + offset)", Math.abs(draft - -2.0) < 0.002, `draft offset ${draft} s`);
    // 2. Adjust it and back.
    await page.click("[data-testid=offset-nudge-plus-frame]");
    const nudged = Number(await page.getAttribute("[data-testid=draft-offset]", "data-offset"));
    await page.click("[data-testid=offset-nudge-minus-frame]");
    const back = Number(await page.getAttribute("[data-testid=draft-offset]", "data-offset"));
    check("offset can be adjusted frame by frame", Math.abs(nudged - (-2.0 + 1 / 30)) < 0.002 && Math.abs(back - -2.0) < 0.002, `${nudged} -> ${back}`);
    // 3. Preview: non-destructive; playback follows the offset with the same sign.
    const writesBefore = c.completed_at;
    await page.click("[data-testid=preview-offset]");
    await page.waitForTimeout(1800);
    const pr = { a: await measurePlayer(page, "player-reference"), b: await measurePlayer(page, "player-performance") };
    check("preview plays your video on the marked offset (same sign)", !pr.a.paused && Math.abs(pr.b.t - pr.a.t - -2.0) < 0.12, `ref ${pr.a.t.toFixed(2)} s, perf ${pr.b.t.toFixed(2)} s, diff ${(pr.b.t - pr.a.t).toFixed(3)} s`);
    await page.click("[data-testid=transport-play]");
    c = await api(`/api/comparisons/${cid}`);
    check("preview saved nothing", c.completed_at === writesBefore && !c.result.summary.timing.available && !c.pending_realign);
    // 4. A save that cannot be computed keeps the last result at the same link.
    await api(`/api/comparisons/${cid}/realign`, { method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify({ options: { ...c.options, anchors: [{ ref_time_s: 1.0, perf_time_s: 40.0 }] } }) });
    for (let i = 0; i < 60; i++) {
      c = await api(`/api/comparisons/${cid}`);
      if (c.pending_realign && !["queued", "running"].includes(c.pending_realign.status)) break;
      await new Promise((r) => setTimeout(r, 1000));
    }
    await page.reload();
    await page.locator("[data-testid=pending-realign][data-status=failed]").waitFor({ timeout: 20_000 });
    check("a failed re-computation keeps the previous result at the same link", c.status === "completed" && !!c.result && c.pending_realign?.status === "failed" && (await page.locator("[data-testid=synced-players]").isVisible()),
      `${c.pending_realign?.error ?? ""}`.slice(0, 160));
    await shot(page, "b-failed-save-keeps-result");
    // 5. Save the marked beat through the UI.
    await page.waitForFunction(() => [...document.querySelectorAll("[data-testid=synced-players] video")].every((v) => v.readyState >= 2), null, { timeout: 60_000 });
    await page.click("[data-testid=toggle-marking]");
    await page.locator("[data-testid=transport-seek]").fill("5");
    await page.waitForTimeout(400);
    await page.evaluate(async () => {
      const v = document.querySelector("[data-testid=player-performance] video");
      v.currentTime = (Math.floor(3.0 * 30 + 1e-3) + 0.5) / 30;
      await new Promise((r) => v.addEventListener("seeked", r, { once: true }));
    });
    await page.click("[data-testid=mark-ref-beat]");
    await page.click("[data-testid=mark-perf-beat]");
    await page.click("[data-testid=save-offset]");
    for (let i = 0; i < 90; i++) {
      c = await api(`/api/comparisons/${cid}`);
      if (!c.pending_realign && c.result.summary.timing.offset_source === "manual") break;
      await new Promise((r) => setTimeout(r, 1000));
    }
    const tm = c.result.summary.timing;
    check("saved offset has the preview's sign; timing now assessed", tm.available && tm.offset_source === "manual" && Math.abs(tm.global_offset_s - -2.0) < 0.002,
      `saved ${tm.global_offset_s} s (${tm.offset_source}); mean |timing error| ${tm.mean_abs_timing_error_s} s; same id ${c.id === cid}`);
    await page.reload();
    await page.locator("[data-testid=beat-panel]").getByText("your marked beat").waitFor({ timeout: 20_000 });
    check("Studio shows the saved offset", Number(await page.getAttribute("[data-testid=saved-offset]", "data-offset")) === tm.global_offset_s);
    await shot(page, "b-saved-offset");
    saveState({ beat: { projectId: project.id, name, comparisonId: cid, comparisonUrl: `${BASE}/projects/${project.id}/compare/${cid}` } });
    check("no server errors", failed.length === 0, failed.slice(0, 3).join(" | "));
    if (consoleErrors.length) note(`console messages: ${consoleErrors.slice(0, 2).join(" | ")}`);
  } finally {
    await browser.close();
  }
}

// ================================================================================ confirm ambiguous music sync
// The user's "same TikTok sound" pair (copies of the uploads): audio offsets fit almost equally, so the
// Studio previews the strongest candidate and asks to confirm it; audition both, confirm in one click.
const TIKTOK_REF = process.env.TIKTOK_REF ?? path.join(ROOT, "data/projects/1c350e0d24cd4d2483b1c099a47fece0/videos/46454230d1d040ac93bcef26c802c7c3/original.mp4");
const TIKTOK_PERF = process.env.TIKTOK_PERF ?? path.join(ROOT, "data/projects/1c350e0d24cd4d2483b1c099a47fece0/videos/d795cfbf48d1499baa90a23490cc2092/original.mp4");

async function phaseConfirm() {
  const { browser, page, consoleErrors, failed } = await launch();
  await page.setViewportSize({ width: 1440, height: 900 });
  try {
    const name = `E2E confirm ${new Date().toISOString().slice(0, 19).replace("T", " ")}`;
    const project = await api("/api/projects", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ name, description: "Ambiguous music sync (copies of the user's TikTok-sound pair)" }) });
    await page.goto(`${BASE}/projects/${project.id}`);
    await page.locator("[data-testid=file-input-reference]").setInputFiles(TIKTOK_REF);
    await page.locator("[data-testid=pair-column-reference] video").waitFor({ timeout: 120_000 });
    await page.locator("[data-testid=file-input-performance]").setInputFiles(TIKTOK_PERF);
    await page.locator("[data-testid=pair-column-performance] video").waitFor({ timeout: 120_000 });
    await page.locator("[data-testid=thorough-option] input").check(); // as the user compared this pair
    await page.locator("[data-testid=compare-panel]").getByRole("button", { name: "Analyze & compare" }).click();
    await page.waitForURL(/\/compare\/[0-9a-f]{32}$/);
    const cid = page.url().split("/").pop();
    let c = await waitComparison(cid);
    check("TikTok pair compared (Thorough analysis)", c.status === "completed", c.error ?? "");
    const t0 = c.result.summary.timing;
    const cands = t0.audio_candidates ?? [];
    check("ambiguous match: needs confirmation, candidates listed, no repeat claim", !t0.available && t0.needs_confirmation && cands.length >= 2 && /ambiguous/.test(t0.omitted_reason ?? "") && !/repeat/i.test(t0.omitted_reason ?? ""),
      `${cands.slice(0, 2).map((x) => `${x.offset_s >= 0 ? "+" : ""}${x.offset_s.toFixed(2)} s @ ${x.correlation}`).join(" vs ")}; ratio ${t0.audio_peak_ratio}`);
    await openStudioTab(page, "Music sync");
    await page.locator("[data-testid=confirm-sync]").waitFor({ timeout: 30_000 });
    await page.getByTestId("candidate-waveform").first().waitFor({ timeout: 30_000 });
    check("audio candidates show real reference and take waveforms", (await page.getByTestId("candidate-waveform").count()) >= 2);
    await page.waitForFunction(() => [...document.querySelectorAll("[data-testid=synced-players] video")].every((v) => v.readyState >= 2), null, { timeout: 60_000 });
    const active = await page.getAttribute("[data-testid=sync-candidate][data-active=true]", "data-offset");
    check("strongest candidate previewed automatically", Number(active) === cands[0].offset_s && (await page.locator("[data-testid=preview-active]").isVisible()), `previewing ${active} s (not saved)`);
    const playOffset = async () => {
      await page.waitForTimeout(1600);
      const a = await measurePlayer(page, "player-reference");
      const b = await measurePlayer(page, "player-performance");
      await page.click("[data-testid=transport-play]");
      return { d: b.t - a.t, a, b };
    };
    await page.locator("[data-testid=sync-candidate]").nth(1).locator("[data-testid=audition-candidate]").click();
    const p2 = await playOffset();
    check("audition the other candidate: your video plays at its offset", !p2.a.paused && Math.abs(p2.d - cands[1].offset_s) < 0.12, `offset ${cands[1].offset_s} s -> measured ${p2.d.toFixed(3)} s`);
    await page.locator("[data-testid=sync-candidate]").nth(0).locator("[data-testid=audition-candidate]").click();
    const p1 = await playOffset();
    check("audition the strongest candidate again", Math.abs(p1.d - cands[0].offset_s) < 0.12, `offset ${cands[0].offset_s} s -> measured ${p1.d.toFixed(3)} s`);
    c = await api(`/api/comparisons/${cid}`);
    check("auditioning saved nothing", !c.result.summary.timing.available && !c.pending_realign);
    await page.locator("[data-testid=sync-candidate]").nth(0).locator("[data-testid=confirm-candidate]").click();
    for (let i = 0; i < 90; i++) {
      c = await api(`/api/comparisons/${cid}`);
      if (!c.pending_realign && c.result.summary.timing.offset_source === "manual") break;
      await new Promise((r) => setTimeout(r, 1000));
    }
    const t1 = c.result.summary.timing;
    check("one click confirms the music sync (same link)", c.id === cid && t1.offset_source === "manual" && t1.confirmation === "candidate" && Math.abs(t1.global_offset_s - cands[0].offset_s) < 0.002,
      `confirmed ${t1.global_offset_s} s; early/late ${t1.available ? `available, mean |error| ${t1.mean_abs_timing_error_s} s` : `withheld: ${t1.omitted_reason}`}`);
    await page.locator("[data-testid=beat-panel]").getByText("confirmed by you · audio candidate").waitFor({ timeout: 30_000 });
    check("confirm block gone; Studio shows the confirmed sync", (await page.locator("[data-testid=confirm-sync]").count()) === 0);
    await shot(page, "m-confirmed-sync");
    saveState({ confirm: { projectId: project.id, name, comparisonId: cid, comparisonUrl: `${BASE}/projects/${project.id}/compare/${cid}`, offset: t1.global_offset_s } });
    check("no server errors", failed.length === 0, failed.slice(0, 3).join(" | "));
    check("no console errors", consoleErrors.length === 0, consoleErrors.slice(0, 3).join(" | "));
  } finally {
    await browser.close();
  }
}

// ================================================================================ 8-count sections
async function dragFlag(page, selector, dxPx) {
  const b = await page.locator(selector).first().boundingBox();
  const x = b.x + b.width / 2;
  const y = b.y + Math.min(b.height / 2, 8);
  await page.mouse.move(x, y);
  await page.mouse.down();
  await page.mouse.move(x + dxPx / 2, y, { steps: 4 });
  await page.mouse.move(x + dxPx, y, { steps: 4 });
  await page.mouse.up();
}
const countsStatus = (page) =>
  page.evaluate(() => {
    const el = document.querySelector("[data-testid=counts-status]");
    return { source: el.dataset.source, count1: Number(el.dataset.count1), period: Number(el.dataset.period), text: el.textContent };
  });
const waitSaved = (page) => page.locator("[data-testid=practice-saved][data-state=saved]").waitFor({ timeout: 15_000 });

async function phaseCounts() {
  const st = loadState();
  const { browser, page, consoleErrors, failed } = await launch();
  await page.setViewportSize({ width: 1440, height: 900 });
  try {
    const cid = st.confirm.comparisonId;
    await api(`/api/comparisons/${cid}/practice`, { method: "PUT", headers: { "content-type": "application/json" }, body: JSON.stringify({}) }); // start clean
    const det = await api(`/api/comparisons/${cid}`);
    const offset = det.result.summary.timing.global_offset_s;
    const beats = await api(`/api/comparisons/${cid}/beats`);
    await page.goto(st.confirm.comparisonUrl);
    await page.locator("[data-testid=counts-lane]").waitFor({ timeout: 30_000 });
    await page.waitForFunction(() => [...document.querySelectorAll("[data-testid=synced-players] video")].every((v) => v.readyState >= 2), null, { timeout: 60_000 });
    let s = await countsStatus(page);
    check("beat positions suggested from the reference audio", beats.reliable && s.source === "audio" && (await page.locator("[data-testid=count-section]").count()) >= 2,
      `${beats.tempo_bpm} BPM, confidence ${beats.confidence}, ${beats.beats_s.length} beats; ${s.text}`);
    // Place Count 1 near 1.9 s: it snaps to the nearest suggested beat.
    await page.locator("[data-testid=transport-seek]").fill("1.9");
    await page.waitForTimeout(400);
    await page.click("[data-testid=set-count1]");
    await waitSaved(page);
    s = await countsStatus(page);
    const near = beats.beats_s.reduce((a, b) => (Math.abs(b - 1.9) < Math.abs(a - 1.9) ? b : a));
    check("Count 1 placed at the playhead (snapped to the suggested beat)", Math.abs(s.count1 - near) < 1e-6, `count 1 at ${s.count1} s`);
    const sec = await page.$$eval("[data-testid=count-section]", (els) => els.map((e) => ({ i: Number(e.dataset.index), a: Number(e.dataset.start), b: Number(e.dataset.end) })));
    const eightBeats = beats.beats_s.filter((b) => b >= s.count1 - 1e-6).slice(0, 9);
    check("each 8-count spans eight musical beats", Math.abs(sec[0].a - s.count1) < 1e-6 && Math.abs(sec[0].b - eightBeats[8]) < 1e-3, `8-count 1 = ${sec[0].a.toFixed(3)}–${sec[0].b.toFixed(3)} s`);
    // Correct the spacing with a second beat marker (8 beats later, slightly off on purpose).
    const second = s.count1 + 8 * s.period + 0.06;
    await page.locator("[data-testid=transport-seek]").fill(second.toFixed(2));
    await page.waitForTimeout(400);
    await page.click("[data-testid=set-second-beat]");
    await waitSaved(page);
    s = await countsStatus(page);
    const secondAt = Number(await page.getAttribute("[data-testid=second-beat-flag]", "data-time"));
    check("a second beat marker sets the beat spacing (Count 1 unchanged)", s.source === "manual" && Math.abs(s.count1 - near) < 1e-6 && Math.abs(s.period - (secondAt - s.count1) / 8) < 1e-3,
      `spacing ${s.period.toFixed(3)} s from beats at ${s.count1} and ${secondAt} s`);
    await dragFlag(page, "[data-testid=count1-flag]", 18);
    await waitSaved(page);
    const moved = await countsStatus(page);
    check("Count 1 can be dragged", moved.count1 > s.count1 + 0.05, `${s.count1} -> ${moved.count1.toFixed(3)} s`);
    // Custom marker: add, rename, move.
    await page.locator("[data-testid=transport-seek]").fill("6");
    await page.waitForTimeout(300);
    await page.click("[data-testid=add-marker]");
    await page.click("[data-testid=marker-label]");
    await page.fill("[data-testid=marker-input]", "Turn");
    await page.press("[data-testid=marker-input]", "Enter");
    const t0m = Number(await page.getAttribute("[data-testid=choreo-marker]", "data-time"));
    await dragFlag(page, "[data-testid=choreo-marker]", 40);
    await waitSaved(page);
    const m1 = await page.evaluate(() => { const e = document.querySelector("[data-testid=choreo-marker]"); return { t: Number(e.dataset.time), label: e.dataset.label }; });
    check("custom marker added, renamed and moved", m1.label === "Turn" && m1.t > t0m + 0.2, `"${m1.label}" ${t0m} -> ${m1.t} s`);
    // Click an 8-count: both clips go to its start via the confirmed music mapping.
    await page.locator("[data-testid=count-section]").nth(1).click();
    await page.waitForTimeout(800);
    const secs = await page.$$eval("[data-testid=count-section]", (els) => els.map((e) => Number(e.dataset.start)));
    let a = await measurePlayer(page, "player-reference");
    let b = await measurePlayer(page, "player-performance");
    check("clicking an 8-count seeks both clips to its start (music mapping)", Math.abs(a.t - secs[1]) < 0.04 && Math.abs(b.t - (a.t + offset)) < 0.04,
      `section 2 at ${secs[1].toFixed(3)} s: ref ${a.t.toFixed(3)} s, yours ${b.t.toFixed(3)} s (offset ${offset} s)`);
    const panelFindings = Number(await page.getAttribute("[data-testid=section-findings]", "data-count"));
    const [sa, sb] = [secs[1], (await page.$$eval("[data-testid=count-section]", (els) => Number(els[1].dataset.end)))];
    const count = page.getByRole("button", { name: "Count 11, 8-count 2", exact: true });
    const beatTime = Number(await count.getAttribute("data-time"));
    await count.click();
    await page.waitForFunction((t) => Math.abs(document.querySelector("[data-testid=player-reference] video").currentTime - t) < 0.04, beatTime);
    await count.and(page.locator('[aria-current="true"]')).waitFor({ timeout: 5_000 });
    check("individual counts seek and highlight their beat", await count.getAttribute("aria-current") === "true");
    check("the count ruler shows the reference waveform", await page.getByRole("img", { name: "Reference audio waveform" }).isVisible());
    const expected = det.result.findings.filter((f) => !f.suppressed && f.confidence >= 0.7 && f.ref_start_s < sb && f.ref_end_s > sa).length;
    check("section shows its reliable coaching findings", panelFindings === expected, `${panelFindings} reliable finding(s) in ${sa.toFixed(2)}–${sb.toFixed(2)} s`);
    await page.click("[data-testid=loop-section]");
    await page.waitForTimeout(2200);
    a = await measurePlayer(page, "player-reference");
    b = await measurePlayer(page, "player-performance");
    check("Loop this 8-count plays both clips inside the section", !a.paused && !b.paused && a.t >= sa - 0.05 && a.t <= sb + 0.05 && (await page.getAttribute("[data-testid=transport-loop]", "aria-pressed")) === "true",
      `ref ${a.t.toFixed(2)} s, yours ${b.t.toFixed(2)} s in ${sa.toFixed(2)}–${sb.toFixed(2)}`);
    await page.click("[data-testid=transport-play]");
    await shot(page, "k-counts");
    // Persistence: reload and compare.
    const savedBefore = await api(`/api/comparisons/${cid}/practice`);
    const beforeReload = await countsStatus(page);
    await page.reload();
    await page.locator("[data-testid=counts-lane]").waitFor({ timeout: 30_000 });
    const early = await countsStatus(page);
    await page.waitForTimeout(1500); // the audio beat suggestion arrives meanwhile
    const after = await countsStatus(page);
    check("the beat spacing is stable across reloads", Math.abs(early.period - beforeReload.period) < 1e-9 && Math.abs(after.period - beforeReload.period) < 1e-9,
      `${beforeReload.period.toFixed(4)} s before, ${early.period.toFixed(4)} / ${after.period.toFixed(4)} s after reload`);
    const m2 = await page.evaluate(() => { const e = document.querySelector("[data-testid=choreo-marker]"); return e ? { t: Number(e.dataset.time), label: e.dataset.label } : null; });
    check("counts and markers saved with the comparison (reload)", Math.abs(after.count1 - moved.count1) < 1e-6 && after.source === "manual" && m2?.label === "Turn" && Math.abs(m2.t - m1.t) < 1e-6,
      `count 1 ${after.count1}, spacing ${after.period.toFixed(3)} s, marker "${m2?.label}" at ${m2?.t} s`);
    saveState({ counts: { comparisonId: cid, practice: savedBefore } });
    // Known offset on a separate pair (journey): sections place your video by the reliable audio offset.
    const j = await api(`/api/comparisons/${st.comparisonId}`);
    await page.goto(st.comparisonUrl);
    await page.locator("[data-testid=counts-lane]").waitFor({ timeout: 30_000 });
    await page.waitForFunction(() => [...document.querySelectorAll("[data-testid=synced-players] video")].every((v) => v.readyState >= 2), null, { timeout: 60_000 });
    const js = await countsStatus(page);
    if (!(js.count1 > 0)) {
      await page.locator("[data-testid=transport-seek]").fill("1");
      await page.waitForTimeout(300);
      await page.click("[data-testid=set-count1]");
      await waitSaved(page);
    }
    await page.locator("[data-testid=count-section]").first().click();
    await page.waitForTimeout(800);
    a = await measurePlayer(page, "player-reference");
    b = await measurePlayer(page, "player-performance");
    const jo = j.result.summary.timing.global_offset_s;
    check("known offset (separate files): section seek uses the audio offset", j.result.summary.timing.offset_source === "audio" && Math.abs(b.t - (a.t + jo)) < 0.04,
      `offset ${jo} s; ref ${a.t.toFixed(3)} s, yours ${b.t.toFixed(3)} s`);
    check("no server errors", failed.length === 0, failed.slice(0, 3).join(" | "));
    check("no console errors", consoleErrors.length === 0, consoleErrors.slice(0, 3).join(" | "));
  } finally {
    await browser.close();
  }
}

// ================================================================================ Fix tracking here
async function phaseFix() {
  const st = loadState();
  const { browser, page, consoleErrors, failed } = await launch();
  await page.setViewportSize({ width: 1440, height: 900 });
  try {
    const cid = st.portrait.comparisonId;
    const before = await api(`/api/comparisons/${cid}`);
    const origId = before.performance_analysis_id;
    const orig = await api(`/api/analyses/${origId}`);
    const poses = await api(`/api/analyses/${origId}/poses?include_3d=false`);
    await page.goto(st.portrait.comparisonUrl);
    await page.waitForFunction(() => [...document.querySelectorAll("[data-testid=synced-players] video")].every((v) => v.readyState >= 2), null, { timeout: 60_000 });
    await page.locator("[data-testid=timeline-gap][data-side=performance]").first().waitFor({ timeout: 30_000 });
    // Pick the longest gap in your video's coverage row.
    const gaps = await page.$$eval("[data-testid=timeline-gap][data-side=performance]", (els) => els.map((e, i) => ({ i, a: Number(e.dataset.start), b: Number(e.dataset.end) })));
    const g = gaps.reduce((x, y) => (y.b - y.a > x.b - x.a ? y : x));
    await page.locator("[data-testid=timeline-gap][data-side=performance]").nth(g.i).dispatchEvent("pointerdown");
    await page.locator("[data-testid=fix-tracking][data-side=performance]").waitFor({ timeout: 10_000 });
    await page.waitForTimeout(700);
    const pf = await measurePlayer(page, "player-performance");
    check("Fix tracking here opens on the clicked gap, your video positioned before it", (await page.locator("[data-testid=box-draw-layer]").count()) === 1,
      `gap ${g.a.toFixed(2)}–${g.b.toFixed(2)} s (reference time); your video at ${pf.t.toFixed(2)} s`);
    // The dancer's box on the nearest tracked frame before the gap (from the analysis, slightly enlarged).
    const fps = 30;
    const k0 = poses.frame_indices.findIndex((f) => f >= Math.floor(pf.t * fps + 1e-3));
    let kb = k0;
    while (kb > 0 && !poses.bbox[kb]) kb--;
    await page.evaluate(async (t) => {
      const v = document.querySelector("[data-testid=player-performance] video");
      v.currentTime = t;
      await new Promise((r) => v.addEventListener("seeked", r, { once: true }));
    }, (poses.frame_indices[kb] + 0.5) / fps);
    await page.waitForTimeout(300);
    const bb = poses.bbox[kb];
    const pad = 0.08 * (bb[3] - bb[1]);
    const box = [Math.max(0, bb[0] - pad), Math.max(0, bb[1] - pad), Math.min(576, bb[2] + pad), Math.min(1024, bb[3] + pad)];
    const m = await measurePlayer(page, "player-performance");
    const [x1, y1] = toPagePx(m, box[0], box[1]);
    const [x2, y2] = toPagePx(m, box[2], box[3]);
    await page.mouse.move(x1, y1);
    await page.mouse.down();
    await page.mouse.move((x1 + x2) / 2, (y1 + y2) / 2, { steps: 4 });
    await page.mouse.move(x2, y2, { steps: 4 });
    await page.mouse.up();
    await page.locator("[data-testid=fix-draft][data-ready=true]").waitFor({ timeout: 5000 });
    await page.click("[data-testid=fix-submit]");
    const sawProgress = await page.locator("[data-testid=fix-progress]").waitFor({ timeout: 20_000 }).then(() => true).catch(() => false);
    let c;
    for (let i = 0; i < 400; i++) {
      c = await api(`/api/comparisons/${cid}`);
      if (!c.pending_realign) break;
      await new Promise((r) => setTimeout(r, 1500));
    }
    check("recovery progress shown while the interval is re-tracked", sawProgress);
    const rep2 = await api(`/api/analyses/${c.performance_analysis_id}`);
    const origAfter = await api(`/api/analyses/${origId}`);
    const rr = rep2.quality.recovery?.repair;
    check("repaired analysis saved separately; the comparison uses it (same link)", c.id === cid && c.performance_analysis_id !== origId && rep2.config.repair?.base_analysis_id === origId && origAfter.status === "completed" && JSON.stringify(origAfter.quality) === JSON.stringify(orig.quality),
      `interval ${rr?.start_s}–${rr?.end_s} s: dancer frames ${rr?.dancer_frames_before} -> ${rr?.dancer_frames_after} of ${rr?.frames}; method ${rep2.quality.recovery?.guide_used}`);
    check("the repair found the dancer in more of the interval", rr && rr.dancer_frames_after >= rr.dancer_frames_before, `${rr?.dancer_frames_before} -> ${rr?.dancer_frames_after}`);
    await page.locator("[data-testid=repaired-badge]").waitFor({ timeout: 30_000 });
    await shot(page, "f-repaired");
    // Back to the original tracking (previous result remains available).
    await page.click("[data-testid=use-original-tracking]");
    for (let i = 0; i < 120; i++) {
      c = await api(`/api/comparisons/${cid}`);
      if (!c.pending_realign && c.performance_analysis_id === origId) break;
      await new Promise((r) => setTimeout(r, 1000));
    }
    check("the original tracking can be used again", c.performance_analysis_id === origId && c.result.summary.frames_compared === before.result.summary.frames_compared,
      `${c.result.summary.frames_compared} frames compared, as before`);
    // Very short gap of the same dancer: dashed estimate for playback only.
    const p2 = await api(`/api/analyses/${origId}/poses?include_3d=false`);
    const st2 = p2.frame_status;
    let short = -1;
    for (let k = 1; k < st2.length - 2 && short < 0; k++) {
      if (st2[k] === "lost" && (st2[k - 1] === "tracked" || st2[k - 1] === "low_confidence")) {
        let e = k;
        while (e < st2.length && st2[e] === "lost") e++;
        if (e < st2.length && e - k <= 6 && (st2[e] === "tracked" || st2[e] === "low_confidence")) short = k;
      }
    }
    if (short >= 0) {
      await page.reload();
      await page.waitForFunction(() => [...document.querySelectorAll("[data-testid=synced-players] video")].every((v) => v.readyState >= 2), null, { timeout: 60_000 });
      await openStudioTab(page, "Music sync");
      await page.click("[data-testid=toggle-marking]"); // move your video on its own
      await page.evaluate(async (t) => {
        const v = document.querySelector("[data-testid=player-performance] video");
        v.currentTime = t;
        await new Promise((r) => v.addEventListener("seeked", r, { once: true }));
      }, (p2.frame_indices[short] + 0.5) / 30);
      await page.waitForTimeout(500);
      const est = await page.evaluate(() => ({ status: document.querySelector("[data-testid=player-performance] [data-testid=pose-overlay]")?.dataset.poseStatus, badge: document.querySelector("[data-testid=player-performance]")?.parentElement?.querySelector("[data-testid=gap-badge]")?.textContent }));
      check("short gap of the same dancer: dashed playback estimate, labelled", est.status === "estimate" && /estimate/.test(est.badge ?? ""), `frame ${p2.frame_indices[short]}: ${est.badge}`);
      await shot(page, "f-estimate");
      check("the estimated frame has no pose in the analysis data (never stored or scored)", p2.detected[short] === false && p2.kp2d[short].every((v) => v === null),
        `frame ${p2.frame_indices[short]}: detected ${p2.detected[short]}`);
    } else note("no short bounded gap in this analysis to show an estimate");
    check("no server errors", failed.length === 0, failed.slice(0, 3).join(" | "));
    check("no console errors", consoleErrors.length === 0, consoleErrors.slice(0, 3).join(" | "));
  } finally {
    await browser.close();
  }
}

// ================================================================================ coaching + another take
// Baseline = the journey comparison (reference dancer 4 vs performance dancer 5). "Try this next" picks a
// well-supported difference; replay loops it in both clips; another take (dancer 4 herself, cropped like
// the performance) is uploaded from the Studio and compared on the same feature and moment.
const TAKE2_BOX = [386.7, 220, 570.7, 568]; // dancer 4 in crop=720:540:950:380,scale=960:720 at 0.4 s

async function phaseCoach() {
  const st = loadState();
  const { browser, page, consoleErrors, failed } = await launch();
  await page.setViewportSize({ width: 1440, height: 900 });
  try {
    const base = await api(`/api/comparisons/${st.comparisonId}`);
    await page.goto(st.comparisonUrl);
    await page.locator("[data-testid=try-next]").waitFor({ timeout: 30_000 });
    await page.waitForFunction(() => [...document.querySelectorAll("[data-testid=synced-players] video")].every((v) => v.readyState >= 2), null, { timeout: 60_000 });
    const kind = await page.getAttribute("[data-testid=try-next]", "data-kind");
    const feature = await page.getAttribute("[data-testid=try-next-finding]", "data-feature").catch(() => null);
    const fid = await page.getAttribute("[data-testid=try-next-finding]", "data-finding").catch(() => null);
    const f = base.result.findings.find((x) => x.id === fid);
    check("Try this next shows one well-supported difference", kind === "finding" && !!f && !f.suppressed && f.confidence >= 0.7,
      f ? `${f.message} (confidence ${f.confidence})` : `kind ${kind}`);
    const measured = (await page.locator("[data-testid=try-next-measurement]").innerText()).replace(/\s+/g, " ");
    const tip = (await page.locator("[data-testid=try-next-tip]").innerText()).replace(/\s+/g, " ");
    check("tip shows interval, measurement with units, and one adjustment", /reference .*you .*difference/i.test(measured) && /°|deg/.test(measured) && tip.length > 20,
      `${measured.slice(0, 150)} | ${tip.slice(0, 120)}`);
    await page.click("[data-testid=replay-moment]");
    await page.waitForTimeout(2600);
    const a = await measurePlayer(page, "player-reference");
    const b = await measurePlayer(page, "player-performance");
    check("Replay this moment loops the interval in both clips", !a.paused && !b.paused && a.t >= f.practice.ref_start_s - 0.05 && a.t <= f.practice.ref_end_s + 0.05 && (await page.getAttribute("[data-testid=transport-loop]", "aria-pressed")) === "true",
      `loop ${f.practice.ref_start_s}–${f.practice.ref_end_s} s at ${f.practice.playback_rate}×; ref ${a.t.toFixed(2)} s, perf ${b.t.toFixed(2)} s`);
    await page.click("[data-testid=transport-play]");
    await shot(page, "c-try-next-replay");
    // Another take, uploaded from the Studio.
    const take = path.join(SHOTS, "take2_dancer4.mp4");
    const { execFileSync } = await import("node:child_process");
    execFileSync("ffmpeg", ["-v", "error", "-y", "-ss", "0.6", "-i", REF, "-t", "5.9", "-vf", "crop=720:540:950:380,scale=960:720", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-c:a", "aac", take]);
    await page.locator("[data-testid=another-take] [data-testid=file-input-performance]").setInputFiles(take);
    await page.locator("[data-testid=take-ready]").waitFor({ timeout: 180_000 });
    const proj = await api(`/api/projects/${base.project_id}`);
    const take2 = proj.videos.filter((v) => v.role === "performance").sort((x, y) => x.created_at.localeCompare(y.created_at)).at(-1);
    // The user trims the take and marks the dancer (the "trim it or select the dancer first" step).
    await api(`/api/videos/${take2.id}`, { method: "PATCH", headers: { "content-type": "application/json" },
      body: JSON.stringify({ trim_start_s: 0.0, trim_end_s: 4.9, dancer_selection: { time_s: 0.4, method: "box", box: TAKE2_BOX } }) });
    await page.click("[data-testid=compare-take]");
    await page.waitForURL((u) => u.pathname.includes("/compare/") && !u.pathname.endsWith(st.comparisonId), { timeout: 30_000 });
    const cid = page.url().split("/").pop();
    const c = await waitComparison(cid);
    check("another take saved as a separate comparison linked to the baseline", c.status === "completed" && c.id !== base.id && c.options.baseline?.comparison_id === base.id && c.options.baseline?.feature === feature,
      `${c.label}; baseline ${c.options.baseline?.comparison_id}; feature ${c.options.baseline?.feature}`);
    await page.locator("[data-testid=take-comparison] [data-testid=take-reason]").waitFor({ timeout: 30_000 });
    const tc = await api(`/api/comparisons/${cid}/take-comparison`);
    check("the same feature, side, units and reference interval are compared", tc.feature === feature && tc.unit === f.measurement.unit && tc.ref_start_s === Math.round(f.ref_start_s * 1000) / 1000 && tc.ref_end_s === Math.round(f.ref_end_s * 1000) / 1000,
      `${tc.label} (${tc.unit}, ${tc.side}) ${tc.ref_start_s}–${tc.ref_end_s} s; mirrored ${tc.baseline.mirror_used}/${tc.take.mirror_used}`);
    check("judged on samples reliable in the reference and both takes", tc.common_samples <= tc.interval_samples && tc.common_samples <= Math.min(tc.baseline.valid_samples, tc.take.valid_samples) &&
      (tc.judgement === "withheld" ? tc.common_coverage < 0.6 || tc.baseline.mirror_used !== tc.take.mirror_used : tc.common_coverage >= 0.6),
      `${tc.common_samples}/${tc.interval_samples} common (${Math.round(tc.common_coverage * 100)}%); earlier ${tc.baseline.mean_abs_difference}, this ${tc.take.mean_abs_difference} -> ${tc.judgement}: ${tc.reason}`);
    const shown = await page.getAttribute("[data-testid=take-comparison]", "data-judgement");
    check("Studio shows the take comparison and keeps replay available", shown === tc.judgement && (await page.locator("[data-testid=replay-take-moment]").isVisible()) && (await page.locator("[data-testid=replay-moment]").isVisible()));
    await shot(page, "c-take-comparison");
    saveState({ coach: { comparisonId: cid, comparisonUrl: `${BASE}/projects/${base.project_id}/compare/${cid}`, judgement: tc.judgement, feature } });
    check("no server errors", failed.length === 0, failed.slice(0, 3).join(" | "));
    check("no console errors", consoleErrors.length === 0, consoleErrors.slice(0, 3).join(" | "));
  } finally {
    await browser.close();
  }
}

// ================================================================================ Thorough Analysis in the UI
async function phaseThoroughUi() {
  const { portrait } = loadState();
  const { browser, page, consoleErrors, failed } = await launch();
  await page.setViewportSize({ width: 1440, height: 900 });
  try {
    await page.goto(`${BASE}/projects/${portrait.projectId}`);
    await page.locator("[data-testid=thorough-option] input").check();
    await page.locator("[data-testid=compare-panel]").getByRole("button", { name: "Analyze & compare" }).click();
    await page.waitForURL(/\/compare\/[0-9a-f]{32}$/);
    const cid = page.url().split("/").pop();
    const stages = new Set();
    for (let i = 0; i < 600; i++) {
      const text = await page.locator("[data-testid=comparison-progress]").innerText().catch(() => "");
      for (const sname of ["Following the dancer with SAM 2", "Estimating poses (every frame)", "Recovering weak spans", "Generating feedback", "Aligning movements"]) if (text.includes(sname)) stages.add(sname);
      const c = await api(`/api/comparisons/${cid}`);
      if (!["queued", "running"].includes(c.status)) break;
      await page.waitForTimeout(250);
    }
    const c = await waitComparison(cid);
    check("thorough comparison completed", c.status === "completed", c.error ?? "");
    check("progress showed the recovery stage", stages.has("Recovering weak spans"), [...stages].join(" -> "));
    check("SAM 2 followed the dancer before pose recovery", stages.has("Following the dancer with SAM 2"), [...stages].join(" -> "));
    const ra = await api(`/api/analyses/${c.reference_analysis_id}`);
    const pa = await api(`/api/analyses/${c.performance_analysis_id}`);
    check("both analyses store Thorough, Heavy and their actual CPU device", [ra, pa].every((a) =>
      a.config.mode === "thorough" && a.config.variant === "heavy" && a.config.processing_fps === null &&
      a.model_name === "MediaPipe pose_landmarker_heavy" && a.device === "cpu" &&
      !!a.config.recovery && a.quality.recovery?.heavy_retries === 0),
      `recovered ${ra.quality.recovery?.recovered_frames} frames, legs ${ra.quality.recovery?.recovered_leg_frames}; unresolved ${ra.quality.recovery?.unresolved_gaps?.length}; ${ra.processing_time_s} s`);
    await page.locator("[data-testid=tracking-badge][data-mode=thorough]").first().waitFor({ timeout: 30_000 });
    check("Studio labels both videos as Thorough", (await page.locator("[data-testid=tracking-badge][data-mode=thorough]").count()) === 2);
    check("Studio shows the actual pose model and device for both videos",
      (await page.locator("[data-testid=pose-model-device]").allTextContents()).every((text) => text === "MediaPipe Heavy · CPU"));
    const badge = (await page.locator("[data-testid=tracking-badge]").first().innerText()).replace(/\s+/g, " ");
    check("Studio shows which method ran", /Thorough · SAM 2/.test(badge) && ra.quality.recovery?.guide_used === "sam2",
      `${badge}; SAM 2 ${ra.quality.recovery?.sam_samples} samples in ${ra.quality.recovery?.sam_seconds} s, ${ra.quality.recovery?.sam_flags?.length} flags, Heavy retries ${ra.quality.recovery?.heavy_retries}`);
    saveState({ thorough: { comparisonId: cid, comparisonUrl: `${BASE}/projects/${portrait.projectId}/compare/${cid}` } });
    check("no server errors", failed.length === 0, failed.slice(0, 3).join(" | "));
    check("no console errors", consoleErrors.length === 0, consoleErrors.slice(0, 3).join(" | "));
  } finally {
    await browser.close();
  }
}

// ================================================================================ reopen after restart
async function phaseReopenAll() {
  const st = loadState();
  const links = [
    ["user's saved comparison (no box)", `${BASE}/projects/20f3898279ae423fbc6e795fa50e71f4/compare/998d92ce9ff9401289c8b1dea1a2daf5`],
    ["user's saved comparison (box)", `${BASE}/projects/20f3898279ae423fbc6e795fa50e71f4/compare/c4cc65abbe6a4e419bdab3abf6b87bb4`],
    ["portrait same-source", st.portrait?.comparisonUrl],
    ["thorough", st.thorough?.comparisonUrl],
    ["manual beat", st.beat?.comparisonUrl],
    ["another take", st.coach?.comparisonUrl],
    ["confirmed music sync + 8-counts", st.confirm?.comparisonUrl],
  ].filter(([, u]) => !!u);
  const { browser, page, consoleErrors, failed, writes } = await launch();
  await page.setViewportSize({ width: 1440, height: 900 });
  try {
    for (const [label, url] of links) {
      const id = url.split("/").pop();
      const before = await api(`/api/comparisons/${id}`);
      await page.goto(url);
      await page.locator("[data-testid=synced-players]").waitFor({ timeout: 30_000 });
      await page.waitForFunction(() => [...document.querySelectorAll("[data-testid=synced-players] video")].every((v) => v.readyState >= 2), null, { timeout: 60_000 });
      await page.waitForTimeout(600);
      const m = await measurePlayer(page, "player-reference");
      const after = await api(`/api/comparisons/${id}`);
      check(`reopened after restart: ${label}`, after.status === "completed" && JSON.stringify(after.result.summary) === JSON.stringify(before.result.summary) && m.img.h > 100 && !!m.canvas,
        `${after.result.summary.n_findings} findings, timing ${after.result.summary.timing.available ? after.result.summary.timing.offset_source : "omitted"}; image ${r1(m.img.w)}x${r1(m.img.h)}`);
    }
    if (st.counts?.practice && st.confirm) {
      const now = await api(`/api/comparisons/${st.confirm.comparisonId}/practice`);
      const c = await api(`/api/comparisons/${st.confirm.comparisonId}`);
      const same = ["count1_s", "spacing_marker_s", "spacing_beats", "beat_source"].every((k) => now[k] === st.counts.practice[k]) && JSON.stringify(now.markers) === JSON.stringify(st.counts.practice.markers);
      check("after restart: confirmed sync, Count 1, spacing and markers persisted", same && c.result.summary.timing.confirmation === "candidate",
        `count 1 ${now.count1_s} s, second beat ${now.spacing_marker_s} s (${now.spacing_beats} beats), ${now.markers.length} marker(s); sync ${c.result.summary.timing.global_offset_s} s confirmed`);
      await page.goto(st.confirm.comparisonUrl);
      await page.locator("[data-testid=counts-lane]").waitFor({ timeout: 30_000 });
      await page.waitForTimeout(1500);
      const label = await page.getAttribute("[data-testid=choreo-marker]", "data-label");
      check("after restart: the 8-count lane shows the saved layout", Number(await page.getAttribute("[data-testid=counts-status]", "data-count1")) === now.count1_s && label === now.markers[0]?.label,
        `Count 1 at ${now.count1_s} s, marker "${label}"`);
    }
    await shot(page, "r-reopened");
    check("reopening wrote nothing", writes.length === 0, writes.join(", "));
    check("no server errors", failed.length === 0, failed.slice(0, 3).join(" | "));
    check("no console errors", consoleErrors.length === 0, consoleErrors.slice(0, 3).join(" | "));
  } finally {
    await browser.close();
  }
}

// ================================================================================ Precision 3D (opt-in)
/** Replay sample the 3D view shows, and how many pixels its canvas has drawn. */
async function replayState(page) {
  return page.evaluate(() => {
    const root = document.querySelector("[data-testid=p3d-replay]");
    const c = root?.querySelector("canvas");
    if (!root || !c) return null;
    const d = c.getContext("2d").getImageData(0, 0, c.width, c.height).data;
    let drawn = 0;
    for (let i = 3; i < d.length; i += 4) if (d[i] !== 0) drawn++;
    return { sample: Number(root.dataset.sample), azimuth: Number(root.dataset.azimuth), drawn, time: root.querySelector("[data-testid=p3d-replay-time]")?.textContent ?? "" };
  });
}

async function phasePrecision3d() {
  const st = loadState();
  const cid = process.env.P3D_COMPARISON ?? st.comparisonId;
  const reopen = process.argv[3] === "reopen";
  const engine = process.env.P3D_ENGINE ?? "mediapipe";
  const before = await api(`/api/comparisons/${cid}`);
  const url = `${BASE}/projects/${before.project_id}/compare/${cid}`;
  const { browser, page, consoleErrors, failed, writes } = await launch();
  await page.setViewportSize({ width: 1440, height: 900 });
  try {
    await page.goto(url);
    await openStudioTab(page, "Precision 3D");
    await page.locator("[data-testid=precision3d]").waitFor({ timeout: 30_000 });
    await page.waitForFunction(() => [...document.querySelectorAll("[data-testid=synced-players] video")].every((v) => v.readyState >= 2), null, { timeout: 60_000 });
    if (engine !== "mediapipe") {
      await page.locator("[data-testid=precision3d] button", { hasText: engine === "gvhmr" ? "GVHMR" : engine }).first().click();
      await page.waitForFunction((e) => document.querySelector("[data-testid=precision3d]")?.dataset.engine === e, engine, { timeout: 10_000 });
      await page.waitForTimeout(800);
    }
    let state = await api(`/api/comparisons/${cid}/precision3d?engine=${engine}`);
    if (!reopen) {
      const retry = state.job && ["failed", "cancelled", "interrupted"].includes(state.job.status) && !state.result;
      if (retry) {
        check("a failed run is shown with its reason and can be tried again", (await page.getAttribute("[data-testid=precision3d]", "data-state")) === "failed" && (await page.locator("[data-testid=p3d-error]").innerText()).length > 10,
          (await page.locator("[data-testid=p3d-error]").innerText()).slice(0, 160));
      } else {
        check("Precision 3D is opt-in and needs the music clock", state.ready && !state.job && !state.result && (await page.getAttribute("[data-testid=precision3d]", "data-state")) === "idle",
          `music clock: ${before.result.summary.timing.offset_source} ${before.result.summary.timing.global_offset_s} s; backends: ${state.backends.map((b) => `${b.id}=${b.available ? "ok" : "missing " + b.missing.length}`).join(", ")}`);
      }
      const t0 = Date.now();
      await page.click(retry ? "[data-testid=p3d-retry]" : "[data-testid=p3d-run]");
      await page.locator("[data-testid=p3d-progress]").waitFor({ timeout: 30_000 });
      check("progress is shown while the Thorough + Heavy analyses and the 3D job run", true, (await page.locator("[data-testid=p3d-progress]").innerText()).replace(/\s+/g, " ").slice(0, 160));
      await page.waitForFunction(() => document.querySelector("[data-testid=precision3d]")?.dataset.state !== "running", null, { timeout: 3_600_000, polling: 2000 });
      state = await api(`/api/comparisons/${cid}/precision3d?engine=${engine}`);
      check("Precision 3D finished", state.job?.status === "completed" && !!state.result, `${Math.round((Date.now() - t0) / 1000)} s wall clock; ${state.job?.error ?? ""}`);
    } else {
      check("reopened: the saved 3D result is shown without running anything", !!state.result && state.job?.status === "completed" && (await page.getAttribute("[data-testid=precision3d]", "data-state")) === "done");
    }
    const res = state.result;
    if (engine === "gvhmr") {
      const m = res.model;
      const shown = await page.getAttribute("[data-testid=p3d-model]", "data-model");
      check("the saved result names GVHMR as the engine that actually ran (its own run record)",
        res.engine === "gvhmr" && m.engine === "gvhmr" && m.id === "gvhmr" && !!m.code?.commit && Object.values(m.checkpoints ?? {}).every((c) => /^[0-9a-f]{64}$/.test(c.sha256)) && !!m.devices?.gvhmr && shown === "gvhmr",
        `${m.name}; code ${m.code?.commit?.slice(0, 7)}; devices ${JSON.stringify(m.devices)}; performance ${res.model.performance_model_id} ${JSON.stringify(res.model.performance_devices)}; camera ${m.camera}; ran ${m.ran_at}`);
    } else {
      check("saved with the model version, flip test and estimated label", res.estimated && res.model.variant === "heavy" && !!res.model.model_sha256 && Object.values(res.sides).every((x) => x.flip_matched_fraction > 0.5) && (await page.locator("[data-testid=precision3d]").innerText()).includes("estimated 3D"),
        `${res.model.name}, MediaPipe ${res.model.mediapipe_version}; flip test ${Object.values(res.sides).map((x) => Math.round(x.flip_matched_fraction * 100) + "%").join("/")}; views ${res.views.reference}/${res.views.performance}`);
    }
    const rows = await page.$$eval("[data-testid=p3d-metrics] tr", (trs) => trs.map((tr) => ({ key: tr.dataset.key, rel: tr.dataset.reliability, text: tr.lastElementChild.textContent })));
    check("numbers only for metrics reliable enough in these views", rows.length === 12 && rows.every((r) => (r.rel === "numeric" ? /\d/.test(r.text) : !/\d/.test(r.text))),
      rows.map((r) => `${r.key}:${r.rel}`).join(" "));
    if (res.correction) {
      const c = res.correction;
      const where = await page.locator("[data-testid=p3d-where]").innerText();
      const part = await page.locator("[data-testid=p3d-part]").innerText();
      const action = await page.locator("[data-testid=p3d-action]").innerText();
      check("one correction with count, body part and direction", where === c.where && part.toLowerCase() === c.body_part && action.toLowerCase().includes(c.action.toLowerCase()), `${where} · ${part}: ${action}`);
      await page.click("[data-testid=p3d-loop]");
      await page.waitForTimeout(2200);
      const a = await measurePlayer(page, "player-reference");
      const b = await measurePlayer(page, "player-performance");
      check("Loop this count loops that count in both clips", !a.paused && !b.paused && a.t >= c.loop_start_s - 0.05 && a.t <= c.loop_end_s + 0.05 && (await page.getAttribute("[data-testid=transport-loop]", "aria-pressed")) === "true",
        `loop ${c.loop_start_s}–${c.loop_end_s} s; ref ${a.t.toFixed(2)} s`);
      await page.click("[data-testid=transport-play]");
    } else {
      check("no 3D correction, with the reason, and the 2D feedback kept", (await page.locator("[data-testid=p3d-none]").innerText()).length > 10 && (await page.locator("[data-testid=try-next]").isVisible()),
        await page.locator("[data-testid=p3d-none]").innerText());
    }
    const times = res.replay.times_s;
    const nearest = (t) => times.reduce((best, x, i) => (Math.abs(x - t) < Math.abs(times[best] - t) ? i : best), 0);
    const tA = times[Math.floor(times.length * 0.25)];
    const tB = times[Math.floor(times.length * 0.7)];
    await seekMaster(page, tA);
    await page.waitForTimeout(400);
    const ra = await replayState(page);
    await seekMaster(page, tB);
    await page.waitForTimeout(400);
    const rb = await replayState(page);
    check("the 3D replay follows the video playhead (music clock pairing)", ra.sample === nearest(tA) && rb.sample === nearest(tB) && ra.drawn > 500 && rb.drawn > 500,
      `t ${tA.toFixed(2)} -> sample ${ra.sample}, t ${tB.toFixed(2)} -> sample ${rb.sample}; ${rb.time}`);
    await page.click("[data-testid=p3d-view-Side]");
    await page.waitForTimeout(200);
    const side = await replayState(page);
    check("the common virtual camera turns (side view)", side.azimuth === 90 && side.drawn > 500, `azimuth ${side.azimuth}`);
    await page.locator("[data-testid=precision3d]").scrollIntoViewIfNeeded();
    await shot(page, reopen ? "p3d-reopened" : "p3d-result");
    check("2D feedback stays on the page", (await page.locator("[data-testid=try-next]").isVisible()) && (await page.locator("[data-testid=counts-lane]").count()) === 1);
    if (reopen) check("reopening wrote nothing", writes.length === 0, writes.join(", "));
    saveState({ [`precision3d_${engine}`]: { comparisonId: cid, comparisonUrl: url, correction: res.correction?.text ?? null } });
    check("no server errors", failed.length === 0, failed.slice(0, 3).join(" | "));
    check("no console errors", consoleErrors.length === 0, consoleErrors.slice(0, 3).join(" | "));
  } finally {
    await browser.close();
  }
}

// ============================================================================ tracker choice (SAM 2.1 / SAM 3)
async function phaseTrackerUi() {
  const st = loadState();
  const { projectId, referenceVideoId, performanceVideoId } = st;
  if (!projectId) throw new Error("run the setup phase first");
  const status = await api("/api/system/status");
  const sam2 = status.backends.find((b) => b.id === "sam2");
  const sam3 = status.backends.find((b) => b.id === "sam3");
  check("system status lists sam2 and sam3 backends", !!sam2 && !!sam3, `sam2 available=${sam2?.available}, sam3 available=${sam3?.available}`);
  const { browser, page, consoleErrors, failed } = await launch();
  await page.setViewportSize({ width: 1440, height: 900 });
  try {
    await page.goto(`${BASE}/projects/${projectId}`);
    await page.locator("[data-testid=thorough-option] input").waitFor();
    check("tracker choice hidden until Thorough is checked", (await page.locator("[data-testid=tracker-choice]").count()) === 0);
    await page.locator("[data-testid=thorough-option] input").check();
    await page.locator("[data-testid=tracker-choice]").waitFor({ timeout: 10_000 });
    check("Dancer tracker fieldset appears with Thorough", true);
    const sam2Input = page.locator("[data-testid=tracker-option-sam2] input");
    const sam3Input = page.locator("[data-testid=tracker-option-sam3] input");
    check("SAM 2.1 is selected by default", await sam2Input.isChecked() && !(await sam3Input.isChecked()));
    const sam3Disabled = await sam3Input.isDisabled();
    check("SAM 3 input is disabled exactly when the backend is unavailable", sam3Disabled === (sam3.available === false), `disabled=${sam3Disabled}, available=${sam3.available}`);
    check("data-available matches the backend", (await page.locator("[data-testid=tracker-option-sam3]").getAttribute("data-available")) === String(!!sam3.available));
    const detail = (await page.locator("[data-testid=tracker-detail-sam3]").innerText()).replace(/\s+/g, " ");
    if (sam3.available === false) {
      check("SAM 3 detail says it is unavailable here (short line, no repeated label)", /^Unavailable on this computer/.test(detail), detail);
      await page.locator("[data-testid=tracker-reason-sam3] summary").click();
      const reason = (await page.locator("[data-testid=tracker-reason-sam3]").innerText()).replace(/\s+/g, " ");
      const head = sam3.unavailable_reason.slice(0, 30);
      check("What's missing shows the backend's reason", reason.includes(head), reason.slice(0, 200));
      check("What's missing points to make sam3-setup", /make sam3-setup/.test(reason), reason.slice(-160));
    }
    await page.locator("[data-testid=compare-panel]").screenshot({ path: path.join(SHOTS, "tracker-choice.png") });
    // System page: the tracker rows.
    await page.goto(`${BASE}/settings`);
    const row2 = page.locator("[data-testid=backend-sam2]");
    const row3 = page.locator("[data-testid=backend-sam3]");
    await row3.waitFor({ timeout: 20_000 });
    const t2 = (await row2.innerText()).replace(/\s+/g, " ");
    const t3 = (await row3.innerText()).replace(/\s+/g, " ");
    check("System page lists SAM 2.1 as the default tracker", /SAM 2\.1/.test(t2) && /default/.test(t2) && /available/.test(t2), t2.slice(0, 160));
    check("System page lists SAM 3 as unavailable with the reason", /unavailable/.test(t3) && t3.includes(sam3.unavailable_reason.slice(0, 30)), t3.slice(0, 200));
    await row3.scrollIntoViewIfNeeded();
    const list = page.locator("div").filter({ has: row2 }).filter({ has: row3 }).last();
    await list.screenshot({ path: path.join(SHOTS, "system-trackers.png") });
    check("no console errors on the tracker UI", consoleErrors.length === 0, consoleErrors.slice(0, 3).join(" | "));
    check("no server errors on the tracker UI", failed.length === 0, failed.slice(0, 3).join(" | "));

    // Fallback end to end: request SAM 3 through the API (one real SAM 2.1 + Heavy job).
    if (sam3.available !== false) { note("SAM 3 is available here: fallback check skipped"); return; }
    const created = await api(`/api/projects/${projectId}/comparisons`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        reference_video_id: referenceVideoId,
        performance_video_id: performanceVideoId,
        analysis: { backend: "mediapipe", mode: "thorough", tracker: "sam3" },
        label: "tracker-ui SAM 3 fallback",
      }),
    });
    note(`comparison ${created.id} requested with tracker sam3`);
    const c = await waitComparison(created.id);
    check("SAM 3 request completed through fallback", c.status === "completed", c.error ?? "");
    const ra = await api(`/api/analyses/${c.reference_analysis_id}`);
    const pa = await api(`/api/analyses/${c.performance_analysis_id}`);
    for (const [side, a] of [["reference", ra], ["performance", pa]]) {
      const r = a.quality.recovery ?? {};
      check(`${side}: requested sam3, ran sam2, Heavy, identity gate recorded`,
        r.tracker_requested === "sam3" && r.guide_used === "sam2" && a.model_name === "MediaPipe pose_landmarker_heavy" && r.identity_gate && typeof r.identity_gate === "object",
        `requested=${r.tracker_requested} guide=${r.guide_used} model=${a.model_name} gate=${r.identity_gate ? "yes" : "no"}`);
      check(`${side}: fallback reason recorded and mentions CUDA`, /CUDA/i.test(r.tracker_fallback_reason ?? ""), (r.tracker_fallback_reason ?? "").slice(0, 160));
    }
    saveState({ trackerUi: { comparisonId: created.id } });
    await page.goto(`${BASE}/projects/${projectId}/compare/${created.id}`);
    await page.locator("[data-testid=tracking-badge]").first().waitFor({ timeout: 60_000 });
    const badges = await page.locator("[data-testid=tracking-badge]").allInnerTexts();
    check("Studio badges read SAM 3 fallback", badges.length === 2 && badges.every((b) => /SAM 3 fallback/.test(b)), badges.join(" | ").replace(/\s+/g, " "));
    await openStudioTab(page, "Tracking");
    for (const side of ["reference", "performance"]) {
      const ran = (await page.locator(`[data-testid=tracker-ran-${side}]`).innerText()).trim();
      const fb = (await page.locator(`[data-testid=tracker-fallback-${side}]`).innerText()).replace(/\s+/g, " ");
      check(`Tracking tab (${side}) shows SAM 2.1 ran and the fallback reason`, /SAM 2\.1/.test(ran) && /CUDA/i.test(fb), `${ran}; ${fb.slice(0, 140)}`);
    }
    await page.locator("[data-testid=tracking-details-reference]").scrollIntoViewIfNeeded();
    await shot(page, "studio-fallback");
    check("no server errors in the Studio", failed.length === 0, failed.slice(0, 3).join(" | "));
    check("no console errors in the Studio", consoleErrors.length === 0, consoleErrors.slice(0, 3).join(" | "));
  } finally {
    await browser.close();
  }
}

// ============================================================ saved comparisons still open (read-only)
async function phaseReopenSaved() {
  const projects = await api("/api/projects");
  const targets = [];
  for (const p of projects) {
    const d = await api(`/api/projects/${p.id}`);
    for (const c of d.comparisons ?? []) if (c.status === "completed") targets.push({ pid: p.id, cid: c.id, name: p.name });
  }
  note(`${projects.length} projects, ${targets.length} completed comparisons`);
  check("at least one completed comparison to reopen", targets.length > 0, `${targets.length}`);
  const { browser, page, consoleErrors, failed, writes } = await launch();
  await page.setViewportSize({ width: 1440, height: 900 });
  let shotDone = false;
  try {
    for (const t of targets) {
      await page.goto(`${BASE}/projects/${t.pid}/compare/${t.cid}`);
      let ok = true;
      let detail = "";
      try {
        await page.locator("[data-testid=tracking-badge]").first().waitFor({ timeout: 60_000 });
        await page.waitForFunction(() => document.querySelectorAll("[data-testid=tracking-badge]").length >= 2, null, { timeout: 30_000 }).catch(() => {});
        const n = await page.locator("[data-testid=tracking-badge]").count();
        const alerts = await page.locator("[role=alert]").allInnerTexts();
        const badges = (await page.locator("[data-testid=tracking-badge]").allInnerTexts()).map((b) => b.replace(/\s+/g, " ")).join(" | ");
        ok = n === 2 && alerts.length === 0;
        detail = `${badges}${alerts.length ? ` ALERTS: ${alerts.join(" / ").slice(0, 160)}` : ""}`;
      } catch (e) {
        ok = false;
        detail = `badges never appeared: ${(await page.locator("body").innerText()).replace(/\s+/g, " ").slice(0, 160)}`;
      }
      if (ok && !shotDone) { await page.waitForTimeout(1500); await shot(page, "saved-comparison"); shotDone = true; }
      check(`Studio opens ${t.cid.slice(0, 8)} (${t.name.slice(0, 30)})`, ok, detail);
    }
    check("browser made no writes (non-GET /api requests)", writes.length === 0, writes.slice(0, 5).join(", "));
    check("no console errors", consoleErrors.length === 0, consoleErrors.slice(0, 3).join(" | "));
    check("no server errors", failed.length === 0, failed.slice(0, 3).join(" | "));
  } finally {
    await browser.close();
  }
}

const phases = {
  setup: phaseSetup,
  persisted: phasePersisted,
  compare: phaseCompare,
  reopen: phaseReopen,
  portrait: phasePortrait,
  "portrait-studio": phasePortraitStudio,
  beat: phaseBeat,
  coach: phaseCoach,
  confirm: phaseConfirm,
  counts: phaseCounts,
  fix: phaseFix,
  "thorough-ui": phaseThoroughUi,
  "reopen-all": phaseReopenAll,
  precision3d: phasePrecision3d,
  "tracker-ui": phaseTrackerUi,
  "reopen-saved": phaseReopenSaved,
};
if (!phases[PHASE]) {
  console.error(`unknown phase ${PHASE}; expected one of ${Object.keys(phases).join(", ")}`);
  process.exit(2);
}
phases[PHASE]()
  .then(() => {
    console.log(`\n${results.length} checks passed (phase ${PHASE}). Screenshots: ${SHOTS}`);
  })
  .catch((e) => {
    console.error(`\nE2E phase ${PHASE} FAILED: ${e.message}`);
    process.exit(1);
  });
