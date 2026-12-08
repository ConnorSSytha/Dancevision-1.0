/**
 * Pose time-series helpers for overlays.
 *
 * PoseData timestamps are absolute working-video seconds and `frame_indices` are working-video
 * frame numbers (timestamps[k] = frame_indices[k] / fps). The browser shows frame i from i/fps until
 * (i+1)/fps, so an overlay draws the pose of the frame that is on screen — floor(t·fps), the same
 * rule as the backend's `frame_index_at` — and never blends in the next frame. Frames inside a
 * tracking gap (lost / ambiguous / not processed) have no pose: nothing is drawn for them.
 * Only when an analysis was sub-sampled (e.g. 30 fps analysis of a 60 fps video) does a displayed
 * frame fall between two analysed frames; then the pose is interpolated between them if both are
 * tracked, and hidden otherwise.
 */
import type { PoseData } from "@/types/api";

export type Vec2 = [number, number];
export type Vec3 = [number, number, number];
export type FrameStatus = "tracked" | "low_confidence" | "lost" | "ambiguous" | "not_processed" | "outside";

/** Tolerance in frames: browsers report frame media times rounded to whole microseconds. */
const FRAME_EPS = 1e-3;

/** Index of the last element <= t (or -1). Binary search over an ascending array. */
export function lowerIndex(ts: readonly number[], t: number): number {
  let lo = 0;
  let hi = ts.length - 1;
  if (hi < 0 || t < ts[0]) return -1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (ts[mid] <= t) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

/** Nearest sample index to t, or -1 if t is farther than maxGap seconds from any sample. */
export function nearestIndex(ts: readonly number[], t: number, maxGap = Infinity): number {
  if (!ts.length) return -1;
  const i = lowerIndex(ts, t);
  let best = -1;
  let bestD = Infinity;
  for (const j of [i, i + 1]) {
    if (j < 0 || j >= ts.length) continue;
    const d = Math.abs(ts[j] - t);
    if (d < bestD) {
      bestD = d;
      best = j;
    }
  }
  return bestD <= maxGap ? best : -1;
}

/** Working-video frame on screen at time t (frame i is displayed from i/fps). */
export function displayedFrame(t: number, fps: number): number {
  return Math.max(0, Math.floor(t * fps + FRAME_EPS));
}

/** Frame rate of the video a pose series was computed on, from its frame indices and timestamps. */
export function seriesFps(data: Pick<PoseData, "timestamps" | "frame_indices">): number | null {
  const ts = data.timestamps;
  const fi = data.frame_indices ?? [];
  const n = Math.min(ts.length, fi.length);
  if (n >= 2 && fi[n - 1] > fi[0] && ts[n - 1] > ts[0]) return (fi[n - 1] - fi[0]) / (ts[n - 1] - ts[0]);
  if (n >= 1 && fi[0] > 0 && ts[0] > 0) return fi[0] / ts[0];
  return null;
}

export interface PoseSample<V> {
  points: (V | null)[];
  conf: number[];
  /** Index (into the series) of the analysed frame nearest to the displayed frame. */
  index: number;
  /** A pose exists for the displayed frame (false inside tracking gaps). */
  detected: boolean;
  status: FrameStatus;
  /** True when the displayed frame itself was analysed (false = interpolated, sub-sampled analysis). */
  exact: boolean;
}

const STATUS_RANK: Record<FrameStatus, number> = {
  tracked: 0,
  low_confidence: 1,
  not_processed: 2,
  lost: 3,
  ambiguous: 3,
  outside: 4,
};
const KNOWN = new Set<string>(["tracked", "low_confidence", "lost", "ambiguous", "not_processed"]);

function statusAtIndex(status: readonly string[] | null | undefined, detected: readonly boolean[], k: number): FrameStatus {
  const s = status?.[k];
  if (s && KNOWN.has(s)) return s as FrameStatus;
  return detected[k] ? "tracked" : "lost";
}

const worse = (a: FrameStatus, b: FrameStatus): FrameStatus => (STATUS_RANK[a] >= STATUS_RANK[b] ? a : b);
const hasPose = (s: FrameStatus) => s === "tracked" || s === "low_confidence";

export type FrameLocation = { exact: true; k: number } | { exact: false; i: number; j: number; a: number };

/** Where a displayed frame sits in an ascending list of analysed frame indices (null = outside). */
export function locateFrame(frameIndices: readonly number[], frame: number): FrameLocation | null {
  const n = frameIndices.length;
  if (!n || frame < frameIndices[0] || frame > frameIndices[n - 1]) return null;
  const i = lowerIndex(frameIndices, frame);
  if (frameIndices[i] === frame) return { exact: true, k: i };
  const j = i + 1;
  return { exact: false, i, j, a: (frame - frameIndices[i]) / (frameIndices[j] - frameIndices[i]) };
}

/** Pose of one displayed frame. Never invents joints: missing stays null, gaps have no pose. */
export function sampleFrame<V extends Vec2 | Vec3>(
  frameIndices: readonly number[],
  frames: readonly (readonly (readonly number[] | null)[])[],
  confs: readonly (readonly number[])[],
  detected: readonly boolean[],
  status: readonly string[] | null | undefined,
  frame: number,
): PoseSample<V> | null {
  const loc = locateFrame(frameIndices, frame);
  if (!loc) return null;
  const empty = (k: number, st: FrameStatus, exact: boolean): PoseSample<V> => ({
    points: frames[k].map(() => null),
    conf: confs[k].map(() => 0),
    index: k,
    detected: false,
    status: st,
    exact,
  });
  if (loc.exact) {
    const k = loc.k;
    const st = statusAtIndex(status, detected, k);
    if (!detected[k] || !hasPose(st)) return empty(k, st, true);
    return { points: frames[k].map((p) => (p ? ([...p] as V) : null)), conf: [...confs[k]], index: k, detected: true, status: st, exact: true };
  }
  const { i, j, a } = loc;
  const st = worse(statusAtIndex(status, detected, i), statusAtIndex(status, detected, j));
  const near = a < 0.5 ? i : j;
  if (!detected[i] || !detected[j] || !hasPose(st)) return empty(near, st, false);
  const points = frames[i].map((p, n) => {
    const q = frames[j][n];
    return p && q ? (p.map((v, d) => v + (q[d] - v) * a) as V) : null;
  });
  const conf = confs[i].map((c, n) => (points[n] ? Math.min(c, confs[j][n]) : 0));
  return { points, conf, index: near, detected: true, status: st, exact: false };
}

const fpsOf = (data: PoseData) => seriesFps(data) ?? 30;

/** 2D pose of the frame on screen at time t (null outside the analysed range). */
export function pose2DAt(data: PoseData, t: number): PoseSample<Vec2> | null {
  return sampleFrame<Vec2>(data.frame_indices, data.kp2d, data.conf2d, data.detected, data.frame_status, displayedFrame(t, fpsOf(data)));
}

/** Estimated 3D pose of the frame on screen at time t (null outside the range or without 3D). */
export function pose3DAt(data: PoseData, t: number): PoseSample<Vec3> | null {
  if (!data.kp3d || !data.conf3d) return null;
  return sampleFrame<Vec3>(data.frame_indices, data.kp3d, data.conf3d, data.detected, data.frame_status, displayedFrame(t, fpsOf(data)));
}

/** Tracking status of the frame on screen at time t ("outside" beyond the analysed range). */
export function poseStatusAt(data: PoseData | undefined, t: number): FrameStatus {
  if (!data || !data.timestamps.length) return "outside";
  const loc = locateFrame(data.frame_indices, displayedFrame(t, fpsOf(data)));
  if (!loc) return "outside";
  if (loc.exact) return statusAtIndex(data.frame_status, data.detected, loc.k);
  return worse(statusAtIndex(data.frame_status, data.detected, loc.i), statusAtIndex(data.frame_status, data.detected, loc.j));
}

/** "left_wrist" <-> "right_wrist" (names without a side are unchanged). */
export function swapSide(joint: string): string {
  if (joint.startsWith("left_")) return `right_${joint.slice(5)}`;
  if (joint.startsWith("right_")) return `left_${joint.slice(6)}`;
  return joint;
}

/** Trajectory of one joint over [t0, t1] (3D), skipping missing samples. */
export function jointTrajectory3D(data: PoseData, joint: number, t0: number, t1: number): Vec3[] {
  if (!data.kp3d) return [];
  const out: Vec3[] = [];
  for (let k = 0; k < data.timestamps.length; k++) {
    const t = data.timestamps[k];
    if (t < t0 || t > t1) continue;
    const p = data.kp3d[k][joint];
    if (p) out.push([p[0], p[1], p[2]]);
  }
  return out;
}

/** Gaps up to this long may be bridged by a dashed playback estimate. */
export const MAX_ESTIMATE_GAP_S = 0.25;
const TORSO_JOINTS = ["left_shoulder", "right_shoulder", "left_hip", "right_hip"];

export interface GapEstimate {
  points: (Vec2 | null)[];
  /** Frame indices of the reliable poses on either side. */
  from: number;
  to: number;
}

/**
 * Playback-only estimate for a very short gap (the dancer lost for at most `maxGapS`), bounded by
 * reliable poses of the same dancer on both sides (the torso continues: its centre moved less than
 * half a torso length). Only joints reliable on both sides are interpolated. Never stored, scored or
 * used for feedback; gaps where another person overlapped ("ambiguous") are never estimated.
 */
export function gapEstimateAt(data: PoseData, t: number, maxGapS = MAX_ESTIMATE_GAP_S): GapEstimate | null {
  const fps = fpsOf(data);
  const f = displayedFrame(t, fps);
  const loc = locateFrame(data.frame_indices, f);
  if (!loc || !loc.exact) return null;
  const at = (k: number) => statusAtIndex(data.frame_status, data.detected, k);
  const s0 = at(loc.k);
  if (s0 !== "lost" && s0 !== "not_processed") return null;
  const n = data.frame_indices.length;
  let p = loc.k - 1;
  while (p >= 0 && !hasPose(at(p))) {
    if (at(p) === "ambiguous") return null;
    p--;
  }
  let q = loc.k + 1;
  while (q < n && !hasPose(at(q))) {
    if (at(q) === "ambiguous") return null;
    q++;
  }
  if (p < 0 || q >= n) return null;
  if ((data.frame_indices[q] - data.frame_indices[p]) / fps > maxGapS + 1.5 / fps) return null;
  const idx = TORSO_JOINTS.map((name) => data.joint_names.indexOf(name));
  const torso = (k: number): { c: Vec2; len: number } | null => {
    const pts = idx.map((j) => (j >= 0 && (data.conf2d[k]?.[j] ?? 0) >= 0.5 ? data.kp2d[k][j] : null));
    if (pts.some((v) => !v)) return null;
    const [ls, rs, lh, rh] = pts as Vec2[];
    const c: Vec2 = [(ls[0] + rs[0] + lh[0] + rh[0]) / 4, (ls[1] + rs[1] + lh[1] + rh[1]) / 4];
    const len = Math.hypot((ls[0] + rs[0]) / 2 - (lh[0] + rh[0]) / 2, (ls[1] + rs[1]) / 2 - (lh[1] + rh[1]) / 2);
    return { c, len };
  };
  const a = torso(p);
  const b = torso(q);
  if (!a || !b || Math.hypot(a.c[0] - b.c[0], a.c[1] - b.c[1]) > 0.5 * a.len) return null;
  const w = (f - data.frame_indices[p]) / Math.max(1, data.frame_indices[q] - data.frame_indices[p]);
  const points = data.kp2d[p].map((u, j) => {
    const v = data.kp2d[q][j];
    if (!u || !v || (data.conf2d[p]?.[j] ?? 0) < 0.5 || (data.conf2d[q]?.[j] ?? 0) < 0.5) return null;
    return [u[0] + w * (v[0] - u[0]), u[1] + w * (v[1] - u[1])] as Vec2;
  });
  return { points, from: data.frame_indices[p], to: data.frame_indices[q] };
}
