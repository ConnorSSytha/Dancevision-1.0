/**
 * Precision 3D helpers: replay sampling, a small orthographic virtual camera, and how metrics are
 * shown (numbers only for metrics the backend marked "numeric" for these views and this coverage).
 */
import type { Metric3D } from "@/types/api";

export type Vec3 = readonly [number, number, number];

/** Index of the replay sample nearest to reference time t (times ascending). */
export function sampleIndexAt(times: readonly number[], t: number): number {
  if (!times.length) return -1;
  let lo = 0;
  let hi = times.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (times[mid] <= t) lo = mid;
    else hi = mid;
  }
  return Math.abs(times[hi] - t) < Math.abs(times[lo] - t) ? hi : lo;
}

/**
 * Orthographic virtual camera. Input: Y up, Z toward the default camera (dancer facing it), X to the
 * image right. Azimuth turns the camera around the dancer (90 = looking from the dancer's left side,
 * i.e. image right), elevation raises it (positive = looking down). Returns screen x (right), y (up)
 * and depth (larger = closer to the camera).
 */
export function project(p: Vec3, azimuthDeg: number, elevationDeg: number): Vec3 {
  const a = (azimuthDeg * Math.PI) / 180;
  const e = (elevationDeg * Math.PI) / 180;
  const x1 = p[0] * Math.cos(a) - p[2] * Math.sin(a);
  const z1 = p[0] * Math.sin(a) + p[2] * Math.cos(a);
  const y2 = p[1] * Math.cos(e) - z1 * Math.sin(e);
  const z2 = p[1] * Math.sin(e) + z1 * Math.cos(e);
  return [x1, y2, z2];
}

/** Joints that carry a metric (highlighted in the replay). Sides are those of the compared skeletons. */
export function metricJoints(key: string): string[] {
  const side = key.endsWith("_left") ? "left" : key.endsWith("_right") ? "right" : null;
  if (key.startsWith("knee_bend") && side) return [`${side}_hip`, `${side}_knee`, `${side}_ankle`];
  if ((key.startsWith("elbow_ext") || key.startsWith("reach_forward")) && side) return [`${side}_shoulder`, `${side}_elbow`, `${side}_wrist`];
  if (key.startsWith("lean")) return ["left_shoulder", "right_shoulder", "left_hip", "right_hip"];
  if (key === "landing_depth") return ["left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"];
  if (key === "step_depth") return ["left_knee", "right_knee", "left_ankle", "right_ankle"];
  if (key === "torso_turn") return ["left_shoulder", "right_shoulder"];
  if (key === "pelvis_turn") return ["left_hip", "right_hip"];
  return [];
}

/** A difference in the metric's unit, as shown to the dancer. */
export function formatAmount(v: number, unit: string): string {
  const a = Math.abs(v);
  if (unit === "deg") return `${a.toFixed(0)}°`;
  if (unit === "leg") return `${(a * 100).toFixed(0)}% leg length`;
  if (unit === "arm") return `${a.toFixed(2)} arm lengths`;
  return a.toFixed(2);
}

/** What the metric table may show: a number only for "numeric" metrics. */
export function metricCell(m: Metric3D): { text: string; title: string } {
  const unc =
    m.uncertainty !== null && m.uncertainty !== undefined
      ? ` Flip test (model on the original vs the mirrored image): ${formatAmount(m.uncertainty, m.unit)} median disagreement.`
      : "";
  if (m.reliability === "hidden") return { text: "not shown", title: `${m.why}.${unc}` };
  if (m.reliability === "direction" || m.mean_abs_diff === null || m.mean_abs_diff === undefined)
    return { text: "direction only", title: `${m.why}.${unc}` };
  return {
    text: `${formatAmount(m.mean_abs_diff, m.unit)} avg`,
    title: `${m.why}. Mean |yours − reference| over the compared moments (estimated).${unc}`,
  };
}

export const VIEW_PRESETS: { label: string; azimuth: number; elevation: number }[] = [
  { label: "Front", azimuth: 0, elevation: 8 },
  { label: "¾", azimuth: 40, elevation: 12 },
  { label: "Side", azimuth: 90, elevation: 5 },
  { label: "Top", azimuth: 0, elevation: 75 },
];
