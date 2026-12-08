/**
 * Time-alignment mapping utilities (Comparison Studio).
 *
 * A comparison result samples a monotone mapping between the two timelines on the reference
 * analysis grid (`AlignmentData.ref_times_s -> perf_times_s`, absolute working-video seconds;
 * docs/ANALYSIS_METHODS.md §4):
 *   * f ("movement-matched"): where the performer actually did the same movement (DTW path).
 *   * g ("real time"): `expected_perf_times_s`, where the performer *should* be if on tempo.
 * Between samples the mapping is piecewise-linear. Outside the sampled domain it is clamped to the
 * end values: the alignment says nothing about times that were not analysed, so we never
 * extrapolate it.
 */
import type { AlignmentData } from "@/types/api";
import { lowerIndex } from "./pose";

export interface TimeMapping {
  /** Strictly increasing knot positions (source timeline, seconds). */
  readonly xs: readonly number[];
  /** Non-decreasing knot values (target timeline, seconds). */
  readonly ys: readonly number[];
  readonly domain: readonly [number, number];
  readonly range: readonly [number, number];
  /** f(x): piecewise-linear, clamped to the end values outside the domain. */
  map(x: number): number;
  /** f⁻¹(y): flat stretches of f map to their midpoint; clamped outside the range. */
  invert(y: number): number;
  /** Local slope df/dx (tempo ratio = target seconds per source second), smoothed over ~0.5 s. */
  slope(x: number): number;
  /** Whether x lies inside the sampled domain (± tolerance seconds). */
  contains(x: number, tolerance?: number): boolean;
}

/** Piecewise-linear interpolation with edge clamping. `xs` must be sorted ascending. */
export function interpClamped(xs: readonly number[], ys: readonly number[], x: number): number {
  const n = xs.length;
  if (n === 0) return Number.NaN;
  if (Number.isNaN(x)) return Number.NaN;
  if (x <= xs[0]) return ys[0];
  if (x >= xs[n - 1]) return ys[n - 1];
  const i = lowerIndex(xs, x);
  const x0 = xs[i];
  const x1 = xs[i + 1];
  const a = x1 > x0 ? (x - x0) / (x1 - x0) : 0;
  return ys[i] + (ys[i + 1] - ys[i]) * a;
}

export interface Knots {
  xs: number[];
  ys: number[];
  /** Optional per-knot values carried along (e.g. local tempo), merged the same way. */
  extra: number[] | null;
}

/**
 * Clean raw mapping samples: drop non-finite pairs, sort by x, merge duplicate x (mean of y), and
 * enforce a non-decreasing y (running maximum) so the mapping is monotone even if the samples
 * carry rounding noise.
 */
export function sanitizeKnots(xs: readonly number[], ys: readonly number[], extra?: readonly number[] | null): Knots {
  const n = Math.min(xs.length, ys.length);
  const useExtra = !!extra && extra.length === xs.length && extra.every((v) => Number.isFinite(v));
  const idx: number[] = [];
  for (let i = 0; i < n; i++) if (Number.isFinite(xs[i]) && Number.isFinite(ys[i])) idx.push(i);
  idx.sort((a, b) => xs[a] - xs[b] || a - b);
  const ox: number[] = [];
  const oy: number[] = [];
  const oe: number[] = [];
  let k = 0;
  while (k < idx.length) {
    const x = xs[idx[k]];
    let sy = 0;
    let se = 0;
    let c = 0;
    while (k < idx.length && xs[idx[k]] === x) {
      sy += ys[idx[k]];
      if (useExtra) se += extra![idx[k]];
      c++;
      k++;
    }
    ox.push(x);
    oy.push(sy / c);
    if (useExtra) oe.push(se / c);
  }
  for (let i = 1; i < oy.length; i++) if (oy[i] < oy[i - 1]) oy[i] = oy[i - 1];
  return { xs: ox, ys: oy, extra: useExtra ? oe : null };
}

/** Inverse knots of a non-decreasing mapping: runs of equal y collapse to the mean x. */
function inverseKnots(xs: readonly number[], ys: readonly number[]): { xs: number[]; ys: number[] } {
  const ix: number[] = [];
  const iy: number[] = [];
  let k = 0;
  while (k < ys.length) {
    const y = ys[k];
    let sx = 0;
    let c = 0;
    while (k < ys.length && ys[k] === y) {
      sx += xs[k];
      c++;
      k++;
    }
    ix.push(y);
    iy.push(sx / c);
  }
  return { xs: ix, ys: iy };
}

/** Half-width (s) of the window used to estimate the local slope when none is supplied. */
export const SLOPE_HALF_WINDOW_S = 0.25;

/**
 * Build a TimeMapping from samples. Returns null when fewer than two usable knots remain
 * (no meaningful mapping). `slopes`, when given with one finite value per sample, is used as the
 * local tempo (the backend's `local_tempo_ratio`); otherwise the slope is estimated from the
 * mapping over a ±0.25 s window.
 */
export function createTimeMapping(
  xsIn: readonly number[],
  ysIn: readonly number[],
  slopes?: readonly number[] | null,
): TimeMapping | null {
  const { xs, ys, extra } = sanitizeKnots(xsIn, ysIn, slopes && slopes.every((s) => s > 0) ? slopes : null);
  if (xs.length < 2) return null;
  const inv = inverseKnots(xs, ys);
  const d0 = xs[0];
  const d1 = xs[xs.length - 1];
  const map = (x: number) => interpClamped(xs, ys, x);
  const invert = (y: number) => (inv.xs.length === 1 ? inv.ys[0] : interpClamped(inv.xs, inv.ys, y));
  const slope = (x: number): number => {
    if (extra) return interpClamped(xs, extra, x);
    const h = SLOPE_HALF_WINDOW_S;
    let a = x - h;
    let b = x + h;
    if (a < d0) {
      a = d0;
      b = Math.min(d1, d0 + 2 * h);
    } else if (b > d1) {
      b = d1;
      a = Math.max(d0, d1 - 2 * h);
    }
    if (!(b - a > 1e-9)) return 1;
    return (map(b) - map(a)) / (b - a);
  };
  return {
    xs,
    ys,
    domain: [d0, d1],
    range: [ys[0], ys[ys.length - 1]],
    map,
    invert,
    slope,
    contains: (x: number, tolerance = 0) => x >= d0 - tolerance && x <= d1 + tolerance,
  };
}

export type SyncMode = "matched" | "realtime";

export interface AlignmentMappings {
  /** Movement-matched mapping f (DTW path, smoothed for playback). */
  matched: TimeMapping | null;
  /** Real-time (on-tempo expected) mapping g; null when the result has no expected times. */
  realtime: TimeMapping | null;
}

/** Half-width (s) of the moving average applied to the DTW path before it drives playback. */
export const PLAYBACK_SMOOTH_HALF_WINDOW_S = 0.4;

/**
 * Centred moving average of a sampled mapping with a window that shrinks symmetrically at the ends
 * (so the first and last matches are kept). The DTW path is quantised to the 15 Hz analysis grid
 * and moves in 0.5×/1×/2× steps; following that staircase literally makes the performance video
 * stutter, while its local average is the movement-matched position.
 */
export function smoothMapping(xs: readonly number[], ys: readonly number[], halfWindowS = PLAYBACK_SMOOTH_HALF_WINDOW_S): number[] {
  const n = Math.min(xs.length, ys.length);
  if (n < 3) return ys.slice(0, n);
  const dt = (xs[n - 1] - xs[0]) / (n - 1);
  const h = Math.max(0, Math.round(halfWindowS / (dt > 0 ? dt : 1 / 15)));
  const out: number[] = new Array(n);
  for (let i = 0; i < n; i++) {
    const w = Math.min(h, i, n - 1 - i);
    let sum = 0;
    for (let k = i - w; k <= i + w; k++) sum += ys[k];
    out[i] = sum / (2 * w + 1);
  }
  return out;
}

export function alignmentMappings(alignment: AlignmentData | null | undefined): AlignmentMappings {
  if (!alignment) return { matched: null, realtime: null };
  const ref = alignment.ref_times_s;
  // Playback follows the smoothed path; its slope (tempo) is derived from the same mapping so the
  // follower's playback rate and position never disagree.
  const matched = createTimeMapping(ref, smoothMapping(ref, alignment.perf_times_s));
  const realtime =
    alignment.expected_perf_times_s.length === ref.length ? createTimeMapping(ref, alignment.expected_perf_times_s) : null;
  return { matched, realtime };
}

/**
 * A "time map" for overlays: maps a performance time to the reference time it corresponds to, or
 * null outside the aligned range (with a small tolerance) so nothing misleading is drawn there.
 */
export function inverseTimeMap(mapping: TimeMapping | null, tolerance = 0.05): ((t: number) => number | null) | undefined {
  if (!mapping) return undefined;
  const [r0, r1] = mapping.range;
  return (t: number) => (t < r0 - tolerance || t > r1 + tolerance ? null : mapping.invert(t));
}
