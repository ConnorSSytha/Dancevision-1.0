/**
 * Trim / time-range helpers for the working-video timeline (absolute seconds).
 *
 * Validation mirrors the backend contract of `PATCH /api/videos/{id}`:
 * `0 <= start < end <= duration` and `end - start >= 0.5 s`.
 */
import type { Video, VideoUpdate } from "@/types/api";

export const MIN_TRIM_LENGTH_S = 0.5;
/** Tolerance for float comparisons (well below one frame at 240 fps). */
const EPS = 1e-6;

export interface TimeRangeS {
  start: number;
  end: number;
}

/** Duration of one frame (falls back to 30 fps when the rate is unknown). */
export function frameDuration(fps: number | null | undefined): number {
  return 1 / (fps && fps > 0 ? fps : 30);
}

/** Frame index displayed at time t (frame i is shown on [i/fps, (i+1)/fps)). */
export function frameIndexAt(t: number, fps: number | null | undefined): number {
  const rate = fps && fps > 0 ? fps : 30;
  return Math.max(0, Math.floor(t * rate + 1e-6));
}

/** Snap a time to the nearest frame boundary and clamp it to [0, duration]. */
export function snapToFrame(t: number, fps: number | null | undefined, duration?: number | null): number {
  let v = Number.isFinite(t) ? t : 0;
  if (fps && fps > 0) v = Math.round(v * fps) / fps;
  v = Math.max(0, v);
  if (duration !== null && duration !== undefined && Number.isFinite(duration)) v = Math.min(duration, v);
  return v;
}

/**
 * Validate a trim range exactly like the backend does. Returns a user-facing message, or null
 * when the range is acceptable.
 */
export function validateTrim(start: number, end: number, duration: number | null | undefined): string | null {
  if (!Number.isFinite(start) || !Number.isFinite(end)) return "Enter the start and end times in seconds.";
  if (start < -EPS) return "Start must be 0 s or later.";
  if (end <= start + EPS) return "End must be after the start.";
  if (duration !== null && duration !== undefined && Number.isFinite(duration) && end > duration + EPS) {
    return `End must be within the video (at most ${duration.toFixed(2)} s).`;
  }
  if (end - start < MIN_TRIM_LENGTH_S - EPS) return `The trimmed range must be at least ${MIN_TRIM_LENGTH_S} s long.`;
  return null;
}

/** Effective analysis range of a video: its trim, or the whole video. */
export function effectiveRange(video: Pick<Video, "trim_start_s" | "trim_end_s" | "duration_s">): TimeRangeS {
  const duration = video.duration_s ?? 0;
  return {
    start: video.trim_start_s ?? 0,
    end: video.trim_end_s ?? duration,
  };
}

/** True when [start, end] covers the whole video (within half a frame). */
export function isFullRange(start: number, end: number, duration: number, fps?: number | null): boolean {
  const tol = frameDuration(fps) / 2;
  return start <= tol && Math.abs(end - duration) <= tol;
}

export function hasTrim(video: Pick<Video, "trim_start_s" | "trim_end_s">): boolean {
  return video.trim_start_s !== null || video.trim_end_s !== null;
}

/** Microsecond precision: never moves a frame-snapped time across a frame boundary (rounding
 * k/fps to the millisecond could, e.g. 15/29.97 = 0.5005 -> 0.501 -> first frame 16). */
const round6 = (v: number) => Math.round(v * 1e6) / 1e6;

/**
 * PATCH body for saving a trim. A range that covers the whole video clears the trim instead.
 * Values are kept at microsecond precision without ever exceeding the duration.
 */
export function trimUpdate(start: number, end: number, duration: number, fps?: number | null): VideoUpdate {
  if (isFullRange(start, end, duration, fps)) {
    return { clear_trim: true, clear_dancer_selection: false };
  }
  const s = Math.max(0, round6(start));
  const e = Math.min(duration, round6(end));
  return { trim_start_s: s, trim_end_s: e, clear_trim: false, clear_dancer_selection: false };
}

/**
 * Move one handle of a range while keeping the minimum length and the [min, max] bounds.
 * The other handle never moves.
 */
export function moveHandle(
  range: TimeRangeS,
  which: "start" | "end",
  value: number,
  bounds: TimeRangeS,
  minLength = MIN_TRIM_LENGTH_S,
): TimeRangeS {
  if (which === "start") {
    const hi = Math.max(bounds.start, range.end - minLength);
    return { start: Math.min(hi, Math.max(bounds.start, value)), end: range.end };
  }
  const lo = Math.min(bounds.end, range.start + minLength);
  return { start: range.start, end: Math.max(lo, Math.min(bounds.end, value)) };
}

/** Clamp a sub-range (e.g. a practice section) into bounds, keeping at least `minLength`. */
export function clampRange(range: TimeRangeS, bounds: TimeRangeS, minLength = MIN_TRIM_LENGTH_S): TimeRangeS {
  const len = Math.max(minLength, Math.min(range.end - range.start, bounds.end - bounds.start));
  let start = Math.max(bounds.start, Math.min(range.start, bounds.end - minLength));
  let end = Math.min(bounds.end, Math.max(range.end, start + minLength));
  if (end - start < minLength) {
    start = Math.max(bounds.start, end - len);
    end = Math.min(bounds.end, start + len);
  }
  return { start, end };
}
