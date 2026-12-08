/**
 * Manual music sync from one beat marked in each clip. Same convention as the backend
 * (TimingSummary.global_offset_s): perf_time = ref_time + offset, so the preview and the saved
 * result can never disagree in sign.
 */
import { createTimeMapping, type TimeMapping } from "@/lib/alignment";

/** Offset (s) from the same beat marked in the reference and in the performance. */
export function offsetFromBeats(refBeatS: number, perfBeatS: number): number {
  return Math.round((perfBeatS - refBeatS) * 1000) / 1000;
}

/** Anchor saved with the comparison: the marked reference beat and where it falls in the take. */
export function anchorFor(offset: number, refBeatS: number): { ref_time_s: number; perf_time_s: number } {
  const ref = Math.max(refBeatS, -offset, 0); // both times must be >= 0
  return { ref_time_s: Math.round(ref * 1000) / 1000, perf_time_s: Math.round((ref + offset) * 1000) / 1000 };
}

/** Non-destructive preview: play the performance on the music clock implied by the offset. */
export function offsetMapping(offset: number, refDurationS: number): TimeMapping {
  const end = Math.max(refDurationS, 1);
  const m = createTimeMapping([0, end], [offset, end + offset]);
  if (!m) throw new Error("invalid offset mapping");
  return m;
}

/** Plain-language reading of an offset for the performer. */
export function describeOffset(offset: number): string {
  const a = Math.abs(offset).toFixed(2);
  if (Math.abs(offset) < 0.0005) return "The same beat is at the same time in both videos.";
  return offset < 0
    ? `The same beat comes ${a} s earlier in your video (your time = reference time − ${a} s).`
    : `The same beat comes ${a} s later in your video (your time = reference time + ${a} s).`;
}
