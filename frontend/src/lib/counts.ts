/**
 * 8-count sections from beat positions (reference time). With suggested audio beats each section
 * spans the next eight detected beats (so sections follow tempo changes); with a manual spacing (a
 * second beat marked after Count 1) the beats are evenly spaced from Count 1.
 */
export const DEFAULT_BEAT_S = 0.5; // 120 BPM until the spacing is known

export interface CountsInput {
  count1_s: number | null;
  spacing_marker_s: number | null;
  /** Beats from Count 1 to the second marker, fixed when the marker is placed (re-inferred if null). */
  spacing_beats?: number | null;
  beat_source: "audio" | "manual";
}

export interface CountSection {
  index: number; // 0-based: 8-count 1 is index 0
  start: number;
  end: number;
  beats: number[]; // the eight beat times (count 1..8)
}

export function medianInterval(beats: readonly number[] | null | undefined): number | null {
  if (!beats || beats.length < 3) return null;
  const d = beats.slice(1).map((b, i) => b - beats[i]).sort((a, b) => a - b);
  return d[Math.floor(d.length / 2)];
}

/** Beat spacing from Count 1 and a later beat: the number of beats in between is inferred from the
 *  approximate spacing, so the marker can be placed on any later beat. */
export function beatsBetween(count1: number, marker: number, approx: number): number {
  return Math.max(1, Math.round((marker - count1) / Math.max(0.05, approx)));
}

export function spacingFromMarker(count1: number, marker: number, approx: number): number {
  return (marker - count1) / beatsBetween(count1, marker, approx);
}

export function nearestIndex(beats: readonly number[], t: number): number {
  let best = 0;
  for (let i = 1; i < beats.length; i++) if (Math.abs(beats[i] - t) < Math.abs(beats[best] - t)) best = i;
  return best;
}

export interface BeatGrid {
  count1: number | null;
  beats: number[];
  period: number;
  source: "audio" | "manual" | "default";
}

export function beatGrid(p: CountsInput, audio: readonly number[] | null, from: number, to: number): BeatGrid {
  const approx = medianInterval(audio) ?? DEFAULT_BEAT_S;
  const useAudio = p.beat_source === "audio" && !!audio && audio.length >= 4;
  let count1 = p.count1_s;
  if (count1 === null) count1 = useAudio ? (audio!.find((b) => b >= from - 1e-6) ?? null) : null;
  if (count1 === null) return { count1: null, beats: [], period: approx, source: useAudio ? "audio" : "default" };
  if (useAudio) {
    const i = nearestIndex(audio!, count1);
    const beats = audio!.slice(i).filter((b) => b <= to + 1e-6);
    let last = beats.at(-1) ?? audio![i];
    while (last + approx <= to + 1e-6) beats.push((last += approx)); // past the last detected beat
    return { count1: audio![i], beats, period: approx, source: "audio" };
  }
  const m = p.spacing_marker_s;
  const period =
    m !== null && m > count1 ? (p.spacing_beats ? (m - count1) / p.spacing_beats : spacingFromMarker(count1, m, approx)) : approx;
  const beats: number[] = [];
  for (let k = 0; count1 + k * period <= to + 1e-6; k++) beats.push(count1 + k * period);
  return { count1, beats, period, source: p.spacing_marker_s !== null ? "manual" : "default" };
}

export function countSections(grid: BeatGrid, to: number): CountSection[] {
  const out: CountSection[] = [];
  const b = grid.beats;
  for (let i = 0; 8 * i < b.length; i++) {
    const beats = b.slice(8 * i, 8 * i + 8);
    while (beats.length < 8) beats.push((beats.at(-1) ?? 0) + grid.period);
    const start = beats[0];
    if (start >= to - 1e-6) break;
    const end = Math.min(to, b[8 * i + 8] ?? beats[7] + grid.period);
    out.push({ index: i, start, end, beats });
  }
  return out;
}

export function sectionAt(sections: readonly CountSection[], t: number): CountSection | null {
  return sections.find((s) => t >= s.start - 1e-6 && t < s.end - 1e-6) ?? null;
}
