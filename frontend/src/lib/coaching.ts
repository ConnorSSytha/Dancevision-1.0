/**
 * "Try this next": one well-supported difference from the comparison's ranked findings, or an
 * explanation of why none qualifies (with a moment to replay anyway). Local: uses only the saved
 * result (findings, per-feature validity, camera views).
 */
import type { ComparisonResult, Finding } from "@/types/api";

/** A finding must be at least this confident (the engine's "high" reliability). */
export const MIN_CONFIDENCE = 0.7;
/** ... and its feature must be reliable in both videos on this share of the moment's samples. */
export const MIN_COVERAGE = 0.6;

export interface ReplayMoment {
  start: number;
  end: number;
  rate: number;
}

export type NextStep =
  | { kind: "finding"; finding: Finding; coverage: number; replay: ReplayMoment }
  | { kind: "none"; reason: string; replay: ReplayMoment; candidate: Finding | null };

/** Share of the series samples in [start, end] where `feature` is reliable in both videos. */
export function featureCoverage(result: ComparisonResult, feature: string, start: number, end: number): number {
  const fp = result.series.features[feature];
  if (!fp) return 0;
  const t = result.series.times_s;
  let n = 0;
  let ok = 0;
  for (let i = 0; i < t.length; i++) {
    if (t[i] < start - 1e-6 || t[i] > end + 1e-6) continue;
    n++;
    const valid = fp.valid ? fp.valid[i] : fp.ref[i] !== null && fp.perf[i] !== null && (result.series.reliability[i] ?? 0) >= 0.5;
    if (valid) ok++;
  }
  return n ? ok / n : 0;
}

/** Different estimated camera angles make 2D angle differences unreliable. */
export function viewMismatch(result: ComparisonResult): string | null {
  const v = result.summary.camera_views ?? {};
  const a = v.reference;
  const b = v.performance;
  if (!a || !b || a === "unknown" || b === "unknown" || a === b) return null;
  return `the videos look filmed from different angles (${a.replace("_", "-")} vs ${b.replace("_", "-")}), so 2D angles are not comparable enough to coach on`;
}

const moment = (f: Finding): ReplayMoment => ({ start: f.practice.ref_start_s, end: f.practice.ref_end_s, rate: f.practice.playback_rate });

export function pickNextStep(result: ComparisonResult): NextStep {
  const view = viewMismatch(result);
  const candidates = result.findings.filter((f) => f.kind !== "timing"); // ranked by the engine
  for (const f of candidates) {
    if (f.suppressed || f.confidence < MIN_CONFIDENCE) continue;
    const coverage = featureCoverage(result, f.feature, f.ref_start_s, f.ref_end_s);
    if (coverage < MIN_COVERAGE || view) continue;
    return { kind: "finding", finding: f, coverage, replay: moment(f) };
  }
  const top = candidates[0] ?? null;
  const times = result.alignment.ref_times_s;
  const fallback: ReplayMoment = top
    ? moment(top)
    : { start: times[0] ?? 0, end: Math.min(times.at(-1) ?? 0, (times[0] ?? 0) + 3), rate: 0.75 };
  let reason: string;
  if (!top) {
    reason =
      result.summary.reliable_fraction < 0.5
        ? `No difference could be measured with confidence: only ${Math.round(result.summary.reliable_fraction * 100)}% of the matched movement had a reliable pose in both videos.`
        : `No difference above the coaching thresholds was found — your limbs were within ${result.summary.pose_match_threshold_deg}° of the reference in ${Math.round((result.summary.pose_match_fraction ?? 0) * 100)}% of the compared frames.`;
  } else if (view) {
    reason = `The largest difference (${top.message.replace(/\.$/, "")}) is not used because ${view}.`;
  } else if (top.suppressed || top.confidence < MIN_CONFIDENCE) {
    reason = `The largest difference (${top.message.replace(/\.$/, "")}) is not well supported: its confidence is ${Math.round(top.confidence * 100)}% (needs ${Math.round(MIN_CONFIDENCE * 100)}%)${top.reliability_reasons[0] ? ` — ${top.reliability_reasons[0]}` : ""}.`;
  } else {
    const c = featureCoverage(result, top.feature, top.ref_start_s, top.ref_end_s);
    reason = `The largest difference (${top.message.replace(/\.$/, "")}) is not well supported: the pose was reliable in both videos for only ${Math.round(c * 100)}% of that moment (needs ${Math.round(MIN_COVERAGE * 100)}%).`;
  }
  return { kind: "none", reason, replay: fallback, candidate: top };
}
