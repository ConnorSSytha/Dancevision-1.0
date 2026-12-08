import { describe, expect, it } from "vitest";
import type { ComparisonResult, Finding } from "@/types/api";
import { featureCoverage, pickNextStep } from "./coaching";

const times = Array.from({ length: 61 }, (_, i) => i / 15); // 0..4 s at 15 Hz

function finding(over: Partial<Finding> = {}): Finding {
  return {
    id: "f1", kind: "angle", feature: "elbow_flexion_r", region: "right_arm", side: "right", severity: "major",
    ref_start_s: 1, ref_end_s: 3, perf_start_s: 1, perf_end_s: 3, count_label: null,
    measurement: { statistic: "mean", reference_value: 60, performance_value: 108, difference: 48, unit: "deg" },
    confidence: 0.9, reliability: "high", reliability_reasons: [], estimated_depth: false,
    message: "Your right elbow was more bent than the reference (48° on average).", detail: "",
    practice: { ref_start_s: 0.8, ref_end_s: 3.2, playback_rate: 0.5, focus_joints: [], tip: "Straighten your right elbow." },
    joints: ["right_elbow"], suppressed: false, ...over,
  } as Finding;
}

function result(findings: Finding[], valid: boolean[] = times.map(() => true), views = { reference: "frontal", performance: "frontal" }): ComparisonResult {
  return {
    findings,
    series: { times_s: times, reliability: times.map(() => 0.9), region_diff_deg: {}, timing_error_s: [],
      features: { elbow_flexion_r: { label: "Right elbow bend", unit: "deg", region: "right_arm", ref: times.map(() => 60), perf: times.map(() => 108), estimated_depth: false, valid } } },
    summary: { camera_views: views, reliable_fraction: 0.9, pose_match_fraction: 0.4, pose_match_threshold_deg: 20 },
    alignment: { ref_times_s: times },
  } as unknown as ComparisonResult;
}

describe("Try this next", () => {
  it("picks the top well-supported finding and replays its practice interval", () => {
    const s = pickNextStep(result([finding()]));
    expect(s.kind).toBe("finding");
    if (s.kind === "finding") {
      expect(s.finding.id).toBe("f1");
      expect(s.coverage).toBeCloseTo(1);
      expect(s.replay).toEqual({ start: 0.8, end: 3.2, rate: 0.5 });
    }
  });

  it("explains low confidence and still offers the moment", () => {
    const s = pickNextStep(result([finding({ confidence: 0.5, reliability: "medium" })]));
    expect(s.kind).toBe("none");
    if (s.kind === "none") {
      expect(s.reason).toMatch(/confidence is 50%/);
      expect(s.replay.start).toBe(0.8);
    }
  });

  it("explains low coverage of the feature in that moment", () => {
    const valid = times.map((t) => t < 1.5);
    expect(featureCoverage(result([finding()], valid), "elbow_flexion_r", 1, 3)).toBeLessThan(0.6);
    const s = pickNextStep(result([finding()], valid));
    expect(s.kind === "none" && /reliable in both videos for only/.test(s.reason)).toBe(true);
  });

  it("does not coach on angles when the camera views differ", () => {
    const s = pickNextStep(result([finding()], undefined, { reference: "three_quarter", performance: "frontal" }));
    expect(s.kind === "none" && /different angles/.test(s.reason)).toBe(true);
  });

  it("explains when there is no difference at all", () => {
    const s = pickNextStep(result([]));
    expect(s.kind === "none" && /No difference above the coaching thresholds/.test(s.reason) && s.replay.end > s.replay.start).toBe(true);
  });
});
