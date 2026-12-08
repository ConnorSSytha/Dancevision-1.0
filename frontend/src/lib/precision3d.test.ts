import { describe, expect, it } from "vitest";
import { formatAmount, metricCell, metricJoints, project, sampleIndexAt } from "./precision3d";
import type { Metric3D } from "@/types/api";

const metric = (over: Partial<Metric3D>): Metric3D => ({
  key: "knee_bend_left",
  label: "Left knee bend",
  unit: "deg",
  kind: "plane",
  reliability: "numeric",
  why: "enough coverage",
  coverage: 0.9,
  noise: 1,
  uncertainty: 3,
  mean_diff: -8,
  mean_abs_diff: 9.4,
  ...over,
});

describe("Precision 3D helpers", () => {
  it("finds the replay sample nearest to the playhead", () => {
    const t = [0, 0.1, 0.2, 0.3];
    expect(sampleIndexAt(t, -1)).toBe(0);
    expect(sampleIndexAt(t, 0.14)).toBe(1);
    expect(sampleIndexAt(t, 0.16)).toBe(2);
    expect(sampleIndexAt(t, 9)).toBe(3);
    expect(sampleIndexAt([], 1)).toBe(-1);
  });

  it("turns the virtual camera around the dancer", () => {
    // Front view: image axes unchanged.
    expect(project([0.2, 0.5, 0.1], 0, 0).map((v) => +v.toFixed(6))).toEqual([0.2, 0.5, 0.1]);
    // From the dancer's left side (azimuth 90): their front (+Z) appears on the screen's left and their
    // left side (+X) comes toward the camera.
    const front = project([0, 0, 1], 90, 0);
    const left = project([1, 0, 0], 90, 0);
    expect(front[0]).toBeCloseTo(-1);
    expect(left[2]).toBeCloseTo(1);
    // Looking down: a point nearer the camera appears lower.
    expect(project([0, 0, 1], 0, 30)[1]).toBeLessThan(0);
  });

  it("highlights the joints of the corrected body part", () => {
    expect(metricJoints("reach_forward_right")).toEqual(["right_shoulder", "right_elbow", "right_wrist"]);
    expect(metricJoints("landing_depth")).toContain("left_knee");
    expect(metricJoints("torso_turn")).toEqual(["left_shoulder", "right_shoulder"]);
  });

  it("shows numbers only for numeric metrics", () => {
    expect(metricCell(metric({})).text).toBe("9° avg");
    expect(metricCell(metric({ reliability: "direction" })).text).toBe("direction only");
    expect(metricCell(metric({ reliability: "hidden", why: "flip test disagrees" })).text).toBe("not shown");
    expect(metricCell(metric({ reliability: "hidden" })).title).toContain("Flip test");
    expect(formatAmount(-0.08, "leg")).toBe("8% leg length");
    expect(formatAmount(0.234, "arm")).toBe("0.23 arm lengths");
  });
});
