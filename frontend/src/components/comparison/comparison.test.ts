import { describe, expect, it } from "vitest";
import { createTimeMapping, smoothMapping } from "@/lib/alignment";
import { followerRate, SEEK_DRIFT_S } from "./useSyncedFollower";
import type { Finding, PoseData } from "@/types/api";
import { filterFindings } from "./FindingsPanel";
import { poseStatusAt } from "./GapBadge";
import { assignLanes, spans } from "./Timeline";

describe("alignment mapping", () => {
  it("maps, inverts and clamps a monotone mapping", () => {
    const m = createTimeMapping([0, 1, 2, 3], [0.5, 1.5, 2.0, 3.5])!;
    expect(m.map(0.5)).toBeCloseTo(1.0);
    expect(m.map(-1)).toBe(0.5); // clamped, never extrapolated
    expect(m.map(10)).toBe(3.5);
    expect(m.invert(1.75)).toBeCloseTo(1.5);
    expect(m.contains(3.05, 0.1)).toBe(true);
    expect(m.contains(3.5)).toBe(false);
  });
});

describe("playback sync", () => {
  it("smooths the DTW staircase but keeps the first and last match", () => {
    // 15 Hz path at true tempo 1 with alternating 0.5x / 2x steps (+-67 ms staircase noise)
    const xs = Array.from({ length: 61 }, (_, i) => i / 15);
    const ys = xs.map((x, i) => x + (i % 2 === 0 ? 0 : 1 / 15));
    const sm = smoothMapping(xs, ys);
    expect(sm[0]).toBe(ys[0]);
    expect(sm[60]).toBe(ys[60]);
    const interior = sm.slice(8, -8).map((y, k) => Math.abs(y - (xs[k + 8] + 1 / 30)));
    expect(Math.max(...interior)).toBeLessThan(0.01);
  });

  it("follows the chosen speed and corrects drift smoothly", () => {
    expect(followerRate(1, 1, 0)).toBeCloseTo(1);
    expect(followerRate(0.25, 1, 0)).toBeCloseTo(0.25); // slow practice stays slow
    expect(followerRate(0.25, 1, 0.05)).toBeGreaterThanOrEqual(0.125);
    expect(followerRate(1, 1, 0.1)).toBeCloseTo(0.8); // ahead by 100 ms -> slow down
    expect(followerRate(1, 1, -0.1)).toBeCloseTo(1.2);
    expect(followerRate(1, 1, 5)).toBeCloseTo(0.5); // clamped relative to the target rate
    expect(SEEK_DRIFT_S).toBeGreaterThan(0.1);
  });
});

describe("timeline helpers", () => {
  it("finds contiguous gap spans", () => {
    const t = [0, 0.1, 0.2, 0.3, 0.4, 0.5];
    const bad = [false, true, true, false, true, true];
    expect(spans(t, (i) => bad[i])).toEqual([
      [0.1, 0.3],
      [0.4, 0.6],
    ]);
  });
});

describe("finding lanes", () => {
  it("stacks overlapping findings and reuses free lanes", () => {
    const f = (a: number, b: number) => ({ ref_start_s: a, ref_end_s: b });
    expect(assignLanes([f(0, 2), f(1, 3), f(2.5, 4), f(5, 6)])).toEqual([0, 1, 0, 0]);
  });
});

describe("pose status at time", () => {
  const data = {
    timestamps: [1.0, 1.1, 1.2, 1.3],
    frame_indices: [10, 11, 12, 13],
    detected: [true, false, false, true],
    frame_status: ["tracked", "lost", "ambiguous", "tracked"],
  } as unknown as PoseData;
  it("reports the status of the frame on screen, gaps and out-of-range times", () => {
    expect(poseStatusAt(data, 1.05)).toBe("tracked");
    expect(poseStatusAt(data, 1.0999999)).toBe("lost"); // frame 11's media time, rounded down
    expect(poseStatusAt(data, 1.12)).toBe("lost");
    expect(poseStatusAt(data, 1.22)).toBe("ambiguous");
    expect(poseStatusAt(data, 1.3)).toBe("tracked");
    expect(poseStatusAt(data, 0.5)).toBe("outside");
    expect(poseStatusAt(data, 2.0)).toBe("outside");
  });
});

describe("findings filter", () => {
  const f = (id: string, region: string, suppressed: boolean, t: number) =>
    ({ id, region, suppressed, ref_start_s: t }) as unknown as Finding;
  it("hides suppressed findings unless asked and filters by region", () => {
    const all = [f("a", "left_arm", false, 3), f("b", "right_arm", true, 1), f("c", "torso", false, 2)];
    expect(filterFindings(all, new Set(), false).map((x) => x.id)).toEqual(["c", "a"]);
    expect(filterFindings(all, new Set(), true).map((x) => x.id)).toEqual(["b", "c", "a"]);
    expect(filterFindings(all, new Set(["left_arm"]), true).map((x) => x.id)).toEqual(["a"]);
  });
});
