import { describe, expect, it } from "vitest";
import type { PoseData } from "@/types/api";
import { displayedFrame, gapEstimateAt, lowerIndex, nearestIndex, sampleFrame, seriesFps, type Vec2 } from "./pose";
import { decodeRle, encodeRle } from "./rle";

describe("pose sampling follows the displayed frame", () => {
  // 10 fps series, frames 10..13 analysed (timestamps = frame / fps).
  const fps = 10;
  const fi = [10, 11, 12, 13];
  const frames: ([number, number] | null)[][] = [
    [[0, 0], [10, 10]],
    [[1, 1], null],
    [[2, 2], [12, 12]],
    [[3, 3], [13, 13]],
  ];
  const confs = frames.map((f) => f.map((p) => (p ? 0.9 : 0)));
  const det = [true, true, true, true];

  it("binary searches", () => {
    const ts = fi.map((f) => f / fps);
    expect(lowerIndex(ts, 0.5)).toBe(-1);
    expect(lowerIndex(ts, 1.15)).toBe(1);
    expect(lowerIndex(ts, 2)).toBe(3);
    expect(nearestIndex(ts, 1.16)).toBe(2);
    expect(nearestIndex(ts, 5, 0.2)).toBe(-1);
  });

  it("maps a time to the frame on screen, tolerating microsecond-rounded media times", () => {
    expect(displayedFrame(1.05, fps)).toBe(10); // mid-frame (where seeks land)
    expect(displayedFrame(1.0999999, fps)).toBe(11); // frame 11's media time rounded down
    expect(displayedFrame(1.1, fps)).toBe(11);
    expect(displayedFrame(-0.2, fps)).toBe(0);
    expect(seriesFps({ timestamps: fi.map((f) => f / 29.97), frame_indices: fi })).toBeCloseTo(29.97, 6);
  });

  it("draws exactly the displayed frame's pose — no blend with the next frame", () => {
    const s = sampleFrame<Vec2>(fi, frames, confs, det, null, displayedFrame(1.05, fps))!;
    expect(s.exact).toBe(true);
    expect(s.points[0]).toEqual([0, 0]);
    expect(s.points[1]).toEqual([10, 10]);
    // a joint missing in the displayed frame stays missing (never borrowed from a neighbour)
    expect(sampleFrame<Vec2>(fi, frames, confs, det, null, 11)!.points[1]).toBeNull();
  });

  it("has no pose inside tracking gaps", () => {
    const status = ["tracked", "lost", "ambiguous", "low_confidence"];
    const d = [true, false, false, true];
    for (const f of [11, 12]) {
      const s = sampleFrame<Vec2>(fi, frames, confs, d, status, f)!;
      expect(s.detected).toBe(false);
      expect(s.points.every((p) => p === null)).toBe(true);
    }
    const low = sampleFrame<Vec2>(fi, frames, confs, d, status, 13)!;
    expect(low.detected).toBe(true);
    expect(low.status).toBe("low_confidence");
  });

  it("interpolates only between tracked analysed frames of a sub-sampled analysis", () => {
    const sub = [10, 12, 14];
    const f3: ([number, number] | null)[][] = [[[0, 0]], [[2, 2]], [[4, 4]]];
    const c3 = f3.map(() => [0.9]);
    const s = sampleFrame<Vec2>(sub, f3, c3, [true, true, true], null, 11)!;
    expect(s.exact).toBe(false);
    expect(s.points[0]![0]).toBeCloseTo(1);
    const gap = sampleFrame<Vec2>(sub, f3, c3, [true, false, true], ["tracked", "lost", "tracked"], 13)!;
    expect(gap.detected).toBe(false);
    expect(gap.status).toBe("lost");
  });

  it("returns null outside the analysed range", () => {
    expect(sampleFrame<Vec2>(fi, frames, confs, det, null, 5)).toBeNull();
    expect(sampleFrame<Vec2>(fi, frames, confs, det, null, 16)).toBeNull();
  });
});

describe("mask RLE", () => {
  it("round-trips", () => {
    const mask = [0, 0, 1, 1, 1, 0, 1, 0, 0, 1];
    const counts = encodeRle(mask);
    expect(counts).toEqual([2, 3, 1, 1, 2, 1]);
    expect(Array.from(decodeRle(counts, 5, 2))).toEqual(mask);
  });
  it("handles leading ones", () => {
    const mask = [1, 1, 0];
    const counts = encodeRle(mask);
    expect(counts[0]).toBe(0);
    expect(Array.from(decodeRle(counts, 3, 1))).toEqual(mask);
  });
});

describe("short-gap playback estimates", () => {
  const names = ["nose", "left_shoulder", "right_shoulder", "left_hip", "right_hip"];
  const pose = (x: number) => [[x, 10], [x - 10, 20], [x + 10, 20], [x - 8, 60], [x + 8, 60]] as [number, number][];
  const make = (statuses: string[], xs: number[]): PoseData =>
    ({
      joint_names: names,
      bones: [[1, 2], [1, 3], [2, 4], [3, 4]],
      timestamps: statuses.map((_, i) => i / 30),
      frame_indices: statuses.map((_, i) => i),
      kp2d: statuses.map((s, i) => (s === "tracked" ? pose(xs[i]) : names.map(() => null))),
      conf2d: statuses.map((s) => names.map(() => (s === "tracked" ? 0.9 : 0))),
      detected: statuses.map((s) => s === "tracked"),
      frame_status: statuses,
    }) as unknown as PoseData;

  it("bridges a 3-frame gap of the same dancer, interpolating joints", () => {
    const d = make(["tracked", "lost", "lost", "lost", "tracked"], [100, 0, 0, 0, 108]);
    const e = gapEstimateAt(d, 2 / 30 + 0.001);
    expect(e).not.toBeNull();
    expect(e!.points[0]![0]).toBeCloseTo(104);
  });

  it("does not estimate long gaps, different dancers or ambiguous frames", () => {
    expect(gapEstimateAt(make(["tracked", ...Array(12).fill("lost"), "tracked"], [100, ...Array(12).fill(0), 100]), 5 / 30)).toBeNull();
    expect(gapEstimateAt(make(["tracked", "lost", "tracked"], [100, 0, 160]), 1 / 30 + 0.001)).toBeNull(); // torso jumped
    expect(gapEstimateAt(make(["tracked", "ambiguous", "tracked"], [100, 0, 101]), 1 / 30 + 0.001)).toBeNull();
  });
});
