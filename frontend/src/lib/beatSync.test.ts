import { describe, expect, it } from "vitest";
import { anchorFor, describeOffset, offsetFromBeats, offsetMapping } from "./beatSync";

describe("manual beat sync", () => {
  it("uses perf_time = ref_time + offset (same sign as the saved result)", () => {
    // A take that starts 2 s later in the music: the beat at reference 5.0 s is at 3.0 s in the take.
    const off = offsetFromBeats(5.0, 3.0);
    expect(off).toBe(-2);
    expect(offsetMapping(off, 15).map(5.0)).toBeCloseTo(3.0, 9);
    expect(anchorFor(off, 5.0)).toEqual({ ref_time_s: 5, perf_time_s: 3 });
    expect(describeOffset(off)).toContain("earlier in your video");
  });

  it("keeps anchor times non-negative", () => {
    expect(anchorFor(-2, 1.0)).toEqual({ ref_time_s: 2, perf_time_s: 0 });
    expect(anchorFor(1.5, 0)).toEqual({ ref_time_s: 0, perf_time_s: 1.5 });
  });

  it("previews a positive offset by delaying the performance", () => {
    const m = offsetMapping(0.75, 10);
    expect(m.map(2)).toBeCloseTo(2.75, 9);
    expect(m.slope(2)).toBeCloseTo(1, 9);
  });
});
