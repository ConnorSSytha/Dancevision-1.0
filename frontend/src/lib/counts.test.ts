import { describe, expect, it } from "vitest";
import { beatGrid, countSections, sectionAt, spacingFromMarker } from "./counts";

describe("8-count sections", () => {
  it("follow detected beats, including a tempo change", () => {
    const audio = [...Array.from({ length: 16 }, (_, i) => 1 + i * 0.5), ...Array.from({ length: 16 }, (_, i) => 9 + i * 0.4)];
    const grid = beatGrid({ count1_s: 1.02, spacing_marker_s: null, beat_source: "audio" }, audio, 0, 15.4);
    expect(grid.count1).toBe(1); // snapped to the nearest detected beat
    const s = countSections(grid, 15.4);
    expect(s[0].start).toBe(1);
    expect(s[0].end).toBeCloseTo(5);
    expect(s[2].beats[1] - s[2].beats[0]).toBeCloseTo(0.4); // the third 8-count is at the faster tempo
    expect(sectionAt(s, 6)?.index).toBe(1);
  });

  it("use an even spacing from Count 1 and a second marked beat", () => {
    expect(spacingFromMarker(2, 6.2, 0.5)).toBeCloseTo(0.525); // 8 beats later
    expect(spacingFromMarker(2, 2.52, 0.5)).toBeCloseTo(0.52); // the very next beat
    const grid = beatGrid({ count1_s: 2, spacing_marker_s: 6.2, beat_source: "manual" }, null, 0, 20);
    const s = countSections(grid, 20);
    expect(grid.source).toBe("manual");
    expect(s[0].start).toBe(2);
    expect(s[1].start).toBeCloseTo(2 + 8 * 0.525);
  });

  it("keep the marked beat count when Count 1 is moved later", () => {
    const g = beatGrid({ count1_s: 2.4, spacing_marker_s: 6.4, spacing_beats: 8, beat_source: "manual" }, [1, 1.53, 2.06, 2.59], 0, 20);
    expect(g.period).toBeCloseTo(0.5); // (6.4 - 2.4) / 8, not re-inferred from the audio spacing
  });

  it("needs a Count 1 when there are no reliable beats", () => {
    expect(beatGrid({ count1_s: null, spacing_marker_s: null, beat_source: "manual" }, null, 0, 10).beats).toEqual([]);
  });
});
