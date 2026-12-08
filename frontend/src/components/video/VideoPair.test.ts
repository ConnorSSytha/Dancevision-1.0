import { describe, expect, it } from "vitest";
import { MIN_STAGE_PX, PAIR_GAP_PX, pairLayout } from "./VideoPair";

const portrait = 576 / 1024;
const landscape = 1920 / 1080;

describe("pairLayout", () => {
  it("gives two portrait clips identical stages as tall as the viewport share allows", () => {
    const l = pairLayout(1136, 900, [portrait, portrait]);
    expect(l.twoColumns).toBe(true);
    expect(l.heights[0]).toBe(l.heights[1]);
    expect(l.heights[0]).toBe(Math.round(900 * 0.68));
  });

  it("fits a landscape pair to the column width (no letterbox bars above/below)", () => {
    const l = pairLayout(1136, 900, [landscape, landscape]);
    const col = (1136 - PAIR_GAP_PX) / 2;
    expect(l.heights[0]).toBe(Math.round(col / landscape));
  });

  it("shares one height between a portrait and a landscape clip side by side", () => {
    const l = pairLayout(1136, 900, [landscape, portrait]);
    expect(l.heights[0]).toBe(l.heights[1]);
  });

  it("stacks narrow containers, each clip at its own height", () => {
    const l = pairLayout(358, 844, [portrait, landscape]);
    expect(l.twoColumns).toBe(false);
    expect(l.heights[0]).toBe(Math.round(844 * 0.68));
    expect(l.heights[1]).toBe(Math.max(MIN_STAGE_PX, Math.round(358 / landscape)));
  });

  it("gives an expanded side the full width and a taller stage", () => {
    const pair = pairLayout(1136, 900, [portrait, portrait]);
    const big = pairLayout(1136, 900, [portrait, portrait], "performance");
    expect(big.twoColumns).toBe(false);
    expect(big.heights[1]).toBeGreaterThan(pair.heights[1]);
  });

  it("falls back to 16:9 for unknown sizes", () => {
    expect(pairLayout(1136, 900, [null, undefined]).heights[0]).toBe(Math.round((1136 - PAIR_GAP_PX) / 2 / (16 / 9)));
  });
});
