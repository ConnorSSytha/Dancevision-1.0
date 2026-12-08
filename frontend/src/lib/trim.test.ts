import { describe, expect, it } from "vitest";
import { moveHandle, snapToFrame, trimUpdate, validateTrim } from "./trim";

describe("trim helpers", () => {
  it("validates like the backend", () => {
    expect(validateTrim(0.5, 10.5, 121.4)).toBeNull();
    expect(validateTrim(1, 1.2, 10)).toMatch(/at least/);
    expect(validateTrim(2, 1, 10)).toMatch(/after the start/);
    expect(validateTrim(0, 11, 10)).toMatch(/within the video/);
  });

  it("keeps typed values and frame-snapped values on the right frame", () => {
    expect(trimUpdate(0.5, 10.5, 121.4, 29.97)).toMatchObject({ trim_start_s: 0.5, trim_end_s: 10.5 });
    const fps = 30000 / 1001;
    const start = snapToFrame(0.5, fps); // frame 15 starts at 0.5005005...
    const body = trimUpdate(start, snapToFrame(10.5, fps), 121.4, fps);
    // The analysis takes frames ceil(start*fps)..floor(end*fps): must stay 15..315.
    expect(Math.ceil(body.trim_start_s! * fps - 1e-6)).toBe(15);
    expect(Math.floor(body.trim_end_s! * fps + 1e-6)).toBe(315);
  });

  it("full range clears the trim", () => {
    expect(trimUpdate(0, 10, 10, 30)).toEqual({ clear_trim: true, clear_dancer_selection: false });
  });

  it("moving a handle keeps the minimum length and bounds", () => {
    expect(moveHandle({ start: 1, end: 2 }, "start", 1.9, { start: 0, end: 10 })).toEqual({ start: 1.5, end: 2 });
    expect(moveHandle({ start: 1, end: 2 }, "end", 50, { start: 0, end: 10 })).toEqual({ start: 1, end: 10 });
  });
});
