import { describe, expect, it } from "vitest";
import { trackerOptions, trackerRun } from "./tracker";
import type { BackendStatus, RecoverySummary } from "@/types/api";

const backend = (over: Partial<BackendStatus>): BackendStatus => ({
  id: "sam3",
  name: "Meta SAM 3",
  kind: "segmentation",
  provides: ["dancer_tracking"],
  optional: true,
  installed: false,
  weights_available: false,
  available: false,
  unavailable_reason: null,
  loaded: false,
  active_device: null,
  candidate_devices: ["cuda"],
  validations: [],
  warnings: [],
  variants: [],
  default_variant: null,
  loaded_variant: null,
  last_inference_ms: null,
  last_processing_fps: null,
  ...over,
});

const recovery = (over: Partial<RecoverySummary>): RecoverySummary =>
  ({ mode: "thorough", running_mode: "IMAGE", guide_used: "sam2", unresolved_gaps: [], retry_outcomes: {}, ...over }) as RecoverySummary;

describe("tracker options", () => {
  it("keeps SAM 2.1 as the default and explains why SAM 3 cannot run", () => {
    const [sam2, sam3] = trackerOptions([
      backend({ id: "sam2", available: true }),
      backend({ id: "sam3", unavailable_reason: "SAM 3 is not available on this computer: needs an NVIDIA GPU." }),
    ]);
    expect(sam2).toMatchObject({ id: "sam2", available: true });
    expect(sam2.detail).toMatch(/Default/);
    expect(sam3).toMatchObject({ id: "sam3", available: false });
    expect(sam3.detail).toMatch(/^Unavailable on this computer/);
    expect(sam3.detail).not.toMatch(/^SAM 3/); // the label already says "SAM 3"
    expect(sam3.reason).toMatch(/NVIDIA GPU/); // the full, actionable reason is kept for "What's missing"
    expect(sam2.reason).toBeNull();
  });

  it("offers SAM 3 when its runtime is ready", () => {
    const sam3 = trackerOptions([backend({ id: "sam3", available: true, active_device: "NVIDIA L4" })])[1];
    expect(sam3.available).toBe(true);
    expect(sam3.detail).toMatch(/NVIDIA L4/);
  });

  it("does not offer SAM 3 before the status has loaded", () => {
    expect(trackerOptions(undefined)[1].available).toBe(false);
  });
});

describe("tracker run labels", () => {
  it("names the tracker that ran and a SAM 3 fallback", () => {
    expect(trackerRun(recovery({ guide_used: "sam3", tracker_requested: "sam3" }))?.label).toBe("SAM 3");
    const fallback = trackerRun(recovery({ guide_used: "sam2", tracker_requested: "sam3", tracker_fallback_reason: "no CUDA" }));
    expect(fallback).toMatchObject({ label: "SAM 2.1 (SAM 3 fallback)", fallbackReason: "no CUDA" });
    expect(trackerRun(recovery({ guide_used: "sam2" }))?.label).toBe("SAM 2.1");
    expect(trackerRun(recovery({ guide_used: "tracker" }))?.label).toBe("MediaPipe");
    expect(trackerRun(null)).toBeNull();
  });
});
