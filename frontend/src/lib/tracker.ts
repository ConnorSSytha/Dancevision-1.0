/**
 * Thorough Analysis mask trackers: which ones can run here (from /api/system/status) and how to
 * describe the tracker that actually ran for an analysis (its saved recovery summary).
 *
 * SAM 2.1 is the default. SAM 3 is opt-in: it runs in its own CUDA environment and, when it cannot
 * run, the job falls back to SAM 2.1 (MediaPipe Heavy stays) and records why.
 */
import type { BackendStatus, RecoverySummary } from "@/types/api";

export type TrackerId = "sam2" | "sam3";

export interface TrackerOption {
  id: TrackerId;
  label: string;
  /** Can run on this computer now. */
  available: boolean;
  /** One short line for the form: what it is, or that it cannot run here. */
  detail: string;
  /** When unavailable: the backend's full, actionable reason (what is missing, how to set it up). */
  reason: string | null;
}

const SAM3_SETUP = "See docs/MODELS.md → SAM 3 (make sam3-check, make sam3-setup).";

export function trackerOptions(backends: BackendStatus[] | undefined): TrackerOption[] {
  const byId = new Map((backends ?? []).map((b) => [b.id, b]));
  const sam2 = byId.get("sam2");
  const sam3 = byId.get("sam3");
  const sam2Ok = sam2 ? sam2.available : true;
  return [
    {
      id: "sam2",
      label: "SAM 2.1",
      available: sam2Ok,
      detail: sam2Ok
        ? "Default. Follows the dancer from your box; MediaPipe Heavy estimates every pose."
        : "Not available on this computer: MediaPipe tracking is used instead.",
      reason: sam2Ok ? null : sam2?.unavailable_reason ?? null,
    },
    {
      id: "sam3",
      label: "SAM 3",
      available: !!sam3?.available,
      detail: sam3?.available
        ? `Opt-in. Meta SAM 3 on ${sam3.active_device ?? "the GPU"}; your dancer is verified before a track resumes.`
        : "Unavailable on this computer: it runs only on Linux with an NVIDIA GPU (CUDA 12.6+) and the gated checkpoint.",
      reason: sam3?.available ? null : sam3?.unavailable_reason ?? `SAM 3 is not set up on this computer. ${SAM3_SETUP}`,
    },
  ];
}

export interface TrackerRun {
  /** Short badge text, e.g. "SAM 3", "SAM 2.1 (SAM 3 fallback)", "MediaPipe". */
  label: string;
  ran: TrackerId | "tracker";
  requested: TrackerId | null;
  fallbackReason: string | null;
  anchorRequests: number;
  identityChecked: boolean;
}

export function trackerRun(rec: RecoverySummary | null | undefined): TrackerRun | null {
  if (!rec) return null;
  const ran = rec.guide_used;
  const requested = (rec.tracker_requested ?? null) as TrackerId | null;
  const name = ran === "sam3" ? "SAM 3" : ran === "sam2" ? "SAM 2.1" : "MediaPipe";
  const fellBack = requested === "sam3" && ran !== "sam3";
  return {
    label: fellBack ? `${name} (SAM 3 fallback)` : name,
    ran,
    requested,
    fallbackReason: rec.tracker_fallback_reason ?? null,
    anchorRequests: rec.identity_gate?.anchor_requests.length ?? 0,
    identityChecked: !!rec.identity_gate,
  };
}
