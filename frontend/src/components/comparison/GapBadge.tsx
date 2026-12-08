import { useEffect, useState } from "react";
import { gapEstimateAt, poseStatusAt } from "@/lib/pose";
import type { TimeSource } from "@/components/video/VideoPlayer";
import type { PoseData } from "@/types/api";

export { poseStatusAt };

const LABEL: Record<string, string> = {
  lost: "Dancer not found here — no pose",
  ambiguous: "Another person overlaps the dancer — no pose",
  not_processed: "Not analyzed here — no pose",
  estimate: "Short gap — dashed estimate for playback only (not measured)",
  low_confidence: "Low landmark visibility — less reliable",
  outside: "Outside the analyzed range",
};

/** HUD badge on a player when the frame on screen has no (reliable) pose. */
export function GapBadge({ data, time }: { data: PoseData | undefined; time: TimeSource | null }) {
  const [status, setStatus] = useState("tracked");
  useEffect(() => {
    if (!time) return;
    let last = "";
    const update = (t: number) => {
      let s: string = poseStatusAt(data, t);
      if ((s === "lost" || s === "not_processed") && data && gapEstimateAt(data, t)) s = "estimate";
      if (s !== last) {
        last = s;
        setStatus(s);
      }
    };
    update(time.getTime());
    return time.subscribe(update);
  }, [data, time]);
  if (!LABEL[status]) return null;
  return (
    <div
      className="absolute bottom-2 left-1/2 -translate-x-1/2 rounded-full bg-black/75 px-3 py-1 text-[11px] text-white"
      data-testid="gap-badge"
      data-status={status}
    >
      {LABEL[status]}
    </div>
  );
}
