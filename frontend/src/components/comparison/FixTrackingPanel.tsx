/**
 * "Fix tracking here": after clicking a tracking gap on the timeline, mark the dancer on a nearby
 * frame of that video (box) and DanceVision tracks the surrounding interval again — forward and
 * backward from that frame, with Thorough tracking (SAM 2 when available). The repaired analysis is
 * saved separately (the original stays available); the comparison is re-computed with it and keeps
 * its previous result until the new one is saved.
 */
import { ChevronLeft, ChevronRight, Wrench, X } from "lucide-react";
import { Button, Callout, Card } from "@/components/ui";
import { JobProgress } from "@/components/project/JobProgress";
import type { VideoBox } from "@/components/video/BoxDrawLayer";
import type { VideoPlayerHandle } from "@/components/video/VideoPlayer";
import { useAnalysis, useRepairTracking } from "@/hooks/queries";
import { formatTime } from "@/lib/format";
import { errorMessage } from "@/services/http";
import { isActive, type ComparisonDetail } from "@/types/api";

export interface FixTarget {
  side: "reference" | "performance";
  /** The gap in reference time (as clicked on the timeline). */
  refStart: number;
  refEnd: number;
  /** The gap in that video's own time. */
  start: number;
  end: number;
}

export interface FixDraft {
  box: VideoBox;
  time_s: number;
}

export function FixTrackingPanel({
  cmp,
  target,
  player,
  draft,
  onClose,
  onSubmitted,
}: {
  cmp: ComparisonDetail;
  target: FixTarget;
  /** The player of the affected video (unlinked while fixing). */
  player: React.RefObject<VideoPlayerHandle | null>;
  draft: FixDraft | null;
  onClose: () => void;
  onSubmitted: () => void;
}) {
  const repair = useRepairTracking(cmp.id);
  const pending = cmp.pending_realign;
  const repairedId = pending?.analyses?.[target.side];
  const repaired = useAnalysis(repairedId ?? undefined);
  const who = target.side === "reference" ? "the reference" : "your video";
  const busy = repair.isPending || (pending ? isActive(pending.status) : false);
  const submit = () => {
    if (!draft) return;
    repair.mutate(
      { side: target.side, time_s: Math.round(draft.time_s * 1000) / 1000, box: draft.box, start_s: Math.max(0, target.start - 1.0), end_s: target.end + 1.0 },
      { onSuccess: onSubmitted },
    );
  };

  return (
    <Card className="space-y-2 px-4 py-3" data-testid="fix-tracking" data-side={target.side}>
      <div className="flex flex-wrap items-center gap-2">
        <Wrench className="size-4 text-accent" />
        <p className="text-sm font-semibold">Fix tracking here</p>
        <span className="tabular text-xs text-muted">
          {target.side === "reference" ? "Reference" : "Your video"}: no reliable pose {formatTime(target.start)}–{formatTime(target.end)}
        </span>
        <Button size="xs" variant="ghost" className="ml-auto" icon={<X className="size-3.5" />} onClick={onClose} data-testid="fix-close">
          Close
        </Button>
      </div>
      {!pending && !repair.isSuccess && (
        <>
          <p className="text-xs text-muted">
            The two videos are unlinked. Step {who} to a nearby frame where the dancer is clearly visible, then drag a box around them on
            that video. The part from {formatTime(Math.max(0, target.start - 1))} to {formatTime(target.end + 1)} is tracked again from
            that frame, forward and backward. The current analysis is kept.
          </p>
          <div className="flex flex-wrap items-center gap-1 text-xs">
            <Button size="xs" variant="ghost" onClick={() => player.current?.seek((player.current?.getTime() ?? 0) - 0.5)} data-testid="fix-back-half">
              −0.5 s
            </Button>
            <Button size="xs" variant="ghost" icon={<ChevronLeft className="size-3.5" />} onClick={() => player.current?.stepFrame(-1)} data-testid="fix-prev-frame">
              frame
            </Button>
            <Button size="xs" variant="ghost" icon={<ChevronRight className="size-3.5" />} onClick={() => player.current?.stepFrame(1)} data-testid="fix-next-frame">
              frame
            </Button>
            <Button size="xs" variant="ghost" onClick={() => player.current?.seek((player.current?.getTime() ?? 0) + 0.5)} data-testid="fix-fwd-half">
              +0.5 s
            </Button>
            <span className="text-muted" data-testid="fix-draft" data-ready={draft ? "true" : "false"}>
              {draft ? `Box drawn at ${formatTime(draft.time_s)}.` : "No box yet."}
            </span>
            <Button size="xs" variant="primary" className="ml-auto" disabled={!draft || busy} loading={repair.isPending} onClick={submit} data-testid="fix-submit">
              Re-track this part
            </Button>
          </div>
        </>
      )}
      {repair.isError && <p className="text-xs text-bad">{errorMessage(repair.error)}</p>}
      {pending && isActive(pending.status) && (
        <div className="space-y-1.5 text-xs" data-testid="fix-progress">
          {repaired.data && repaired.data.status !== "completed" && (
            <>
              <p className="font-medium">Tracking {who} again…</p>
              <JobProgress jobId={repaired.data.job_id} fallbackLabel="Waiting to start…" />
            </>
          )}
          <p className="font-medium">Then the comparison is re-computed (the current result stays until it is saved).</p>
          <JobProgress jobId={pending.job_id} fallbackLabel="Waiting for the repaired tracking…" />
        </div>
      )}
      {pending && !isActive(pending.status) && (
        <Callout tone="bad" title="The repair did not finish">
          {pending.error} {pending.error_hint} The previous result is still shown.
        </Callout>
      )}
      {!pending && repair.isSuccess && (
        <p className="text-xs text-ok" data-testid="fix-done">
          Tracking repaired — the comparison now uses the repaired analysis; the original is kept (see the tracking badge above the video).
        </p>
      )}
    </Card>
  );
}
