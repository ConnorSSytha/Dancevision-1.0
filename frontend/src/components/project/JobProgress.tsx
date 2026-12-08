import { RotateCcw, X } from "lucide-react";
import { Button, ProgressBar } from "@/components/ui";
import { useCancelJob, useRetryJob } from "@/hooks/queries";
import { useJob } from "@/hooks/useJobs";
import type { Job } from "@/types/api";

/** Live progress of one background job (from the WebSocket store), with cancel. */
export function JobProgress({
  jobId,
  fallbackLabel = "Waiting…",
  cancellable = true,
  compact = false,
}: {
  jobId: string | null | undefined;
  fallbackLabel?: string;
  cancellable?: boolean;
  compact?: boolean;
}) {
  const job = useJob(jobId);
  const cancel = useCancelJob();
  const queued = !job || job.status === "queued";
  const label = job?.stage ?? (queued ? job?.message ?? fallbackLabel : job?.message) ?? fallbackLabel;
  return (
    <div className="space-y-1.5" data-testid="job-progress">
      <div className="flex items-center justify-between gap-3 text-xs">
        <span className="truncate text-muted">
          {label}
          {job?.status === "running" && job.message && job.stage && job.message !== job.stage && (
            <span className="text-faint"> · {job.message}</span>
          )}
        </span>
        <span className="tabular shrink-0 text-faint">{job ? `${Math.round(job.progress * 100)}%` : ""}</span>
      </div>
      <ProgressBar value={job?.progress ?? 0} indeterminate={queued} />
      {!compact && cancellable && job && (job.status === "queued" || job.status === "running") && (
        <div className="flex justify-end">
          <Button size="xs" variant="ghost" icon={<X className="size-3" />} onClick={() => cancel.mutate(job.id)} loading={cancel.isPending}>
            Cancel
          </Button>
        </div>
      )}
    </div>
  );
}

/** Retry button for a failed/cancelled/interrupted job. */
export function RetryJobButton({ job, label = "Retry" }: { job: Job; label?: string }) {
  const retry = useRetryJob();
  if (!["failed", "cancelled", "interrupted"].includes(job.status)) return null;
  return (
    <Button size="sm" variant="secondary" icon={<RotateCcw className="size-3.5" />} loading={retry.isPending} onClick={() => retry.mutate(job.id)}>
      {label}
    </Button>
  );
}
