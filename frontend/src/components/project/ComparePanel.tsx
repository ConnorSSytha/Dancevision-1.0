import { ArrowRight, GitCompareArrows, Trash2 } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { Link, useNavigate } from "react-router";
import {
  Badge,
  Button,
  Card,
  CardBody,
  CardHeader,
  ConfirmDialog,
  ErrorBanner,
  IconButton,
  Label,
  Select,
  StatusPill,
  cn,
} from "@/components/ui";
import { useCreateComparison, useDeleteComparison, useSystemStatus } from "@/hooks/queries";
import { formatDegrees, formatPercent, formatTime, relativeTime } from "@/lib/format";
import { trackerOptions, type TrackerId } from "@/lib/tracker";
import { effectiveRange } from "@/lib/trim";
import { isApiError } from "@/services/http";
import { isActive, type Comparison, type ProjectDetail, type Video } from "@/types/api";
import { JobProgress } from "./JobProgress";

function rangeLabel(v: Video): string {
  const r = effectiveRange(v);
  return `${formatTime(r.start, false)}–${formatTime(r.end, false)}`;
}

function ComparisonRow({ c, projectId, videos }: { c: Comparison; projectId: string; videos: Map<string, Video> }) {
  const [confirm, setConfirm] = useState(false);
  const del = useDeleteComparison(projectId);
  const perf = c.performance_video_id ? videos.get(c.performance_video_id) : undefined;
  const s = c.summary;
  return (
    <li className="space-y-2 px-4 py-3" data-testid="comparison-row">
      <div className="flex items-center gap-2">
        <Link to={`/projects/${projectId}/compare/${c.id}`} className="min-w-0 flex-1 hover:underline">
          <p className="truncate text-sm font-medium">{c.label || `vs ${perf?.label ?? "performance"}`}</p>
          <p className="text-[11px] text-faint">{relativeTime(c.created_at)}</p>
        </Link>
        <StatusPill status={c.status} />
        <IconButton label="Delete comparison" icon={<Trash2 className="size-3.5" />} onClick={() => setConfirm(true)} />
      </div>
      {isActive(c.status) && <JobProgress jobId={c.job_id} fallbackLabel="Waiting for pose analysis…" compact />}
      {c.status === "completed" && s && (
        <p className="text-xs text-muted">
          {s.overall_pose_difference_deg !== null ? (
            <>
              <span className="tabular font-medium text-text">{formatDegrees(s.overall_pose_difference_deg, 1)}</span> mean limb-angle difference ·{" "}
            </>
          ) : (
            "No reliable pose overlap · "
          )}
          {formatPercent(s.reliable_fraction)} of frames comparable · {s.n_findings} finding{s.n_findings === 1 ? "" : "s"}
        </p>
      )}
      {(c.status === "failed" || c.status === "interrupted" || c.status === "cancelled") && (
        <p className="text-xs text-bad">
          {c.error ?? `Comparison ${c.status}.`} {c.error_hint && <span className="text-muted">{c.error_hint}</span>}
        </p>
      )}
      <ConfirmDialog
        open={confirm}
        onClose={() => setConfirm(false)}
        title="Delete this comparison?"
        description="The comparison result is deleted. Videos and pose analyses are kept."
        confirmLabel="Delete"
        danger
        loading={del.isPending}
        onConfirm={() => del.mutate(c.id, { onSuccess: () => setConfirm(false) })}
      />
    </li>
  );
}

export function ComparePanel({
  project,
  references,
  performances,
  refId: refIdProp,
  perfId: perfIdProp,
  onRefChange,
  onPerfChange,
}: {
  project: ProjectDetail;
  references: Video[];
  performances: Video[];
  /** Controlled selection (the workspace pair); falls back to internal state when omitted. */
  refId?: string;
  perfId?: string;
  onRefChange?: (id: string) => void;
  onPerfChange?: (id: string) => void;
}) {
  const navigate = useNavigate();
  const create = useCreateComparison(project.id);
  const [thorough, setThorough] = useState(false);
  const [tracker, setTracker] = useState<TrackerId>("sam2");
  const system = useSystemStatus();
  const trackers = trackerOptions(system.data?.backends);
  const readyRefs = references.filter((v) => v.status === "ready");
  const readyPerfs = performances.filter((v) => v.status === "ready");
  const [refIdState, setRefIdState] = useState<string>("");
  const [perfIdState, setPerfIdState] = useState<string>("");
  const refId = refIdProp ?? refIdState;
  const perfId = perfIdProp ?? perfIdState;
  const setRefId = (id: string) => (onRefChange ? onRefChange(id) : setRefIdState(id));
  const setPerfId = (id: string) => (onPerfChange ? onPerfChange(id) : setPerfIdState(id));
  useEffect(() => {
    if (refIdProp === undefined && !readyRefs.some((v) => v.id === refIdState)) setRefIdState(readyRefs[0]?.id ?? "");
    if (perfIdProp === undefined && !readyPerfs.some((v) => v.id === perfIdState)) setPerfIdState(readyPerfs[0]?.id ?? "");
  }, [readyRefs, readyPerfs, refIdState, perfIdState, refIdProp, perfIdProp]);
  const videos = useMemo(() => new Map(project.videos.map((v) => [v.id, v])), [project.videos]);
  const ref = videos.get(refId);
  const perf = videos.get(perfId);
  const bothBoxed = !!ref?.dancer_selection?.box && !!perf?.dancer_selection?.box;
  const sam3Ready = trackers[1].available && bothBoxed;
  // Never send a SAM 3 request the form says cannot run (the job would only fall back).
  const chosen: TrackerId = tracker === "sam3" && sam3Ready ? "sam3" : "sam2";

  const canUseStandard = thorough && isApiError(create.error) && create.error.details.fallback_mode === "standard";
  const start = (useStandardFallback = false) => {
    if (!ref || !perf) return;
    const useThorough = thorough && !useStandardFallback;
    const sam3 = useThorough && chosen === "sam3";
    create.mutate(
      {
        reference_video_id: ref.id,
        performance_video_id: perf.id,
        analysis: useThorough ? { backend: "mediapipe", mode: "thorough", ...(sam3 ? { tracker: "sam3" as const } : {}) } : {
          backend: "mediapipe", mode: "standard", variant: useStandardFallback ? "full" : undefined,
        },
        options: { mirror: "auto" },
        label: `${perf.label} vs ${ref.label}${useThorough ? (sam3 ? " (thorough · SAM 3)" : " (thorough)") : ""}`,
      },
      { onSuccess: (c) => navigate(`/projects/${project.id}/compare/${c.id}`) },
    );
  };

  return (
    <div className="space-y-4">
      <Card data-testid="compare-panel">
        <CardHeader
          icon={<GitCompareArrows className="size-4" />}
          title="Analyze & compare"
          subtitle="Runs MediaPipe pose estimation on both trimmed ranges (CPU), aligns the movements, and measures differences."
        />
        <CardBody className="space-y-3">
          {readyRefs.length === 0 || readyPerfs.length === 0 ? (
            <p className="text-sm text-muted">
              {readyRefs.length === 0 ? "Upload a reference video" : "Upload one of your performances"} — once it has finished processing you can compare.
            </p>
          ) : (
            <>
              <div>
                <Label htmlFor="cmp-ref">Reference</Label>
                <Select id="cmp-ref" value={refId} onChange={(e) => setRefId(e.target.value)}>
                  {readyRefs.map((v) => (
                    <option key={v.id} value={v.id}>
                      {v.label} ({rangeLabel(v)})
                    </option>
                  ))}
                </Select>
              </div>
              <div>
                <Label htmlFor="cmp-perf">Performance</Label>
                <Select id="cmp-perf" value={perfId} onChange={(e) => setPerfId(e.target.value)}>
                  {readyPerfs.map((v) => (
                    <option key={v.id} value={v.id}>
                      {v.label} ({rangeLabel(v)})
                    </option>
                  ))}
                </Select>
              </div>
              <div className="flex flex-wrap gap-1.5 text-[11px]">
                <Badge tone={ref?.dancer_selection ? "ok" : "neutral"}>reference dancer {ref?.dancer_selection ? "selected" : "auto"}</Badge>
                <Badge tone={perf?.dancer_selection ? "ok" : "neutral"}>performance dancer {perf?.dancer_selection ? "selected" : "auto"}</Badge>
              </div>
              <label className="flex items-start gap-2 rounded-lg border border-border bg-surface-2 px-3 py-2 text-xs text-muted" data-testid="thorough-option">
                <input type="checkbox" className="mt-0.5" checked={thorough} onChange={(e) => setThorough(e.target.checked)} />
                <span>
                  <span className="font-medium text-text">Thorough analysis</span> runs MediaPipe Heavy on every frame of both
                  working videos and retries weak poses with wider views. Standard analysis is faster.
                </span>
              </label>
              {thorough && (
                <fieldset className="space-y-1.5 rounded-lg border border-border bg-surface-2 px-3 py-2 text-xs text-muted" data-testid="tracker-choice">
                  <legend className="px-1 font-medium text-text">Dancer tracker</legend>
                  {trackers.map((o) => {
                    const needsBox = o.id === "sam3" && o.available && !bothBoxed;
                    const disabled = !o.available || needsBox;
                    return (
                      <div key={o.id} data-testid={`tracker-option-${o.id}`} data-available={o.available ? "true" : "false"}>
                        <label className={cn("flex items-start gap-2", disabled ? "cursor-not-allowed" : "cursor-pointer")}>
                          <input
                            type="radio"
                            name="tracker"
                            className="mt-0.5"
                            value={o.id}
                            checked={chosen === o.id}
                            disabled={disabled}
                            onChange={() => setTracker(o.id)}
                          />
                          <span className="min-w-0">
                            <span className={cn("font-medium", disabled ? "text-muted" : "text-text")}>{o.label}</span>{" "}
                            <span data-testid={`tracker-detail-${o.id}`}>
                              {needsBox ? "Draw the dancer box on both videos to use SAM 3 — it follows the dancer you select." : o.detail}
                            </span>
                          </span>
                        </label>
                        {/* Outside the label: a disabled radio must not swallow clicks on "What's missing". */}
                        {o.reason && (
                          <details className="ml-5 mt-1" data-testid={`tracker-reason-${o.id}`}>
                            <summary className="cursor-pointer text-faint hover:text-muted">What's missing and how to set it up</summary>
                            <p className="mt-1 break-words text-faint">{o.reason}</p>
                          </details>
                        )}
                      </div>
                    );
                  })}
                </fieldset>
              )}
              <Button variant="primary" className="w-full" onClick={() => start()} loading={create.isPending} iconRight={<ArrowRight className="size-4" />}>
                Analyze & compare
              </Button>
              {create.isError && <ErrorBanner error={create.error} />}
              {canUseStandard && (
                <Button variant="secondary" onClick={() => { setThorough(false); start(true); }} loading={create.isPending}>
                  Run Standard Analysis
                </Button>
              )}
            </>
          )}
        </CardBody>
      </Card>
      <Card>
        <CardHeader title={`Comparisons · ${project.comparisons.length}`} />
        {project.comparisons.length === 0 ? (
          <p className="px-5 pb-5 text-sm text-muted">Results appear here and stay saved on this computer.</p>
        ) : (
          <ul className="divide-y divide-border border-t border-border">
            {project.comparisons.map((c) => (
              <ComparisonRow key={c.id} c={c} projectId={project.id} videos={videos} />
            ))}
          </ul>
        )}
      </Card>
    </div>
  );
}
