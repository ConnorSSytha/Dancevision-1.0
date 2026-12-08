import { ArrowLeft, Maximize2, Minimize2, RotateCcw, Trash2, Upload, X } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link, useNavigate, useParams, useSearchParams } from "react-router";
import { FeatureChart } from "@/components/comparison/FeatureChart";
import { AnotherTakeCard } from "@/components/comparison/AnotherTakeCard";
import { BeatSyncPanel } from "@/components/comparison/BeatSyncPanel";
import { CountsLane } from "@/components/comparison/CountsLane";
import { FindingsPanel } from "@/components/comparison/FindingsPanel";
import { FixTrackingPanel, type FixDraft, type FixTarget } from "@/components/comparison/FixTrackingPanel";
import { GapBadge } from "@/components/comparison/GapBadge";
import { Precision3DPanel } from "@/components/comparison/Precision3DPanel";
import { SharedTransport, type LoopRange } from "@/components/comparison/SharedTransport";
import { SummaryCards } from "@/components/comparison/SummaryCards";
import { TakeComparisonCard } from "@/components/comparison/TakeComparisonCard";
import { Timeline } from "@/components/comparison/Timeline";
import { TryNextCard } from "@/components/comparison/TryNextCard";
import { useSyncedFollower } from "@/components/comparison/useSyncedFollower";
import { JobProgress } from "@/components/project/JobProgress";
import { usePlayerTime } from "@/components/project/TrimEditor";
import { Badge, Button, Card, CardBody, CardHeader, ConfirmDialog, ErrorBanner, IconButton, PageHeader, Spinner, cn } from "@/components/ui";
import { BoxDrawLayer } from "@/components/video/BoxDrawLayer";
import { PoseOverlay } from "@/components/video/PoseOverlay";
import { PAIR_STAGE_CLASS, VideoPair, type PairSide } from "@/components/video/VideoPair";
import { VideoPlayer, usePlayerShortcuts, type TimeSource, type VideoPlayerHandle } from "@/components/video/VideoPlayer";
import { useAnalysis, useComparison, useCreateComparison, useDeleteComparison, usePoseData, useProject, useSwapAnalysis, useVideo } from "@/hooks/queries";
import { alignmentMappings, type SyncMode } from "@/lib/alignment";
import { offsetMapping } from "@/lib/beatSync";
import type { ReplayMoment } from "@/lib/coaching";
import { swapSide } from "@/lib/pose";
import { formatDateTime, formatTime } from "@/lib/format";
import { trackerRun } from "@/lib/tracker";
import { api } from "@/services/api";
import { ApiError } from "@/services/http";
import { isActive, type AnalysisCreate, type ComparisonDetail, type ComparisonResult, type Finding, type PoseAnalysis } from "@/types/api";

const STUDIO_TABS = [
  ["coaching", "Coaching"],
  ["music", "Music sync"],
  ["tracking", "Tracking"],
  ["measurements", "Measurements"],
  ["precision", "Precision 3D"],
] as const;
type StudioTab = typeof STUDIO_TABS[number][0];

const isThorough = (a: PoseAnalysis | undefined) => (a?.config as { mode?: string } | undefined)?.mode === "thorough";

function poseRunLabel(a: PoseAnalysis) {
  const model = a.model_name.replace(/pose_landmarker_(lite|full|heavy)$/, (_match, variant: string) =>
    variant[0].toUpperCase() + variant.slice(1));
  return a.device ? `${model} · ${a.device.toUpperCase()}` : model;
}

/** Which analysis mode tracked this video, how much of it has a pose, and what recovery did. */
function TrackingBadge({ analysisId, cmpId, side }: { analysisId: string; cmpId: string; side: "reference" | "performance" }) {
  const a = useAnalysis(analysisId).data;
  const swap = useSwapAnalysis(cmpId);
  if (!a?.quality) return null;
  const q = a.quality;
  const rec = q.recovery;
  const repair = (a.config as { repair?: { base_analysis_id: string; start_s: number; end_s: number } } | undefined)?.repair;
  const run = trackerRun(rec);
  const tip = rec
    ? `Thorough analysis (${rec.running_mode} mode). ${rec.sam_device ? `${run?.ran === "sam3" ? "SAM 3" : "SAM 2"} ran on ${rec.sam_device.toUpperCase()}. ` : ""}${run?.fallbackReason ? `${run.fallbackReason} ` : ""}The dancer was found again in ${rec.recovered_frames} frames and leg annotations were recovered in ${rec.recovered_leg_frames} frames. ${rec.unresolved_gaps.length} gaps remain.`
    : "Standard analysis. Use Thorough analysis on the project page to analyse every frame and retry weak spans.";
  return (
    <span className="flex flex-wrap items-center gap-1 text-[11px] text-faint" title={tip} data-testid="tracking-badge" data-mode={isThorough(a) ? "thorough" : "standard"} data-tracker={run?.ran}>
      <Badge tone={isThorough(a) ? "accent" : "neutral"}>
        {isThorough(a) ? (run && run.ran !== "tracker" ? `Thorough · ${run.label}` : "Thorough · MediaPipe") : "Standard"}
      </Badge>
      <span data-testid="pose-model-device">{poseRunLabel(a)}</span>
      pose in {Math.round(q.detection_rate * 100)}% of frames
      {repair && (
        <>
          <Badge tone="ok" data-testid="repaired-badge">
            repaired {formatTime(repair.start_s)}–{formatTime(repair.end_s)}
          </Badge>
          <button
            type="button"
            className="pointer-events-auto text-accent hover:underline disabled:opacity-50"
            disabled={swap.isPending}
            onClick={() => swap.mutate({ side, analysis_id: repair.base_analysis_id })}
            data-testid="use-original-tracking"
          >
            use original tracking
          </button>
        </>
      )}
    </span>
  );
}

function TrackingDetails({ analysisId, side }: { analysisId: string; side: "reference" | "performance" }) {
  const { data: analysis } = useAnalysis(analysisId);
  const quality = analysis?.quality;
  const recovery = quality?.recovery;
  const run = trackerRun(recovery);
  const gate = recovery?.identity_gate;
  return (
    <div className="min-w-0 rounded-lg border border-border bg-surface-2 p-3" data-testid={`tracking-details-${side}`}>
      <p className={cn("mb-2 text-xs font-semibold", side === "reference" ? "text-ref" : "text-perf")}>
        {side === "reference" ? "Reference" : "Your take"}
      </p>
      {analysis && quality ? (
        <dl className="grid grid-cols-[1fr_auto] gap-x-3 gap-y-1.5 text-xs">
          <dt className="text-muted">Pose model</dt><dd>{poseRunLabel(analysis)}</dd>
          {run && (
            <>
              <dt className="text-muted">Dancer tracker</dt>
              <dd data-testid={`tracker-ran-${side}`}>{run.label}{recovery?.sam_device ? ` · ${recovery.sam_device.toUpperCase()}` : ""}</dd>
            </>
          )}
          <dt className="text-muted">Tracked frames</dt><dd className="tabular">{Math.round(quality.detection_rate * 100)}%</dd>
          {recovery && (
            <>
              <dt className="text-muted">Recovered frames</dt><dd className="tabular">{recovery.recovered_frames}</dd>
              <dt className="text-muted">Unresolved gaps</dt><dd className="tabular">{recovery.unresolved_gaps.length}</dd>
            </>
          )}
          {recovery?.jump_check && recovery.jump_check.breaks.length > 0 && (
            <>
              <dt className="text-muted">Mask jumps re-checked</dt>
              <dd className="tabular" data-testid={`jump-check-${side}`} title="Sudden mask jumps, judged against the last trusted mask; re-trusted after a stable mask that looks like your dancer">
                {recovery.jump_check.reacquisitions.length}/{recovery.jump_check.breaks.length} re-trusted
              </dd>
            </>
          )}
          {gate && (
            <>
              <dt className="text-muted">Identity re-checks</dt>
              <dd className="tabular" title="Times the dancer was verified again after leaving, being hidden or a mask jump">{gate.reacquisitions.length}</dd>
              <dt className="text-muted">Unverified frames</dt>
              <dd className="tabular" title="Kept as gaps: the mask could not be confirmed as your selected dancer">{gate.blocked_frames}</dd>
            </>
          )}
        </dl>
      ) : <p className="text-xs text-muted">{analysis ? "Tracking details unavailable." : "Loading tracking details…"}</p>}
      {run?.fallbackReason && (
        <p className="mt-2 text-[11px] text-muted" data-testid={`tracker-fallback-${side}`}>{run.fallbackReason}</p>
      )}
      {gate && gate.anchor_requests.length > 0 && (
        <ul className="mt-2 space-y-1 text-[11px] text-warn" data-testid={`anchor-request-${side}`}>
          {gate.anchor_requests.map((r) => (
            <li key={r.start_s}>
              {formatTime(r.start_s)}–{formatTime(r.end_s)}: {r.reason}. Select that striped gap on the timeline and draw the
              dancer (Fix tracking here).
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}


function ProgressView({ cmp }: { cmp: ComparisonDetail }) {
  const ref = useAnalysis(cmp.reference_analysis_id);
  const perf = useAnalysis(cmp.performance_analysis_id);
  return (
    <Card data-testid="comparison-progress">
      <CardHeader title="Analyzing and comparing" subtitle="Real pose estimation runs on this computer's CPU; this page updates live." />
      <CardBody className="space-y-5">
        {[
          { label: "Reference pose analysis", a: ref.data },
          { label: "Performance pose analysis", a: perf.data },
        ].map(({ label, a }) => (
          <div key={label}>
            <p className="mb-1.5 text-xs font-medium text-muted">
              {label}
              {isThorough(a) ? " · thorough (every frame, then recovery of weak spans)" : ""}{" "}
              {a?.status === "completed" && (
                <><span>{poseRunLabel(a)} </span><Badge tone="ok">{a.cached ? "cached" : "done"}</Badge></>
              )}
            </p>
            {a && a.status !== "completed" ? <JobProgress jobId={a.job_id} fallbackLabel="Waiting…" /> : !a ? <Spinner /> : null}
            {a?.status === "failed" && <p className="text-xs text-bad">{a.error} {a.error_hint}</p>}
          </div>
        ))}
        <div>
          <p className="mb-1.5 text-xs font-medium text-muted">Alignment and comparison</p>
          <JobProgress jobId={cmp.job_id} fallbackLabel="Waiting for both pose analyses…" />
        </div>
      </CardBody>
    </Card>
  );
}

function FailedView({ cmp, projectId }: { cmp: ComparisonDetail; projectId: string }) {
  const create = useCreateComparison(projectId);
  const navigate = useNavigate();
  const ref = useAnalysis(cmp.reference_analysis_id).data;
  const thorough = isThorough(ref);
  const canRerun = !!ref && !!cmp.reference_video_id && !!cmp.performance_video_id;
  const rerun = (analysis: AnalysisCreate) => {
    if (!cmp.reference_video_id || !cmp.performance_video_id) return;
    create.mutate(
      { reference_video_id: cmp.reference_video_id, performance_video_id: cmp.performance_video_id, analysis, options: cmp.options, label: cmp.label },
      { onSuccess: (c) => navigate(`/projects/${projectId}/compare/${c.id}`) },
    );
  };
  return (
    <Card data-testid="comparison-failed">
      <CardHeader title={`Comparison ${cmp.status}`} />
      <CardBody className="space-y-3">
        <ErrorBanner error={new Error(`${cmp.error ?? "The comparison did not finish."}${cmp.error_hint ? ` — ${cmp.error_hint}` : ""}`)} />
        <div className="flex gap-2">
          {canRerun && (
            <Button
              variant="primary"
              icon={<RotateCcw className="size-4" />}
              loading={create.isPending}
              onClick={() => rerun({
                mode: thorough ? "thorough" : "standard",
                variant: typeof ref.config.variant === "string" ? ref.config.variant : undefined,
              })}
            >
              Run again
            </Button>
          )}
          {canRerun && thorough && (
            <Button variant="secondary" loading={create.isPending} onClick={() => rerun({ mode: "standard", variant: "full" })}>
              Run Standard Analysis
            </Button>
          )}
          <Link to={`/projects/${projectId}`}>
            <Button variant="ghost">Back to project</Button>
          </Link>
        </div>
        {create.isError && <ErrorBanner error={create.error} />}
      </CardBody>
    </Card>
  );
}

function StudioColumn({
  side,
  label,
  expanded,
  onToggleExpand,
  aside,
  children,
}: {
  side: PairSide;
  label: string;
  expanded: boolean;
  onToggleExpand: () => void;
  aside?: React.ReactNode;
  children: React.ReactNode;
}) {
  return (
    <div className="relative min-w-0" data-testid={`studio-column-${side}`}>
      {children}
      <div className="pointer-events-none absolute inset-x-0 top-0 z-10 flex items-start justify-between gap-3 p-2.5 sm:p-3">
        <span
          className={cn(
            "min-w-0 truncate rounded-md px-2.5 py-1 text-xs font-semibold text-black",
            side === "reference" ? "bg-ref" : "bg-perf",
          )}
          title={label}
        >
          {side === "reference" ? "Reference" : "Your take"}
        </span>
        <IconButton
          label={expanded ? "Collapse video" : "Expand video"}
          size="sm"
          className="pointer-events-auto shrink-0 border border-white/20 bg-black/75 text-white hover:bg-black/90"
          data-testid={`expand-${side}`}
          aria-pressed={expanded}
          icon={expanded ? <Minimize2 className="size-3.5" /> : <Maximize2 className="size-3.5" />}
          onClick={onToggleExpand}
        />
      </div>
      {aside && (
        <div className="mt-1.5 flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1 px-0.5">
          <span className="max-w-full truncate text-xs text-muted" title={label}>{label}</span>
          {aside}
        </div>
      )}
    </div>
  );
}

function ComparisonHeading({
  cmp, projectId, projectName, onDelete, onUpload,
}: {
  cmp?: ComparisonDetail;
  projectId: string;
  projectName: string;
  onDelete?: () => void;
  onUpload?: () => void;
}) {
  return (
    <PageHeader
      breadcrumb={
        <>
          <Link to="/" className="hover:text-text">Projects</Link>{" / "}
          <Link to={`/projects/${projectId}`} className="hover:text-text">{projectName}</Link>
        </>
      }
      title="Comparison Studio"
      subtitle={cmp ? [cmp.label, formatDateTime(cmp.created_at)].filter(Boolean).join(" · ") : undefined}
      actions={
        <>
          <Link to={`/projects/${projectId}`} className="rounded-md px-2 py-1.5 text-xs text-muted hover:bg-surface-2 hover:text-text">
            Back to project
          </Link>
          {onUpload && <Button size="sm" variant="secondary" icon={<Upload className="size-3.5" />} onClick={onUpload}>Upload another take</Button>}
          {onDelete && <IconButton label="Delete comparison" icon={<Trash2 className="size-4" />} onClick={onDelete} />}
        </>
      }
    />
  );
}


function Studio({ cmp, result, projectName, onDelete }: {
  cmp: ComparisonDetail;
  result: ComparisonResult;
  projectName: string;
  onDelete: () => void;
}) {
  const [search, setSearch] = useSearchParams();
  const refVideo = useVideo(cmp.reference_video_id);
  const perfVideo = useVideo(cmp.performance_video_id);
  const refPoses = usePoseData(cmp.reference_analysis_id, { include_3d: false });
  const perfPoses = usePoseData(cmp.performance_analysis_id, { include_3d: false });
  const master = useRef<VideoPlayerHandle>(null);
  const follower = useRef<VideoPlayerHandle>(null);
  const newTakeInput = useRef<HTMLInputElement>(null);
  const [tab, setTab] = useState<StudioTab>("coaching");
  const [visited, setVisited] = useState<ReadonlySet<StudioTab>>(() => new Set(["coaching"]));
  const selectTab = useCallback((next: StudioTab) => {
    setTab(next);
    setVisited((previous) => previous.has(next) ? previous : new Set([...previous, next]));
  }, []);
  const [masterTS, setMasterTS] = useState<TimeSource | null>(null);
  const [followerTS, setFollowerTS] = useState<TimeSource | null>(null);
  const [rate, setRate] = useState(1);
  const [loop, setLoop] = useState<LoopRange | null>(null);
  const [loopOn, setLoopOn] = useState(false);
  const [selected, setSelected] = useState<string | null>(search.get("finding"));
  const rateBeforeFinding = useRef<number | null>(null);
  const [showSkeletons, setShowSkeletons] = useState(true);
  const [perfMirrored, setPerfMirrored] = useState(false);
  const [expanded, setExpanded] = useState<PairSide | null>(null);
  const [syncMode, setSyncMode] = useState<SyncMode>("matched");
  // Manual music sync: a previewed (unsaved) offset drives playback; while marking a beat the two
  // clips are unlinked so each can be moved to the beat on its own.
  const [previewOffset, setPreviewOffset] = useState<number | null>(null);
  const [fix, setFix] = useState<FixTarget | null>(null);
  const [fixDraft, setFixDraft] = useState<FixDraft | null>(null);
  const [marking, setMarking] = useState(false);
  useEffect(() => setPreviewOffset(null), [result]);
  // Ambiguous music: preview the strongest audio candidate (not saved) until the user confirms one.
  const autoPreviewed = useRef<ComparisonResult | null>(null);
  useEffect(() => {
    if (autoPreviewed.current === result) return;
    autoPreviewed.current = result;
    const t = result.summary.timing;
    const best = t.audio_candidates?.[0];
    if (t.needs_confirmation && best && !cmp.pending_realign) setPreviewOffset(best.offset_s);
  }, [result, cmp.pending_realign]);
  const maps = useMemo(() => alignmentMappings(result.alignment), [result.alignment]);
  const previewMap = useMemo(
    () => (previewOffset === null ? null : offsetMapping(previewOffset, refVideo.data?.duration_s ?? 0)),
    [previewOffset, refVideo.data?.duration_s],
  );
  const mapping = previewMap ?? (syncMode === "realtime" ? maps.realtime : null) ?? maps.matched;
  const mapRefToPerf = useCallback((t: number) => (mapping ? mapping.map(t) : t), [mapping]);
  const time = usePlayerTime(master);
  usePlayerShortcuts(master);
  useSyncedFollower(master, follower, marking ? null : mapping, perfVideo.data?.fps ?? 30, rate);
  const refTimes = result.alignment.ref_times_s;
  const range = useMemo<[number, number]>(
    () => (refTimes.length > 1 ? [refTimes[0], refTimes[refTimes.length - 1]] : [0, refVideo.data?.duration_s ?? 0]),
    [refTimes, refVideo.data?.duration_s],
  );
  const loopRange = loop ?? { start: range[0], end: range[1] };

  useEffect(() => {
    const id = requestAnimationFrame(() => {
      setMasterTS(master.current?.timeSource ?? null);
      setFollowerTS(follower.current?.timeSource ?? null);
    });
    return () => cancelAnimationFrame(id);
  }, [refVideo.data, perfVideo.data]);

  useEffect(() => {
    if (!expanded) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setExpanded(null);
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [expanded]);

  const replay = useCallback((f: Finding) => {
    rateBeforeFinding.current ??= rate;
    setSelected(f.id);
    setLoop({ start: f.practice.ref_start_s, end: f.practice.ref_end_s });
    setLoopOn(true);
    setRate(f.practice.playback_rate);
    const p = master.current;
    if (!p) return;
    p.seek(f.practice.ref_start_s);
    void p.play().catch(() => undefined);
  }, [rate]);

  const clearFinding = () => {
    setSelected(null);
    setLoop(null);
    setLoopOn(false);
    if (rateBeforeFinding.current !== null) {
      setRate(rateBeforeFinding.current);
      rateBeforeFinding.current = null;
    }
    if (search.has("finding")) {
      const next = new URLSearchParams(search);
      next.delete("finding");
      setSearch(next, { replace: true });
    }
  };

  /** Loop a reference-time moment in both clips (Try this next without a finding, take comparison). */
  const replayMoment = useCallback((m: ReplayMoment) => {
    rateBeforeFinding.current = null;
    setSelected(null);
    setLoop({ start: m.start, end: m.end });
    setLoopOn(true);
    setRate(m.rate);
    const p = master.current;
    if (!p) return;
    p.seek(m.start);
    void p.play().catch(() => undefined);
  }, []);

  /** "Fix tracking here": unlink the clips and put the affected video just before the gap. */
  const openFix = useCallback(
    (side: "reference" | "performance", a: number, b: number) => {
      const start = side === "reference" ? a : mapRefToPerf(a);
      const end = side === "reference" ? b : mapRefToPerf(b);
      selectTab("tracking");
      setFix({ side, refStart: a, refEnd: b, start, end });
      setFixDraft(null);
      setPreviewOffset(null);
      setMarking(true);
      master.current?.pause();
      follower.current?.pause();
      const player = side === "reference" ? master : follower;
      window.setTimeout(() => player.current?.seek(Math.max(0, start - 0.15)), 60);
    },
    [mapRefToPerf, selectTab],
  );
  const fixDrawing = (side: "reference" | "performance") =>
    fix?.side === side && !cmp.pending_realign ? (
      <BoxDrawLayer
        draft={fixDraft?.box ?? null}
        onDraft={(box) => setFixDraft({ box, time_s: (side === "reference" ? master : follower).current?.getTime() ?? 0 })}
      />
    ) : null;

  // 8-count sections: when the music sync is confirmed (or independently reliable), your video is
  // placed by the music clock, otherwise by matched movement.
  const musicConfirmed = result.summary.timing.available && !!maps.realtime;
  const seekSection = useCallback(
    (start: number) => {
      if (musicConfirmed) {
        setPreviewOffset(null);
        setSyncMode("realtime");
      }
      master.current?.pause();
      master.current?.seek(start);
    },
    [musicConfirmed],
  );
  const loopSection = useCallback(
    (start: number, end: number) => {
      if (musicConfirmed) {
        setPreviewOffset(null);
        setSyncMode("realtime");
      }
      rateBeforeFinding.current = null;
      setSelected(null);
      setLoop({ start, end });
      setLoopOn(true);
      master.current?.seek(start);
      void master.current?.play().catch(() => undefined);
    },
    [musicConfirmed],
  );

  // Initial position, once the reference can seek: a deep link (?finding=<id> or ?t=<seconds>,
  // reference time), else the start of the compared stretch — unless the user already moved it.
  const linked = useRef(false);
  useEffect(() => {
    if (linked.current || !refVideo.data) return;
    let raf = 0;
    const place = () => {
      const v = master.current?.video;
      if (!v || v.readyState < 1) {
        raf = requestAnimationFrame(place);
        return;
      }
      linked.current = true;
      const f = result.findings.find((x) => x.id === search.get("finding"));
      const t = Number(search.get("t"));
      if (f) master.current?.seek(f.ref_start_s);
      else if (Number.isFinite(t) && search.get("t")) master.current?.seek(t);
      else if (v.currentTime === 0 && v.paused) master.current?.seek(result.alignment.ref_times_s[0] ?? 0);
    };
    place();
    return () => cancelAnimationFrame(raf);
  }, [refVideo.data, result, search]);

  const startAnotherTake = () => {
    selectTab("coaching");
    if (newTakeInput.current && !newTakeInput.current.disabled) {
      newTakeInput.current.click();
      return;
    }
    requestAnimationFrame(() => document.getElementById("studio-new-take")?.scrollIntoView({ block: "nearest" }));
  };
  if (!refVideo.data || !perfVideo.data) {
    return (
      <>
        <ComparisonHeading cmp={cmp} projectId={cmp.project_id} projectName={projectName} onDelete={onDelete} />
        <Spinner />
      </>
    );
  }
  const highlight = result.findings.find((f) => f.id === selected)?.joints ?? [];
  // Finding joints use the reference's names. A mirrored comparison matched each reference limb with the
  // performer's opposite limb, so the performance overlay highlights the left/right-swapped joints.
  const perfHighlight = result.summary.mirror_used ? highlight.map(swapSide) : highlight;
  const toggle = (side: PairSide) => setExpanded((e) => (e === side ? null : side));
  const aspect = (v: { width: number | null; height: number | null }) => (v.width && v.height ? v.width / v.height : null);
  const aspects = [aspect(refVideo.data), aspect(perfVideo.data)] as const;
  const stageClass = cn(PAIR_STAGE_CLASS, !expanded && aspects.every((ratio) => (ratio ?? 0) >= 1.3) && "md:max-h-[44svh]");
  return (
    <>
      <ComparisonHeading cmp={cmp} projectId={cmp.project_id} projectName={projectName} onDelete={onDelete} onUpload={startAnotherTake} />
      <div className="space-y-4">
        <div className="space-y-3" data-testid="synced-players">
          <VideoPair
            aspects={[...aspects]}
            expanded={expanded}
            reference={
              <StudioColumn
                side="reference"
                label={refVideo.data.label}
                expanded={expanded === "reference"}
                onToggleExpand={() => toggle("reference")}
                aside={<TrackingBadge analysisId={cmp.reference_analysis_id} cmpId={cmp.id} side="reference" />}
              >
                <VideoPlayer
                  ref={master}
                  testId="player-reference"
                  src={api.mediaUrl(refVideo.data.id)}
                  fps={refVideo.data.fps}
                  rate={rate}
                  loop={loopRange}
                  loopEnabled={loopOn}
                  controls={false}
                  stageClassName={stageClass}
                  hud={<GapBadge data={refPoses.data} time={masterTS} />}
                >
                  {showSkeletons && refPoses.data && <PoseOverlay data={refPoses.data} color="--dv-ref" highlightJoints={highlight} estimate />}
                  {fixDrawing("reference")}
                </VideoPlayer>
              </StudioColumn>
            }
            performance={
              <StudioColumn
                side="performance"
                label={perfVideo.data.label}
                expanded={expanded === "performance"}
                onToggleExpand={() => toggle("performance")}
                aside={<TrackingBadge analysisId={cmp.performance_analysis_id} cmpId={cmp.id} side="performance" />}
              >
                <VideoPlayer
                  ref={follower}
                  testId="player-performance"
                  src={api.mediaUrl(perfVideo.data.id)}
                  fps={perfVideo.data.fps}
                  controls={false}
                  muted={tab !== "music" || (!marking && previewOffset === null)}
                  mirrored={perfMirrored}
                  stageClassName={stageClass}
                  hud={<GapBadge data={perfPoses.data} time={followerTS} />}
                >
                  {showSkeletons && perfPoses.data && <PoseOverlay data={perfPoses.data} color="--dv-perf" highlightJoints={perfHighlight} estimate />}
                  {fixDrawing("performance")}
                </VideoPlayer>
              </StudioColumn>
            }
          />
          <SharedTransport
            master={master}
            refFps={refVideo.data.fps ?? 30}
            perfFps={perfVideo.data.fps ?? 30}
            mapping={mapping}
            range={range}
            rate={rate}
            onRateChange={setRate}
            loop={loopRange}
            loopOn={loopOn}
            onLoopOnChange={setLoopOn}
            perfMirrored={perfMirrored}
            onPerfMirroredChange={setPerfMirrored}
            syncMode={syncMode}
            onSyncModeChange={(mode) => {
              setPreviewOffset(null);
              setSyncMode(mode);
            }}
            realtimeAvailable={!!maps.realtime}
            extra={
              <>
                {selected !== null && (
                  <Button size="xs" variant="ghost" icon={<X className="size-3" />} onClick={clearFinding} title="Return to the full comparison">
                    Clear selection
                  </Button>
                )}
                <Button size="xs" variant={showSkeletons ? "subtle" : "ghost"} aria-pressed={showSkeletons} onClick={() => setShowSkeletons(!showSkeletons)}>
                  Pose overlays
                </Button>
              </>
            }
          />
          <div className="flex flex-wrap items-center gap-2 px-0.5 text-xs text-muted">
            <span data-testid="sync-note">
              {marking
                ? "The videos are unlinked: move each one to the same beat."
                : previewOffset !== null
                  ? "Previewing your offset: your video follows the music clock it implies (not saved)."
                  : syncMode === "realtime" && maps.realtime
                    ? "Your video follows the music clock: where you should be if on tempo."
                    : `Your video follows the reference by matched movement${result.summary.mirror_used ? " (compared mirrored)" : ""}.`}
            </span>
            {result.summary.timing.needs_confirmation && tab !== "music" && (
              <Button size="xs" variant="subtle" onClick={() => selectTab("music")}>Confirm music sync</Button>
            )}
            {loop && loopOn && (
              <Badge tone="accent">
                Looping {formatTime(loop.start)}–{formatTime(loop.end)} at {rate}×
              </Badge>
            )}
            {(refPoses.isError || perfPoses.isError) && <span className="text-bad">Pose data could not be loaded.</span>}
          </div>
        </div>
        {fix && (
          <FixTrackingPanel
            cmp={cmp}
            target={fix}
            player={fix.side === "reference" ? master : follower}
            draft={fixDraft}
            onClose={() => {
              setFix(null);
              setFixDraft(null);
              setMarking(false);
            }}
            onSubmitted={() => setMarking(false)}
          />
        )}
        <Card className="min-w-0 space-y-3 rounded-lg p-3 sm:p-4" data-testid="studio-timeline">
          <CountsLane
            comparisonId={cmp.id}
            result={result}
            time={time}
            refFps={refVideo.data.fps ?? 30}
            musicConfirmed={musicConfirmed}
            loop={loopOn ? loopRange : undefined}
            onSeekSection={seekSection}
            onLoopSection={loopSection}
            onReplayFinding={replay}
          />
          <Timeline
            series={result.series}
            findings={result.findings}
            unreliable={result.alignment.unreliable_sections}
            refPoses={refPoses.data}
            perfPoses={perfPoses.data}
            mapRefToPerf={mapRefToPerf}
            time={time}
            onSeek={(t) => master.current?.seek(t)}
            timingAvailable={result.summary.timing.available}
            selectedFinding={selected}
            onSelectFinding={replay}
            onGapClick={openFix}
            compact={tab !== "measurements"}
          />
        </Card>
        <div className="space-y-3" data-testid="studio-tools">
          <div role="tablist" aria-label="Comparison tools" className="flex items-stretch gap-1 overflow-x-auto border-b border-border">
            {STUDIO_TABS.map(([id, label], index) => (
              <button
                key={id}
                id={`studio-tab-${id}`}
                type="button"
                role="tab"
                aria-controls={`studio-panel-${id}`}
                aria-selected={tab === id}
                tabIndex={tab === id ? 0 : -1}
                onClick={() => selectTab(id)}
                onKeyDown={(event) => {
                  const total = STUDIO_TABS.length;
                  const nextIndex = event.key === "ArrowRight" ? (index + 1) % total
                    : event.key === "ArrowLeft" ? (index - 1 + total) % total
                      : event.key === "Home" ? 0 : event.key === "End" ? total - 1 : -1;
                  if (nextIndex < 0) return;
                  event.preventDefault();
                  event.stopPropagation();
                  const next = STUDIO_TABS[nextIndex][0];
                  selectTab(next);
                  document.getElementById(`studio-tab-${next}`)?.focus();
                }}
                className={cn(
                  "shrink-0 rounded-t-md border-b-2 px-3 py-2.5 text-sm font-medium transition-colors sm:px-4",
                  tab === id ? "border-info bg-surface text-text" : "border-transparent text-muted hover:bg-surface hover:text-text",
                )}
              >
                {label}
              </button>
            ))}
          </div>
          <div id="studio-panel-coaching" role="tabpanel" aria-labelledby="studio-tab-coaching" hidden={tab !== "coaching"} className="space-y-3">
            <TryNextCard result={result} onReplayFinding={replay} onReplayMoment={replayMoment} />
            <div className="grid gap-3 xl:grid-cols-[minmax(0,1fr)_minmax(22rem,0.6fr)]">
              <FindingsPanel findings={result.findings} selected={selected} onReplay={replay} />
              <div id="studio-new-take" className="space-y-3">
                {cmp.options.baseline && <TakeComparisonCard cmp={cmp} onReplayMoment={replayMoment} />}
                <AnotherTakeCard cmp={cmp} result={result} referenceLabel={refVideo.data.label} inputRef={newTakeInput} />
              </div>
            </div>
          </div>
          <div id="studio-panel-music" role="tabpanel" aria-labelledby="studio-tab-music" hidden={tab !== "music"}>
            {visited.has("music") && (
              <BeatSyncPanel
                cmp={cmp}
                result={result}
                master={master}
                follower={follower}
                perfFps={perfVideo.data.fps ?? 30}
                preview={previewOffset}
                onPreview={setPreviewOffset}
                marking={marking}
                onMarking={setMarking}
              />
            )}
          </div>
          <div id="studio-panel-tracking" role="tabpanel" aria-labelledby="studio-tab-tracking" hidden={tab !== "tracking"}>
            <Card className="space-y-3 rounded-lg p-4">
              <h2 className="text-sm font-semibold">Pose tracking</h2>
              <div className="grid gap-3 sm:grid-cols-2">
                <TrackingDetails analysisId={cmp.reference_analysis_id} side="reference" />
                <TrackingDetails analysisId={cmp.performance_analysis_id} side="performance" />
              </div>
              <p className="text-xs text-muted">Select a striped gap on the timeline to fix tracking.</p>
            </Card>
          </div>
          <div id="studio-panel-measurements" role="tabpanel" aria-labelledby="studio-tab-measurements" hidden={tab !== "measurements"} className="space-y-3">
            <SummaryCards summary={result.summary} />
            {visited.has("measurements") && <FeatureChart series={result.series} time={time} />}
          </div>
          <div id="studio-panel-precision" role="tabpanel" aria-labelledby="studio-tab-precision" hidden={tab !== "precision"}>
            {visited.has("precision") && <Precision3DPanel cmp={cmp} time={time} onLoop={loopSection} onSeek={(t) => master.current?.seek(t)} />}
          </div>
        </div>
      </div>
    </>
  );
}

export default function ComparisonStudioPage() {
  const { projectId = "", comparisonId = "" } = useParams();
  const navigate = useNavigate();
  const project = useProject(projectId);
  const { data: cmp, error, isLoading, refetch } = useComparison(comparisonId);
  const del = useDeleteComparison(projectId);
  const [confirm, setConfirm] = useState(false);

  return (
    <div className="mx-auto max-w-[1740px] px-3 py-4 sm:px-6 sm:py-5">
      {!(cmp?.status === "completed" && cmp.result) && (
        <ComparisonHeading
          cmp={cmp}
          projectId={projectId}
          projectName={project.data?.name ?? "Project"}
          onDelete={cmp ? () => setConfirm(true) : undefined}
        />
      )}
      {isLoading && <Spinner />}
      {error && (
        <div className="space-y-3">
          {/* A missing comparison stays missing: offer the way back instead of a pointless retry. */}
          <ErrorBanner
            error={error}
            title="Could not load this comparison"
            onRetry={error instanceof ApiError && error.status === 404 ? undefined : () => void refetch()}
          />
          <Link to={`/projects/${projectId}`}>
            <Button variant="secondary" icon={<ArrowLeft className="size-4" />}>
              Back to project
            </Button>
          </Link>
        </div>
      )}
      {cmp && isActive(cmp.status) && <ProgressView cmp={cmp} />}
      {cmp && !isActive(cmp.status) && (cmp.status !== "completed" || !cmp.result) && <FailedView cmp={cmp} projectId={projectId} />}
      {cmp && cmp.status === "completed" && cmp.result && (
        <Studio key={cmp.id} cmp={cmp} result={cmp.result} projectName={project.data?.name ?? "Project"} onDelete={() => setConfirm(true)} />
      )}
      <ConfirmDialog
        open={confirm}
        onClose={() => setConfirm(false)}
        title="Delete this comparison?"
        description="The saved result is deleted. Videos and pose analyses are kept."
        confirmLabel="Delete"
        danger
        loading={del.isPending}
        onConfirm={() => del.mutate(comparisonId, { onSuccess: () => navigate(`/projects/${projectId}`) })}
      />
    </div>
  );
}
