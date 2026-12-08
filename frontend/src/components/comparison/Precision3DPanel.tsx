/**
 * Precision 3D (opt-in): Thorough + Heavy pose analysis of both videos, then an *estimated*
 * single-camera 3D comparison at each count on the confirmed music clock. Shows ONE correction
 * (count, body part, direction, loop), a synchronized 3D replay of both dancers from a common
 * virtual angle (follows the video playhead), and which metrics are reliable enough for numbers.
 * The 2D feedback elsewhere on the page stays in place whatever 3D says.
 */
import { Box, Play, Repeat, RotateCcw } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { JobProgress } from "@/components/project/JobProgress";
import { Badge, Button, Callout, Card, SegmentedControl, cn } from "@/components/ui";
import { resolveColor } from "@/components/video/PoseOverlay";
import { usePrecision3D, useStartPrecision3D } from "@/hooks/queries";
import { useJob } from "@/hooks/useJobs";
import { formatTime } from "@/lib/format";
import { VIEW_PRESETS, metricCell, metricJoints, project, sampleIndexAt, type Vec3 } from "@/lib/precision3d";
import { errorMessage } from "@/services/http";
import { isActive, type ComparisonDetail, type Correction3D, type Engine3D, type Precision3DResult, type Side3D } from "@/types/api";

const FLOOR_Y = -0.68; // feet level in body-height units (hip origin)
type Frame = (number[] | null)[] | null;
type Layout = "side" | "overlay";

function drawSkeleton(
  ctx: CanvasRenderingContext2D,
  frame: Frame,
  bones: number[][],
  view: { az: number; el: number; cx: number; cy: number; scale: number; dx: number },
  color: string,
  highlight: Set<number>,
  highlightColor: string,
  neck: readonly number[] = [],
) {
  const pts = new Map<number, Vec3>();
  frame?.forEach((p, j) => {
    if (p) pts.set(j, project([p[0] + view.dx, p[1], p[2]] as unknown as Vec3, view.az, view.el));
  });
  const sx = (p: Vec3) => view.cx + p[0] * view.scale;
  const sy = (p: Vec3) => view.cy - p[1] * view.scale;
  // far bones first
  const order = bones
    .map(([a, b]) => ({ a, b, d: ((pts.get(a)?.[2] ?? 0) + (pts.get(b)?.[2] ?? 0)) / 2 }))
    .filter(({ a, b }) => pts.has(a) && pts.has(b))
    .sort((u, v) => u.d - v.d);
  for (const { a, b, d } of order) {
    const pa = pts.get(a)!;
    const pb = pts.get(b)!;
    const hi = highlight.has(a) && highlight.has(b);
    ctx.strokeStyle = hi ? highlightColor : color;
    ctx.globalAlpha = Math.max(0.45, Math.min(1, 0.75 + d * 0.6));
    ctx.lineWidth = (hi ? 5 : 3) * Math.max(0.7, Math.min(1.4, 1 + d * 0.5));
    ctx.beginPath();
    ctx.moveTo(sx(pa), sy(pa));
    ctx.lineTo(sx(pb), sy(pb));
    ctx.stroke();
  }
  ctx.globalAlpha = 1;
  // Display aid: a neck line from the shoulder midpoint to the ear midpoint (the skeleton has no neck joint).
  const [ls, rs, le, re] = neck.map((j) => pts.get(j));
  if (ls && rs && le && re) {
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(sx([(ls[0] + rs[0]) / 2, (ls[1] + rs[1]) / 2, 0]), sy([(ls[0] + rs[0]) / 2, (ls[1] + rs[1]) / 2, 0]));
    ctx.lineTo(sx([(le[0] + re[0]) / 2, (le[1] + re[1]) / 2, 0]), sy([(le[0] + re[0]) / 2, (le[1] + re[1]) / 2, 0]));
    ctx.stroke();
  }
  for (const [j, p] of pts) {
    ctx.fillStyle = highlight.has(j) ? highlightColor : color;
    ctx.beginPath();
    ctx.arc(sx(p), sy(p), highlight.has(j) ? 4.5 : 3, 0, Math.PI * 2);
    ctx.fill();
  }
}

function drawFloor(ctx: CanvasRenderingContext2D, view: { az: number; el: number; cx: number; cy: number; scale: number; dx: number }, color: string) {
  ctx.strokeStyle = color;
  ctx.lineWidth = 1;
  ctx.globalAlpha = 0.6;
  for (let i = -2; i <= 2; i++) {
    for (const [p, q] of [
      [
        [view.dx + i * 0.15, FLOOR_Y, -0.3],
        [view.dx + i * 0.15, FLOOR_Y, 0.3],
      ],
      [
        [view.dx - 0.3, FLOOR_Y, i * 0.15],
        [view.dx + 0.3, FLOOR_Y, i * 0.15],
      ],
    ] as const) {
      const a = project(p as unknown as Vec3, view.az, view.el);
      const b = project(q as unknown as Vec3, view.az, view.el);
      ctx.beginPath();
      ctx.moveTo(view.cx + a[0] * view.scale, view.cy - a[1] * view.scale);
      ctx.lineTo(view.cx + b[0] * view.scale, view.cy - b[1] * view.scale);
      ctx.stroke();
    }
  }
  ctx.globalAlpha = 1;
}

/** Both dancers at the reference playhead (paired by the music clock), from one virtual camera. */
function Replay3DView({ res, time, focus }: { res: Precision3DResult; time: number; focus: Correction3D | null }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const box = useRef<HTMLDivElement>(null);
  const [az, setAz] = useState(VIEW_PRESETS[1].azimuth);
  const [el, setEl] = useState(VIEW_PRESETS[1].elevation);
  const [layout, setLayout] = useState<Layout>("side");
  const [width, setWidth] = useState(560);
  const rp = res.replay;
  const k = sampleIndexAt(rp.times_s, time);
  const inside = k >= 0 && Math.abs(rp.times_s[k] - time) <= 0.2;
  const index = useMemo(() => new Map(rp.joint_names.map((n, i) => [n, i])), [rp.joint_names]);
  const neck = useMemo(() => ["left_shoulder", "right_shoulder", "left_ear", "right_ear"].map((n) => index.get(n) ?? -1), [index]);
  const focusOn = !!focus && time >= focus.ref_start_s - 0.05 && time <= focus.ref_end_s + 0.05;
  const highlight = useMemo(
    () => new Set(focusOn && focus ? metricJoints(focus.metric).map((n) => index.get(n) ?? -1) : []),
    [focusOn, focus, index],
  );

  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setWidth(Math.max(240, Math.round(el.clientWidth))));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    const c = canvas.current;
    const ctx = c?.getContext("2d");
    if (!c || !ctx) return;
    const H = Math.round(Math.min(360, Math.max(220, width * 0.55)));
    const dpr = window.devicePixelRatio || 1;
    c.width = width * dpr;
    c.height = H * dpr;
    c.style.width = `${width}px`;
    c.style.height = `${H}px`;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, H);
    const scale = Math.min(H / 1.65, layout === "side" ? width / 2.6 : width / 1.6);
    const base = { az, el, cx: width / 2, cy: H * 0.5, scale };
    const border = resolveColor("--dv-border-strong");
    const hiColor = resolveColor("--dv-warn");
    const sides: { frame: Frame; color: string; dx: number }[] = [
      { frame: inside ? (rp.reference[k] as Frame) : null, color: resolveColor("--dv-ref"), dx: layout === "side" ? -0.62 : 0 },
      { frame: inside ? (rp.performance[k] as Frame) : null, color: resolveColor("--dv-perf"), dx: layout === "side" ? 0.62 : 0 },
    ];
    // Side by side: each dancer on their own floor patch; the camera turns around each one.
    for (const s of sides) {
      const v = layout === "side" ? { ...base, dx: 0, cx: base.cx + s.dx * scale } : { ...base, dx: 0 };
      drawFloor(ctx, v, border);
      if (s.frame) drawSkeleton(ctx, s.frame, rp.bones, v, s.color, highlight, hiColor, neck);
      else {
        ctx.fillStyle = resolveColor("--dv-faint");
        ctx.font = "12px system-ui, sans-serif";
        ctx.textAlign = "center";
        ctx.fillText(inside ? "no reliable 3D pose" : "outside the compared stretch", v.cx, base.cy);
      }
    }
  }, [width, az, el, layout, k, inside, rp, highlight, neck]);

  const drag = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const x0 = e.clientX;
    const y0 = e.clientY;
    const a0 = az;
    const e0 = el;
    e.currentTarget.setPointerCapture(e.pointerId);
    const move = (ev: PointerEvent) => {
      setAz(Math.round(((a0 + (ev.clientX - x0) * 0.6 + 540) % 360) - 180));
      setEl(Math.round(Math.max(-10, Math.min(85, e0 + (ev.clientY - y0) * 0.4))));
    };
    const up = () => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
  };

  return (
    <div className="space-y-2" data-testid="p3d-replay" data-sample={k} data-azimuth={az}>
      <div className="flex flex-wrap items-center gap-2 text-xs">
        <span className="font-medium">3D replay</span>
        <span className="flex items-center gap-1 text-muted">
          <span className="inline-block size-2 rounded-full bg-ref" /> reference
          <span className="ml-2 inline-block size-2 rounded-full bg-perf" /> you{res.mirror_used ? " (mirrored, as compared)" : ""}
        </span>
        <span className="tabular text-faint" data-testid="p3d-replay-time">
          {inside ? `${formatTime(rp.times_s[k])} · you ${formatTime(rp.perf_times_s[k])} (music clock)` : "move the playhead into the compared stretch"}
        </span>
        <div className="ml-auto flex flex-wrap items-center gap-1.5">
          {VIEW_PRESETS.map((p) => (
            <Button
              key={p.label}
              size="xs"
              variant={az === p.azimuth && el === p.elevation ? "subtle" : "ghost"}
              onClick={() => {
                setAz(p.azimuth);
                setEl(p.elevation);
              }}
              data-testid={`p3d-view-${p.label}`}
            >
              {p.label}
            </Button>
          ))}
          <SegmentedControl
            size="xs"
            value={layout}
            onChange={setLayout}
            options={[
              { value: "side", label: "Side by side" },
              { value: "overlay", label: "Overlay" },
            ]}
          />
        </div>
      </div>
      <div ref={box} className="w-full overflow-hidden rounded-lg border border-border bg-surface-2">
        <canvas ref={canvas} className="block cursor-grab touch-none active:cursor-grabbing" onPointerDown={drag} aria-label="3D replay of both dancers" />
      </div>
      <p className="text-[11px] text-faint">
        Drag to turn the virtual camera. Both dancers are turned to face it by their own average facing direction and scaled to one body height; the
        highlighted joints are the correction's body part at its count. Estimated from one camera per video.
      </p>
    </div>
  );
}

/** One video's Thorough + Heavy analysis while Precision 3D waits for it (finished/reused = ready). */
function AnalysisRow({ side, jobId }: { side: string; jobId: string | null | undefined }) {
  const job = useJob(jobId);
  const who = side === "reference" ? "Reference" : "Your video";
  if (!job || job.status === "completed")
    return (
      <p className="text-xs text-faint" data-testid={`p3d-analysis-${side}`} data-status="ready">
        {who}: Thorough + Heavy pose analysis ready
      </p>
    );
  return (
    <div className="space-y-0.5" data-testid={`p3d-analysis-${side}`} data-status={job.status}>
      <p className="text-xs text-faint">{who}: Thorough + Heavy pose analysis</p>
      <JobProgress jobId={jobId} cancellable={false} compact />
    </div>
  );
}

function SideLine({ name, s }: { name: string; s: Side3D }) {
  const pct = (v: number) => `${Math.round(v * 100)}%`;
  return (
    <li data-testid={`p3d-side-${name}`}>
      <span className="font-medium text-text">{name === "reference" ? "Reference" : "You"}</span>: {s.guide === "sam3" ? "Thorough · SAM 3" : s.guide === "sam2" ? "Thorough · SAM 2" : "Thorough · tracker"},{" "}
      {s.view} view · pose in {pct(s.pose_fraction)} · all limbs in {pct(s.full_limbs_fraction)} · knees {pct(s.joint_coverage.left_knee ?? 0)}/
      {pct(s.joint_coverage.right_knee ?? 0)} · ankles {pct(s.joint_coverage.left_ankle ?? 0)}/{pct(s.joint_coverage.right_ankle ?? 0)}
      {s.identity_uncertain_fraction > 0 && <> · identity uncertain {pct(s.identity_uncertain_fraction)}</>}
      {" "}· flip test on {pct(s.flip_matched_fraction)} of frames
      {s.motion_cached && <> · reused</>}
    </li>
  );
}

export function Precision3DPanel({
  cmp,
  time,
  onLoop,
  onSeek,
}: {
  cmp: ComparisonDetail;
  /** Reference playhead (s). */
  time: number;
  onLoop: (start: number, end: number) => void;
  onSeek: (t: number) => void;
}) {
  const [engine, setEngine] = useState<Engine3D>("mediapipe");
  const q = usePrecision3D(cmp.id, engine);
  const start = useStartPrecision3D(cmp.id, engine);
  const state = q.data;
  const live = useJob(state?.job?.id);
  const job = live ?? state?.job ?? null;
  const active = isActive(job?.status);
  const res = state?.result ?? null;
  const [showAll, setShowAll] = useState(false);

  // Refresh the saved state when the job ends (progress itself comes live from the job store).
  const ended = job?.status;
  useEffect(() => {
    if (ended && !isActive(ended)) void q.refetch();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ended]);

  if (!state) return null;
  const failed = !!job && ["failed", "cancelled", "interrupted"].includes(job.status) && !active;
  const backends = state.backends ?? [];
  const gvhmr = backends.find((b) => b.id === "gvhmr");
  const engineMissing = engine === "gvhmr" && !gvhmr?.available;
  const blocked = !state.ready || engineMissing;
  const runLabel = res ? "Run again" : "Run Precision 3D";
  const c = res?.correction ?? null;
  const corrections = res?.corrections ?? [];

  return (
    <Card
      className="space-y-3 px-4 py-3"
      data-testid="precision3d"
      data-engine={engine}
      data-state={active ? "running" : res ? "done" : failed ? "failed" : "idle"}
    >
      <div className="flex flex-wrap items-center gap-2">
        <Box className="size-4 text-accent" />
        <p className="text-sm font-semibold">Precision 3D</p>
        <Badge tone="warn" title="Single-camera 3D: depth is estimated by the model, not measured">
          estimated 3D
        </Badge>
        <Badge>opt-in</Badge>
        <SegmentedControl
          size="xs"
          value={engine}
          onChange={setEngine}
          options={[
            { value: "mediapipe", label: "MediaPipe Heavy", title: "Per-frame 3D landmarks (fast)" },
            { value: "gvhmr", label: "GVHMR", title: "World-grounded SMPL-X motion (slow; runs in its own environment)" },
          ]}
        />
        <Button
          size="xs"
          variant={res ? "ghost" : "primary"}
          className="ml-auto"
          icon={res ? <RotateCcw className="size-3.5" /> : <Play className="size-3.5" />}
          disabled={blocked || active}
          loading={start.isPending}
          title={blocked ? (state.blocked_reason ?? undefined) : "Thorough + Heavy pose analysis of both videos, then the 3D comparison (several minutes)"}
          onClick={() => start.mutate()}
          data-testid="p3d-run"
        >
          {runLabel}
        </Button>
      </div>

      {engine === "gvhmr" && !res && !active && (
        <p className="text-sm text-muted" data-testid="p3d-gvhmr-note">
          Runs GVHMR (SIGGRAPH Asia 2024) in its own environment on the same frames and tracked dancer boxes as the Thorough analysis: ViTPose-H and
          HMR2 on the Mac GPU, the GVHMR network and SMPL-X on the CPU, plus the mirrored flip test. Expect several minutes per video on this
          computer; the reference is reused for later takes. Licensed for non-commercial research use.
        </p>
      )}
      {engineMissing && (
        <Callout tone="info" title="GVHMR is not set up" className="py-2">
          <span data-testid="p3d-engine-missing">
            {gvhmr?.blocker} Missing: {(gvhmr?.missing ?? []).join(", ")}
          </span>
        </Callout>
      )}
      {engine === "mediapipe" && !res && !active && (
        <p className="text-sm text-muted">
          Re-analyses both videos with Thorough tracking and the MediaPipe Heavy model (every frame, the same settings on both; the reference is reused for
          later takes), then compares knee bend, elbow extension, torso lean, landing depth, forward reach, step depth and torso/hip turn at each count on
          the music clock. It takes several minutes on this computer.
        </p>
      )}
      {!state.ready && (
        <Callout tone="info" title="Confirm the music sync first" className="py-2">
          <span data-testid="p3d-blocked">{state.blocked_reason}</span>
        </Callout>
      )}
      {start.error && <Callout tone="bad" title="Precision 3D could not start">{errorMessage(start.error)}</Callout>}

      {active && (
        <div className="space-y-2" data-testid="p3d-progress">
          {Object.entries(state.analysis_jobs ?? {}).map(([side, jid]) => (
            <AnalysisRow key={side} side={side} jobId={jid} />
          ))}
          <p className="text-xs text-faint">3D comparison</p>
          <JobProgress jobId={job?.id} fallbackLabel="Waiting for the pose analyses" />
        </div>
      )}
      {failed && job && (
        <Callout tone="bad" title={`Precision 3D ${job.status}`}>
          <span data-testid="p3d-error">
            {job.error ?? "The job did not finish."} {job.error_hint}
          </span>{" "}
          <Button size="xs" variant="secondary" disabled={blocked} onClick={() => start.mutate()} data-testid="p3d-retry">
            Try again
          </Button>
        </Callout>
      )}

      {res && (
        <>
          {(state.stale || state.counts_changed) && (
            <Callout tone="warn" className="py-2" title={state.stale ? "The music sync changed after this 3D result" : "The 8-count layout changed after this 3D result"}>
              Run Precision 3D again to pair and label the counts the new way.
            </Callout>
          )}
          {c ? (
            <div className="space-y-1.5 rounded-lg border border-accent/30 bg-accent-soft/40 px-3 py-2" data-testid="p3d-correction" data-metric={c.metric} data-direction={c.direction} data-count={c.count} data-section={c.section} data-reliability={c.reliability}>
              <div className="flex flex-wrap items-center gap-2 text-sm">
                <span className="font-semibold" data-testid="p3d-where">
                  {c.where}
                </span>
                <span className="text-muted">·</span>
                <span className="font-medium capitalize" data-testid="p3d-part">
                  {c.body_part}
                </span>
                <Badge tone={c.reliability === "numeric" ? "ok" : "neutral"} title={c.reliability === "numeric" ? "This metric is reliable enough for a number in these views (still an estimate)" : "Only the direction is reliable in these camera views"}>
                  {c.reliability === "numeric" ? "estimated amount" : "direction only"}
                </Badge>
                <Button size="xs" variant="primary" className="ml-auto" icon={<Repeat className="size-3.5" />} onClick={() => onLoop(c.loop_start_s, c.loop_end_s)} data-testid="p3d-loop">
                  Loop this count
                </Button>
              </div>
              <p className="text-sm" data-testid="p3d-action">
                <span className="font-medium">Do this:</span> {c.action.charAt(0).toUpperCase() + c.action.slice(1)}
                {c.difference !== null && c.difference !== undefined ? ` (about ${metricAmount(c)} different).` : "."}
              </p>
              <p className="text-xs text-muted">
                {c.label} at reference {formatTime(c.ref_start_s)}–{formatTime(c.ref_end_s)}; consistent in {Math.round(c.consistency * 100)}% of that count's
                moments
                {c.uncertainty !== null && c.uncertainty !== undefined && <> and larger than twice the model's own flip-test disagreement there</>}. Practise it
                looped at a slower speed, then record another take.
              </p>
            </div>
          ) : (
            <Callout tone="info" className="py-2" title="No 3D correction">
              <span data-testid="p3d-none">{res.no_correction_reason}</span> The 2D feedback on this page remains your guide.
            </Callout>
          )}
          {c && c.reliability !== "numeric" && (
            <p className="text-xs text-faint">3D gives only a direction here; keep using the 2D feedback (Try this next, findings) for amounts.</p>
          )}

          <Replay3DView res={res} time={time} focus={c} />

          <div className="grid gap-3 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
            <div className="space-y-1">
              <p className="text-xs font-medium">Measured in 3D (estimated)</p>
              <table className="w-full text-xs" data-testid="p3d-metrics">
                <tbody>
                  {res.metrics.map((m) => {
                    const cell = metricCell(m);
                    return (
                      <tr key={m.key} className="border-t border-border/60" data-key={m.key} data-reliability={m.reliability}>
                        <td className="py-1 pr-2">{m.label}</td>
                        <td className="py-1 pr-2">
                          <Badge tone={m.reliability === "numeric" ? "ok" : m.reliability === "direction" ? "neutral" : "warn"}>{m.reliability}</Badge>
                        </td>
                        <td className={cn("tabular py-1 text-right", m.reliability === "numeric" ? "text-text" : "text-faint")} title={cell.title}>
                          {cell.text}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
            <div className="space-y-2 text-xs text-muted">
              {corrections.length > 1 && (
                <div className="space-y-1">
                  <button type="button" className="text-accent hover:underline" onClick={() => setShowAll((v) => !v)} data-testid="p3d-more">
                    {showAll ? "Hide" : "Show"} {corrections.length - 1} other 3D difference{corrections.length > 2 ? "s" : ""}
                  </button>
                  {showAll && (
                    <ul className="space-y-1">
                      {corrections.slice(1).map((x) => (
                        <li key={`${x.metric}-${x.section}-${x.count}`}>
                          <button type="button" className="text-left hover:text-text" onClick={() => onSeek(x.ref_start_s)}>
                            {x.text}
                          </button>
                        </li>
                      ))}
                    </ul>
                  )}
                </div>
              )}
              <ul className="space-y-0.5">
                {Object.entries(res.sides).map(([name, s]) => (
                  <SideLine key={name} name={name} s={s} />
                ))}
              </ul>
              <p data-testid="p3d-floor">
                Floor travel ({res.engine === "gvhmr" ? "estimated" : "sideways, estimated"}): reference {res.floor.reference_travel_m ?? "—"} m, you{" "}
                {res.floor.performance_travel_m ?? "—"} m.{" "}
                {res.floor.note}
              </p>
              <p data-testid="p3d-model" data-engine={res.engine} data-model={String(res.model.id ?? "")}>
                Engine that ran: {String(res.model.name ?? res.model.id)} {engineDetail(res.model)} · music clock:{" "}
                {String(res.clock.offset_source ?? "")}
                {res.clock.confirmation ? ` (${String(res.clock.confirmation)})` : ""} · counts: {res.counts.source}
                {res.runtime_s.total !== undefined && <> · 3D step {res.runtime_s.total.toFixed(1)} s</>}
              </p>
              {res.warnings.map((w) => (
                <p key={w} className="text-warn">
                  {w}
                </p>
              ))}
            </div>
          </div>
        </>
      )}

      {backends.some((b) => !b.available) && (
        <details className="text-xs text-faint" data-testid="p3d-backends">
          <summary className="cursor-pointer">3D models on this computer</summary>
          <ul className="mt-1 space-y-1">
            {backends.map((b) => (
              <li key={b.id}>
                <span className={b.available ? "text-ok" : "text-muted"}>{b.available ? "✓" : "✗"}</span> {b.name}
                {!b.available && b.blocker && <> — {b.blocker}</>}
                {!b.available && b.missing.length > 0 && <span className="block pl-4">Missing: {b.missing.join(", ")}</span>}
              </li>
            ))}
          </ul>
        </details>
      )}
    </Card>
  );
}

/** What actually ran, from the engine's own record (devices, code commit, versions). */
function engineDetail(model: Record<string, unknown>): string {
  const devices = model.devices as Record<string, string> | undefined;
  const code = model.code as { commit?: string | null } | undefined;
  if (devices) {
    const where = Object.entries(devices)
      .map(([k, v]) => `${k} ${v}`)
      .join(", ");
    return `(code ${code?.commit ? code.commit.slice(0, 7) : "?"}; ${where}; camera ${String(model.camera ?? "?")})`;
  }
  return `(${String(model.variant ?? "")}, MediaPipe ${String(model.mediapipe_version ?? "?")})`;
}

function metricAmount(c: Correction3D): string {
  const v = Math.abs(c.difference ?? 0);
  if (c.unit === "deg") return `${v.toFixed(0)}°`;
  if (c.unit === "leg") return `${(v * 100).toFixed(0)}% of your leg length`;
  if (c.unit === "arm") return `${v.toFixed(2)} arm lengths`;
  return v.toFixed(2);
}
