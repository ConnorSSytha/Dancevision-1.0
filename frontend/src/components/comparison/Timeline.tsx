/**
 * Comparison timeline on the reference time axis: playhead (click/drag to seek), findings,
 * pose-coverage gaps for both videos, per-region difference strips and (when available) timing error.
 */
import { useId, useMemo, useRef } from "react";
import { formatTime } from "@/lib/format";
import { poseStatusAt } from "@/lib/pose";
import { REGION_LABEL } from "@/types/skeleton";
import type { BodyRegion, Finding, PoseData, TimeSeriesData, UnreliableSection } from "@/types/api";

const STRIPS: BodyRegion[] = ["left_arm", "right_arm", "left_leg", "right_leg", "torso"];
const SEVERITY_COLOR: Record<Finding["severity"], string> = {
  minor: "var(--dv-info)",
  moderate: "var(--dv-warn)",
  major: "var(--dv-bad)",
};

/** 0° -> ok green, 45°+ -> bad red (via warn). */
export function diffColor(deg: number): string {
  const x = Math.min(1, Math.max(0, deg / 45));
  if (x < 0.5) return `color-mix(in oklab, var(--dv-ok) ${100 - x * 200}%, var(--dv-warn))`;
  return `color-mix(in oklab, var(--dv-warn) ${200 - x * 200}%, var(--dv-bad))`;
}

/** Greedy interval partitioning: lane index per finding so overlapping findings stack. */
export function assignLanes(findings: Pick<Finding, "ref_start_s" | "ref_end_s">[], maxLanes = 4): number[] {
  const order = findings.map((_f, i) => i).sort((a, b) => findings[a].ref_start_s - findings[b].ref_start_s);
  const laneEnd: number[] = [];
  const lanes = new Array<number>(findings.length).fill(0);
  for (const i of order) {
    const f = findings[i];
    let lane = laneEnd.findIndex((end) => end <= f.ref_start_s);
    if (lane < 0) lane = laneEnd.length < maxLanes ? laneEnd.length : laneEnd.indexOf(Math.min(...laneEnd));
    laneEnd[lane] = Math.max(laneEnd[lane] ?? 0, f.ref_end_s);
    lanes[i] = lane;
  }
  return lanes;
}

/** Contiguous [start,end] spans (seconds) where `bad(t)` holds, sampled on `times`. */
export function spans(times: readonly number[], bad: (i: number) => boolean): [number, number][] {
  const out: [number, number][] = [];
  let start: number | null = null;
  const step = times.length > 1 ? times[1] - times[0] : 0;
  times.forEach((t, i) => {
    if (bad(i)) {
      if (start === null) start = t;
    } else if (start !== null) {
      out.push([start, t]);
      start = null;
    }
  });
  if (start !== null) out.push([start, times[times.length - 1] + step]);
  return out;
}

export function Timeline({
  series,
  findings,
  unreliable,
  refPoses,
  perfPoses,
  mapRefToPerf,
  time,
  onSeek,
  timingAvailable,
  selectedFinding,
  onSelectFinding,
  onGapClick,
  compact = false,
}: {
  series: TimeSeriesData;
  findings: Finding[];
  unreliable: UnreliableSection[];
  refPoses?: PoseData;
  perfPoses?: PoseData;
  mapRefToPerf: (t: number) => number;
  time: number;
  onSeek: (t: number) => void;
  timingAvailable: boolean;
  selectedFinding: string | null;
  onSelectFinding: (f: Finding) => void;
  /** A tracking gap was clicked ("Fix tracking here"); times are reference time. */
  onGapClick?: (side: "reference" | "performance", start: number, end: number) => void;
  compact?: boolean;
}) {
  const ref = useRef<SVGSVGElement>(null);
  const hatch = useId();
  const t0 = series.times_s[0] ?? 0;
  const t1 = series.times_s[series.times_s.length - 1] ?? 1;
  const W = 1000;
  const x = (t: number) => ((t - t0) / Math.max(1e-6, t1 - t0)) * W;
  const rowH = 14;
  const lanes = useMemo(() => assignLanes(findings), [findings]);
  const laneCount = compact ? 1 : Math.max(1, ...lanes.map((l) => l + 1));
  const laneH = 12;
  const findingRows = laneCount * laneH + 4;
  const top = 22;
  const gapTop = top + findingRows + 6;
  const stripTop = gapTop + 2 * rowH + 10;
  const timingTop = stripTop + STRIPS.length * rowH + 10;
  const H = compact ? stripTop : timingTop + (timingAvailable ? 46 : 0) + 4;

  const gaps = useMemo(() => {
    const statusAt = (p: PoseData | undefined, t: number) => (p ? poseStatusAt(p, t) : "tracked");
    const isGap = (s: string) => s === "lost" || s === "ambiguous" || s === "not_processed";
    return {
      ref: spans(series.times_s, (i) => isGap(statusAt(refPoses, series.times_s[i]))),
      perf: spans(series.times_s, (i) => isGap(statusAt(perfPoses, mapRefToPerf(series.times_s[i])))),
    };
  }, [series.times_s, refPoses, perfPoses, mapRefToPerf]);

  const seekFromEvent = (clientX: number) => {
    const box = ref.current?.getBoundingClientRect();
    if (!box) return;
    const ratio = Math.min(1, Math.max(0, (clientX - box.left) / box.width));
    onSeek(t0 + ratio * (t1 - t0));
  };

  const timingPath = useMemo(() => {
    if (!timingAvailable) return "";
    // Lift the pen at every missing value: nothing is drawn across spans where timing was not judged.
    const pts: string[] = [];
    let pen = false;
    series.timing_error_s.forEach((e, i) => {
      if (e === null || e === undefined) {
        pen = false;
        return;
      }
      const y = timingTop + 23 - Math.max(-0.5, Math.min(0.5, e)) * 40;
      pts.push(`${pen ? "L" : "M"}${x(series.times_s[i]).toFixed(1)},${y.toFixed(1)}`);
      pen = true;
    });
    return pts.join(" ");
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [series, timingAvailable, timingTop]);

  const ticks = useMemo(() => {
    const span = t1 - t0;
    const step = span > 60 ? 10 : span > 20 ? 5 : span > 8 ? 2 : 1;
    const out: number[] = [];
    for (let t = Math.ceil(t0 / step) * step; t <= t1; t += step) out.push(t);
    return out;
  }, [t0, t1]);

  return (
    <div className="space-y-1" data-testid="comparison-timeline">
      <svg
        ref={ref}
        viewBox={`0 0 ${W} ${H}`}
        preserveAspectRatio="none"
        className="h-auto w-full cursor-pointer touch-none select-none"
        style={{ height: H }}
        role="slider"
        aria-label="Comparison timeline (reference time)"
        aria-valuemin={t0}
        aria-valuemax={t1}
        aria-valuenow={time}
        onPointerDown={(e) => {
          e.currentTarget.setPointerCapture(e.pointerId);
          seekFromEvent(e.clientX);
        }}
        onPointerMove={(e) => e.buttons === 1 && seekFromEvent(e.clientX)}
      >
        <defs>
          <pattern id={hatch} width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <rect width="6" height="6" fill="var(--dv-bg)" />
            <line x1="0" y1="0" x2="0" y2="6" stroke="var(--dv-border-strong)" strokeWidth="2" />
          </pattern>
        </defs>
        {ticks.map((t) => (
          <g key={t}>
            <line x1={x(t)} x2={x(t)} y1={14} y2={H} stroke="var(--dv-border)" strokeWidth={1} vectorEffect="non-scaling-stroke" />
            <text x={x(t) + 3} y={11} fontSize={10} fill="var(--dv-faint)">
              {formatTime(t, false)}
            </text>
          </g>
        ))}
        {unreliable.map((u, i) => (
          <rect key={i} x={x(u.start_s)} width={Math.max(1, x(u.end_s) - x(u.start_s))} y={top} height={H - top} fill="var(--dv-faint)" opacity={0.12}>
            <title>{u.reason}</title>
          </rect>
        ))}
        {findings.map((f, i) => (
          <rect
            key={f.id}
            x={x(f.ref_start_s)}
            width={Math.max(3, x(f.ref_end_s) - x(f.ref_start_s))}
            y={top + 2 + (compact ? 0 : lanes[i]) * laneH}
            height={laneH - 3}
            rx={3}
            fill={SEVERITY_COLOR[f.severity]}
            opacity={f.suppressed ? 0.25 : selectedFinding === f.id ? 1 : 0.7}
            stroke={selectedFinding === f.id ? "var(--dv-text)" : "none"}
            vectorEffect="non-scaling-stroke"
            onPointerDown={(e) => {
              e.stopPropagation();
              onSelectFinding(f);
            }}
          >
            <title>{f.message}</title>
          </rect>
        ))}
        {(["ref", "perf"] as const).map((k, row) => (
          <g key={k}>
            <rect x={0} width={W} y={gapTop + row * rowH} height={rowH - 3} fill={k === "ref" ? "var(--dv-ref-soft)" : "var(--dv-perf-soft)"} />
            {gaps[k].map(([a, b], i) => (
              <rect
                key={i}
                x={x(a)}
                width={Math.max(4, x(b) - x(a))}
                y={gapTop + row * rowH}
                height={rowH - 3}
                fill={`url(#${hatch})`}
                opacity={0.95}
                data-testid="timeline-gap"
                data-side={k === "ref" ? "reference" : "performance"}
                data-start={a}
                data-end={b}
                style={onGapClick ? { cursor: "pointer" } : undefined}
                onPointerDown={
                  onGapClick
                    ? (e) => {
                        e.stopPropagation();
                        onSeek(a);
                        onGapClick(k === "ref" ? "reference" : "performance", a, b);
                      }
                    : undefined
                }
              >
                <title>{`${k === "ref" ? "Reference" : "Performance"}: no reliable pose (dancer lost or ambiguous)${onGapClick ? " — click to fix the tracking here" : ""}`}</title>
              </rect>
            ))}
          </g>
        ))}
        {!compact && STRIPS.map((region, row) => {
          const vals = series.region_diff_deg[region] ?? [];
          const w = W / Math.max(1, series.times_s.length);
          return (
            <g key={region}>
              {vals.map((v, i) =>
                v === null || v === undefined ? null : (
                  <rect key={i} x={x(series.times_s[i])} width={w + 0.5} y={stripTop + row * rowH} height={rowH - 3} fill={diffColor(v)} />
                ),
              )}
            </g>
          );
        })}
        {!compact && timingAvailable && (
          <g>
            <line x1={0} x2={W} y1={timingTop + 23} y2={timingTop + 23} stroke="var(--dv-border-strong)" strokeDasharray="4 4" vectorEffect="non-scaling-stroke" />
            <path d={timingPath} fill="none" stroke="var(--dv-perf)" strokeWidth={1.5} vectorEffect="non-scaling-stroke" />
          </g>
        )}
        <line x1={x(time)} x2={x(time)} y1={14} y2={H} stroke="var(--dv-text)" strokeWidth={2} vectorEffect="non-scaling-stroke" />
      </svg>
      <div className="grid grid-cols-[auto_1fr] gap-x-3 text-[10px] text-faint">
        <span>Rows:</span>
        <span>
          Findings · pose coverage (reference and your take) · striped gaps open tracking repair
          {!compact && ` · limb differences (${STRIPS.map((r) => REGION_LABEL[r]).join(", ")}), green ≈ 0°, red ≥ 45°`}
          {!compact && timingAvailable ? " · timing error (up = late)" : ""}
        </span>
      </div>
    </div>
  );
}
