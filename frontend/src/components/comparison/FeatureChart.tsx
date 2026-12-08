import { useMemo, useState } from "react";
import { Card, CardHeader, Select } from "@/components/ui";
import { formatTime } from "@/lib/format";
import type { TimeSeriesData } from "@/types/api";

/** Reference vs. (movement-matched) performance values of one feature over reference time. */
export function FeatureChart({ series, time }: { series: TimeSeriesData; time: number }) {
  const keys = Object.keys(series.features);
  const [key, setKey] = useState(keys[0] ?? "");
  const pair = series.features[key];
  const W = 1000;
  const H = 160;
  const pad = 22;
  const { refPath, perfPath, lo, hi } = useMemo(() => {
    if (!pair) return { refPath: "", perfPath: "", lo: 0, hi: 1 };
    const vals = [...pair.ref, ...pair.perf].filter((v): v is number => v !== null && v !== undefined);
    const lo = Math.min(...vals, 0);
    const hi = Math.max(...vals, 1);
    const t0 = series.times_s[0];
    const t1 = series.times_s[series.times_s.length - 1];
    const x = (t: number) => ((t - t0) / Math.max(1e-6, t1 - t0)) * W;
    const y = (v: number) => H - pad - ((v - lo) / Math.max(1e-6, hi - lo)) * (H - 2 * pad);
    const path = (arr: (number | null)[]) => {
      let d = "";
      let pen = false;
      arr.forEach((v, i) => {
        if (v === null || v === undefined) {
          pen = false;
          return;
        }
        d += `${pen ? "L" : "M"}${x(series.times_s[i]).toFixed(1)},${y(v).toFixed(1)}`;
        pen = true;
      });
      return d;
    };
    return { refPath: path(pair.ref), perfPath: path(pair.perf), lo, hi };
  }, [pair, series.times_s]);
  if (!pair) return null;
  const t0 = series.times_s[0];
  const t1 = series.times_s[series.times_s.length - 1];
  const px = ((time - t0) / Math.max(1e-6, t1 - t0)) * W;
  return (
    <Card>
      <CardHeader
        title="Feature over time"
        subtitle="Gaps = no reliable pose in either video"
        actions={
          <Select className="h-8 w-64 text-xs" value={key} onChange={(e) => setKey(e.target.value)} aria-label="Feature">
            {keys.map((k) => (
              <option key={k} value={k}>
                {series.features[k].label}
              </option>
            ))}
          </Select>
        }
      />
      <div className="px-5 pb-4">
        <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" className="h-40 w-full" role="img" aria-label={`${pair.label}: reference vs performance`}>
          <line x1={0} x2={W} y1={H - pad} y2={H - pad} stroke="var(--dv-border)" vectorEffect="non-scaling-stroke" />
          <path d={refPath} fill="none" stroke="var(--dv-ref)" strokeWidth={2} vectorEffect="non-scaling-stroke" />
          <path d={perfPath} fill="none" stroke="var(--dv-perf)" strokeWidth={2} vectorEffect="non-scaling-stroke" />
          <line x1={px} x2={px} y1={0} y2={H} stroke="var(--dv-text)" strokeWidth={1.5} vectorEffect="non-scaling-stroke" />
        </svg>
        <div className="mt-1 flex justify-between text-[11px] text-faint">
          <span>
            <span className="text-ref">━ reference</span> · <span className="text-perf">━ you</span> · range {lo.toFixed(0)}–{hi.toFixed(0)}°
          </span>
          <span className="tabular">
            {formatTime(t0)} – {formatTime(t1)}
          </span>
        </div>
      </div>
    </Card>
  );
}
