import { ChevronDown, ChevronRight, Repeat } from "lucide-react";
import { useMemo, useState } from "react";
import { Badge, Button, Card, CardHeader, ReliabilityBadge, SeverityBadge, Switch, cn } from "@/components/ui";
import { formatMeasurement, formatTime } from "@/lib/format";
import { REGION_LABEL } from "@/types/skeleton";
import type { BodyRegion, Finding } from "@/types/api";

export function filterFindings(findings: Finding[], regions: Set<BodyRegion>, showSuppressed: boolean): Finding[] {
  return findings
    .filter((f) => (showSuppressed || !f.suppressed) && (regions.size === 0 || regions.has(f.region)))
    .sort((a, b) => a.ref_start_s - b.ref_start_s);
}

function FindingCard({
  f,
  selected,
  onReplay,
}: {
  f: Finding;
  selected: boolean;
  onReplay: (f: Finding) => void;
}) {
  const [open, setOpen] = useState(false);
  const m = f.measurement;
  return (
    <li
      className={cn("rounded-xl border px-3 py-2.5 transition-colors", selected ? "border-accent bg-accent-soft" : "border-border bg-surface-2", f.suppressed && "opacity-60")}
      data-testid="finding-card" data-kind={f.kind}
    >
      <div className="flex items-start justify-between gap-2">
        <p className="text-sm text-text">{f.message}</p>
        <SeverityBadge severity={f.severity} />
      </div>
      <div className="mt-1.5 flex flex-wrap items-center gap-1.5 text-[11px] text-muted">
        <span className="tabular">
          {formatTime(f.ref_start_s)}–{formatTime(f.ref_end_s)}
        </span>
        <Badge>{REGION_LABEL[f.region]}</Badge>
        <ReliabilityBadge level={f.reliability} confidence={f.confidence} />
        {f.suppressed && <Badge tone="neutral">low confidence — hidden by default</Badge>}
      </div>
      {m.reference_value !== null && m.performance_value !== null && (
        <p className="tabular mt-1.5 text-xs text-muted">
          Reference {formatMeasurement(m.reference_value, m.unit)} · you {formatMeasurement(m.performance_value, m.unit)}
          {m.difference !== null && <span className="text-faint"> · difference {formatMeasurement(m.difference, m.unit)}</span>}
        </p>
      )}
      <div className="mt-2 flex items-center gap-2">
        <Button size="xs" variant="subtle" icon={<Repeat className="size-3" />} onClick={() => onReplay(f)}>
          Replay at {f.practice.playback_rate}×
        </Button>
        <button type="button" className="flex items-center gap-1 text-[11px] text-faint hover:text-text" onClick={() => setOpen((o) => !o)}>
          {open ? <ChevronDown className="size-3" /> : <ChevronRight className="size-3" />} How this was measured
        </button>
      </div>
      {open && (
        <div className="mt-2 space-y-1.5 text-xs text-muted">
          <p>{f.detail}</p>
          {f.reliability_reasons.length > 0 && (
            <ul className="list-disc pl-4">
              {f.reliability_reasons.map((r) => (
                <li key={r}>{r}</li>
              ))}
            </ul>
          )}
          {f.practice.tip && <p className="text-text">Tip: {f.practice.tip}</p>}
        </div>
      )}
    </li>
  );
}

export function FindingsPanel({
  findings,
  selected,
  onReplay,
}: {
  findings: Finding[];
  selected: string | null;
  onReplay: (f: Finding) => void;
}) {
  const [regions, setRegions] = useState<Set<BodyRegion>>(new Set());
  const [showSuppressed, setShowSuppressed] = useState(false);
  const present = useMemo(() => [...new Set(findings.map((f) => f.region))], [findings]);
  const shown = filterFindings(findings, regions, showSuppressed);
  const hiddenCount = findings.filter((f) => f.suppressed).length;
  return (
    <Card className="flex min-h-0 flex-col" data-testid="findings-panel">
      <CardHeader
        title={`Movement differences · ${shown.length}`}
        subtitle="Measured on matched movements where both poses were reliable."
      />
      <div className="space-y-3 px-5 pb-3">
        {present.length > 1 && (
          <div className="flex flex-wrap gap-1.5">
            {present.map((r) => (
              <button
                key={r}
                type="button"
                onClick={() =>
                  setRegions((s) => {
                    const n = new Set(s);
                    if (n.has(r)) n.delete(r);
                    else n.add(r);
                    return n;
                  })
                }
                className={cn(
                  "rounded-full border px-2.5 py-0.5 text-[11px]",
                  regions.has(r) ? "border-accent bg-accent-soft text-accent" : "border-border text-muted hover:text-text",
                )}
              >
                {REGION_LABEL[r]}
              </button>
            ))}
          </div>
        )}
        {hiddenCount > 0 && (
          <Switch
            checked={showSuppressed}
            onChange={setShowSuppressed}
            label={`Show ${hiddenCount} low-confidence finding${hiddenCount === 1 ? "" : "s"}`}
            description="Below the reliability threshold (occlusion, different camera angles, unreliable alignment)."
          />
        )}
      </div>
      <ul className="min-h-0 flex-1 space-y-2 overflow-y-auto px-5 pb-5">
        {shown.length === 0 && (
          <li className="rounded-xl border border-border bg-surface-2 px-3 py-4 text-sm text-muted">
            {findings.length === 0
              ? "No consistent differences above the thresholds were measured in the comparable parts."
              : "No findings match the current filters."}
          </li>
        )}
        {shown.map((f) => (
          <FindingCard key={f.id} f={f} selected={selected === f.id} onReplay={onReplay} />
        ))}
      </ul>
    </Card>
  );
}
