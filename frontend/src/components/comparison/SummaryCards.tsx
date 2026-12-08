import { Callout, Card, Stat } from "@/components/ui";
import { formatDegrees, formatPercent } from "@/lib/format";
import { REGION_LABEL } from "@/types/skeleton";
import type { ComparisonSummary } from "@/types/api";

export function SummaryCards({ summary }: { summary: ComparisonSummary }) {
  const t = summary.timing;
  return (
    <div className="space-y-3" data-testid="comparison-summary">
      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <Card className="px-4 py-3">
          <Stat
            label="Mean limb-angle difference"
            value={formatDegrees(summary.overall_pose_difference_deg, 1)}
            sub="Average angle between matching arm/leg segments (body-relative, 2D)"
          />
        </Card>
        <Card className="px-4 py-3">
          <Stat
            label={`Frames within ${summary.pose_match_threshold_deg}°`}
            value={formatPercent(summary.pose_match_fraction)}
            sub={`Share of compared frames where every limb segment was within ${summary.pose_match_threshold_deg}° of the reference`}
          />
        </Card>
        <Card className="px-4 py-3">
          <Stat
            label="Comparable frames"
            value={formatPercent(summary.reliable_fraction)}
            sub="Matched frames where both dancers' poses were reliable (the rest are gaps)"
          />
        </Card>
        <Card className="px-4 py-3" data-testid="timing-summary" data-available={t.available ? "true" : "false"}>
          {t.available ? (
            <Stat
              label="Timing vs. the music"
              value={`${Math.round((t.mean_abs_timing_error_s ?? 0) * 1000)} ms`}
              sub={`Mean deviation; median ${Math.round((t.median_timing_error_s ?? 0) * 1000)} ms (${(t.median_timing_error_s ?? 0) >= 0 ? "late" : "early"}) · synced by ${t.offset_source}`}
            />
          ) : (
            <Stat label="Timing" value="Not assessed" sub={t.omitted_reason ?? "No shared timing reference."} />
          )}
        </Card>
      </div>
      <Card className="overflow-x-auto">
        <table className="w-full text-left text-xs">
          <thead className="text-faint">
            <tr>
              <th className="px-4 py-2 font-medium">Region</th>
              <th className="px-4 py-2 font-medium">Mean difference</th>
              <th className="px-4 py-2 font-medium">90th percentile</th>
              <th className="px-4 py-2 font-medium">Coverage</th>
            </tr>
          </thead>
          <tbody className="tabular divide-y divide-border">
            {summary.region_scores.map((r) => (
              <tr key={r.region}>
                <td className="px-4 py-1.5 text-text">{REGION_LABEL[r.region]}</td>
                <td className="px-4 py-1.5">{r.mean_diff_deg === null ? "not enough data" : formatDegrees(r.mean_diff_deg, 1)}</td>
                <td className="px-4 py-1.5">{formatDegrees(r.p90_diff_deg, 0)}</td>
                <td className="px-4 py-1.5">{formatPercent(r.reliable_fraction)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </Card>
      {summary.warnings.length > 0 && (
        <Callout tone="info" title="About these results">
          <ul className="list-disc space-y-0.5 pl-4">
            {summary.warnings.map((w) => (
              <li key={w}>{w}</li>
            ))}
            {summary.mirror_evidence && <li>{summary.mirror_evidence}</li>}
          </ul>
        </Callout>
      )}
    </div>
  );
}
