/**
 * Another take vs the earlier take it is linked to: the same feature, side, units and reference
 * interval, judged only on samples reliable in the reference and both takes (server-side).
 */
import { GitCompareArrows, Repeat } from "lucide-react";
import { Link } from "react-router";
import { Badge, Button, Card, Spinner } from "@/components/ui";
import { useTakeComparison } from "@/hooks/queries";
import type { ReplayMoment } from "@/lib/coaching";
import { formatTime } from "@/lib/format";
import { errorMessage } from "@/services/http";
import type { ComparisonDetail } from "@/types/api";

const TONE = { closer: "ok", similar: "neutral", further: "warn", withheld: "neutral" } as const;
const WORD = { closer: "closer to the reference", similar: "about the same", further: "further from the reference", withheld: "no judgment" } as const;

export function TakeComparisonCard({ cmp, onReplayMoment }: { cmp: ComparisonDetail; onReplayMoment: (m: ReplayMoment) => void }) {
  const link = cmp.options.baseline;
  const q = useTakeComparison(cmp.id, {}, !!link && cmp.status === "completed");
  if (!link) return null;
  const tc = q.data;
  const u = (v: number | null | undefined) => (v === null || v === undefined ? "—" : `${v.toFixed(1)}${tc?.unit === "deg" ? "°" : ` ${tc?.unit}`}`);
  return (
    <Card className="space-y-2 px-4 py-3" data-testid="take-comparison" data-judgement={tc?.judgement ?? ""}>
      <div className="flex flex-wrap items-center gap-2">
        <GitCompareArrows className="size-4 text-accent" />
        <p className="text-sm font-semibold">Compared with your earlier take</p>
        <Link to={`/projects/${cmp.project_id}/compare/${link.comparison_id}`} className="text-xs text-accent hover:underline" data-testid="baseline-link">
          open the earlier take
        </Link>
        {tc && (
          <Button size="xs" variant="secondary" className="ml-auto" icon={<Repeat className="size-3.5" />} data-testid="replay-take-moment"
            onClick={() => onReplayMoment({ start: tc.ref_start_s, end: tc.ref_end_s, rate: 0.75 })}>
            Replay this moment
          </Button>
        )}
      </div>
      {q.isLoading && <Spinner />}
      {q.isError && <p className="text-xs text-bad">{errorMessage(q.error)}</p>}
      {tc && (
        <div className="space-y-1 text-sm">
          <p>
            <span className="font-medium">{tc.label}</span> ({tc.unit}
            {tc.side && tc.side !== "center" ? `, ${tc.side} side as compared` : ""}), reference {formatTime(tc.ref_start_s)}–{formatTime(tc.ref_end_s)}:{" "}
            <Badge tone={TONE[tc.judgement]}>{WORD[tc.judgement]}</Badge>
          </p>
          <p className="tabular text-xs text-muted" data-testid="take-measures">
            Earlier take {u(tc.baseline.mean_abs_difference)} from the reference · this take {u(tc.take.mean_abs_difference)}
            {tc.change !== null && tc.change !== undefined ? ` · change ${tc.change > 0 ? "+" : ""}${tc.change.toFixed(1)}` : ""} · common coverage{" "}
            <span data-testid="take-coverage" data-coverage={tc.common_coverage}>
              {tc.common_samples} of {tc.interval_samples} samples ({Math.round(tc.common_coverage * 100)}%)
            </span>
          </p>
          <p className="text-xs text-muted" data-testid="take-reason">
            {tc.reason}
          </p>
        </div>
      )}
    </Card>
  );
}
