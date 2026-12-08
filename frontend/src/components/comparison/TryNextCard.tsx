/**
 * "Try this next": one well-supported difference from the ranked findings (lib/coaching.ts) with
 * when it happens, what was measured, and one concrete adjustment — or why nothing qualifies.
 * "Replay this moment" loops the interval in both clips through the shared transport.
 */
import { Lightbulb, Repeat } from "lucide-react";
import { Badge, Button, Card } from "@/components/ui";
import { pickNextStep, type ReplayMoment } from "@/lib/coaching";
import { formatTime } from "@/lib/format";
import type { ComparisonResult, Finding } from "@/types/api";

const fmt = (v: number | null | undefined, unit: string) => (v === null || v === undefined ? "—" : `${Math.round(v)}${unit === "deg" ? "°" : ` ${unit}`}`);

export function TryNextCard({
  result,
  onReplayFinding,
  onReplayMoment,
}: {
  result: ComparisonResult;
  onReplayFinding: (f: Finding) => void;
  onReplayMoment: (m: ReplayMoment) => void;
}) {
  const step = pickNextStep(result);
  return (
    <Card className="space-y-3 rounded-lg px-4 py-4 sm:px-5" data-testid="try-next" data-kind={step.kind}>
      <div className="flex flex-wrap items-center gap-2">
        <Lightbulb className="size-4 text-accent" />
        <p className="text-sm font-semibold">Try this next</p>
        <span className="tabular text-xs text-muted" data-testid="try-next-interval">
          reference {formatTime(step.replay.start)}–{formatTime(step.replay.end)}
        </span>
        <Button
          size="xs"
          variant="primary"
          className="ml-auto"
          icon={<Repeat className="size-3.5" />}
          data-testid="replay-moment"
          onClick={() => (step.kind === "finding" ? onReplayFinding(step.finding) : onReplayMoment(step.replay))}
        >
          Replay this moment
        </Button>
      </div>
      {step.kind === "finding" ? (
        <div className="space-y-1 text-sm" data-testid="try-next-finding" data-finding={step.finding.id} data-feature={step.finding.feature}>
          <p className="text-base font-semibold tracking-tight">{step.finding.message}</p>
          <p className="text-xs text-muted" data-testid="try-next-measurement">
            Measured {formatTime(step.finding.ref_start_s)}–{formatTime(step.finding.ref_end_s)}: reference{" "}
            {fmt(step.finding.measurement.reference_value, step.finding.measurement.unit)}, you{" "}
            {fmt(step.finding.measurement.performance_value, step.finding.measurement.unit)} — difference{" "}
            <span className="font-medium text-text">{fmt(step.finding.measurement.difference, step.finding.measurement.unit)}</span> ({step.finding.measurement.unit}
            ). <Badge tone="ok">confidence {Math.round(step.finding.confidence * 100)}%</Badge>{" "}
            <Badge>pose reliable in {Math.round(step.coverage * 100)}% of the moment</Badge>
          </p>
          <p className="text-sm" data-testid="try-next-tip">
            <span className="font-medium">Do this:</span> {step.finding.practice.tip || "Watch the moment at the slower speed and copy the reference's shape."} Practise it at{" "}
            {step.finding.practice.playback_rate}× speed, then compare another take.
          </p>
        </div>
      ) : (
        <p className="text-sm text-muted" data-testid="try-next-reason">
          {step.reason} You can still replay the moment to practise it.
        </p>
      )}
    </Card>
  );
}
