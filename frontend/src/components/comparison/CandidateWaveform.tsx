import { useComparisonAudioPreview } from "@/hooks/queries";

export function CandidateWaveform({ comparisonId, offset }: { comparisonId: string; offset: number }) {
  const { data } = useComparisonAudioPreview(comparisonId, offset);
  if (!data?.reference.length || !data.performance.length) return null;
  // Both tracks use the same gain, so amplitude differences stay visible.
  const peak = Math.max(0.08, ...data.reference, ...data.performance);
  const path = (amplitudes: number[], direction: number) => amplitudes.map((value, index) => {
    const x = ((index + 0.5) / amplitudes.length) * 200;
    return `M${x},12v${(direction * value * 11) / peak}`;
  }).join("");
  return (
    <svg
      className="h-6 w-full min-w-20"
      viewBox="0 0 200 24"
      preserveAspectRatio="none"
      role="img"
      aria-label="Aligned audio preview: reference above and your take below"
      data-testid="candidate-waveform"
    >
      <path d="M0,12h200" stroke="var(--dv-border-strong)" strokeWidth="1" vectorEffect="non-scaling-stroke" />
      <path d={path(data.reference, -1)} stroke="var(--dv-ref)" strokeWidth="1.3" vectorEffect="non-scaling-stroke" />
      <path d={path(data.performance, 1)} stroke="var(--dv-perf)" strokeWidth="1.3" vectorEffect="non-scaling-stroke" />
    </svg>
  );
}
