/**
 * Upload another take against the same reference from the Comparison Studio. The new video is
 * added to the project (reusing the upload component); once processed it is compared with the same
 * reference and settings as a separate comparison linked to this one (the baseline), focused on
 * the practised feature and moment.
 */
import { ArrowRight, Clapperboard } from "lucide-react";
import { useState, type RefObject } from "react";
import { Link, useNavigate } from "react-router";
import { Button, Card, ErrorBanner } from "@/components/ui";
import { JobProgress } from "@/components/project/JobProgress";
import { UploadDropzone } from "@/components/project/UploadDropzone";
import { useAnalysis, useCreateComparison, useVideo } from "@/hooks/queries";
import { pickNextStep } from "@/lib/coaching";
import { isApiError } from "@/services/http";
import type { ComparisonDetail, ComparisonResult, Video } from "@/types/api";

export function AnotherTakeCard({ cmp, result, referenceLabel, inputRef }: {
  cmp: ComparisonDetail;
  result: ComparisonResult;
  referenceLabel: string;
  inputRef?: RefObject<HTMLInputElement | null>;
}) {
  const navigate = useNavigate();
  const create = useCreateComparison(cmp.project_id);
  const [takeId, setTakeId] = useState<string | null>(null);
  const take = useVideo(takeId ?? undefined);
  const baselineAnalysis = useAnalysis(cmp.performance_analysis_id);
  const v: Video | undefined = take.data;
  const step = pickNextStep(result);
  const focus =
    step.kind === "finding"
      ? { feature: step.finding.feature, ref_start_s: step.finding.ref_start_s, ref_end_s: step.finding.ref_end_s }
      : step.candidate
        ? { feature: step.candidate.feature, ref_start_s: step.candidate.ref_start_s, ref_end_s: step.candidate.ref_end_s }
        : {};
  const thorough = (baselineAnalysis.data?.config as { mode?: string } | undefined)?.mode === "thorough";

  const canUseStandard = thorough && isApiError(create.error) && create.error.details.fallback_mode === "standard";
  const compare = (useStandardFallback = false) => {
    if (!v || !cmp.reference_video_id) return;
    create.mutate(
      {
        reference_video_id: cmp.reference_video_id,
        performance_video_id: v.id,
        analysis: thorough && !useStandardFallback ? { backend: "mediapipe", mode: "thorough" } : {
          backend: "mediapipe", mode: "standard", variant: useStandardFallback ? "full" : undefined,
        },
        // Same settings as the earlier take; a marked-beat offset belongs to that take's recording.
        options: { ...cmp.options, anchors: [], sync_offset_s: null, baseline: { comparison_id: cmp.id, ...focus } },
        label: `${v.label} vs ${referenceLabel} (another take)`,
      },
      { onSuccess: (c) => navigate(`/projects/${cmp.project_id}/compare/${c.id}`) },
    );
  };

  return (
    <Card className="space-y-3 px-4 py-3" data-testid="another-take">
      <div className="flex items-center gap-2">
        <Clapperboard className="size-4 text-accent" />
        <p className="text-sm font-semibold">Another take</p>
        <span className="text-xs text-muted">Compared with the same reference and linked to this comparison.</span>
      </div>
      {!takeId && (
        <UploadDropzone
          projectId={cmp.project_id}
          role="performance"
          compact
          inputRef={inputRef}
          title="Upload another take"
          description="After practising, upload a new recording of the same choreography."
          onUploaded={(video) => setTakeId(video.id)}
        />
      )}
      {v && v.status === "processing" && <JobProgress jobId={v.ingest_job_id} fallbackLabel="Preparing the video…" />}
      {v && v.status === "failed" && <ErrorBanner error={new Error(`${v.error ?? "Processing failed."} ${v.error_hint ?? ""}`)} />}
      {v && v.status === "ready" && (
        <div className="flex flex-wrap items-center gap-2 text-xs" data-testid="take-ready">
          <span className="font-medium">{v.label}</span> is ready.
          <Button size="sm" variant="primary" iconRight={<ArrowRight className="size-4" />} loading={create.isPending} onClick={() => compare()} data-testid="compare-take">
            Compare with the same reference
          </Button>
          <Link to={`/projects/${cmp.project_id}?perf=${v.id}`} className="text-accent hover:underline">
            trim it or select the dancer first
          </Link>
        </div>
      )}
      {create.isError && <ErrorBanner error={create.error} />}
      {canUseStandard && (
        <Button size="sm" variant="secondary" loading={create.isPending} onClick={() => compare(true)}>
          Run Standard Analysis
        </Button>
      )}
    </Card>
  );
}
