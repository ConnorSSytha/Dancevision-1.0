import { CheckCircle2, Circle, Pencil, Trash2 } from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import { Link, useNavigate, useParams, useSearchParams } from "react-router";
import { ComparePanel } from "@/components/project/ComparePanel";
import { JobProgress } from "@/components/project/JobProgress";
import { PairColumn } from "@/components/project/PairColumn";
import { UploadDropzone } from "@/components/project/UploadDropzone";
import { VideoPanel } from "@/components/project/VideoPanel";
import {
  Button,
  Card,
  ConfirmDialog,
  EmptyState,
  ErrorBanner,
  Input,
  Label,
  Modal,
  PageHeader,
  SectionTitle,
  Select,
  Spinner,
  Textarea,
  cn,
} from "@/components/ui";
import { VideoPair, type PairSide } from "@/components/video/VideoPair";
import { useDeleteProject, useProject, useUpdateProject } from "@/hooks/queries";
import { useLatestAnalyses } from "@/hooks/useLatestAnalyses";
import type { PoseAnalysis, ProjectDetail, Video } from "@/types/api";

function Step({ done, label }: { done: boolean; label: string }) {
  return (
    <li className={cn("flex items-center gap-1.5 text-xs", done ? "text-ok" : "text-faint")}>
      {done ? <CheckCircle2 className="size-3.5" /> : <Circle className="size-3.5" />}
      {label}
    </li>
  );
}

function EditProjectModal({ project, open, onClose }: { project: ProjectDetail; open: boolean; onClose: () => void }) {
  const [name, setName] = useState(project.name);
  const [description, setDescription] = useState(project.description);
  const update = useUpdateProject(project.id);
  return (
    <Modal
      open={open}
      onClose={onClose}
      title="Edit project"
      footer={
        <>
          <Button variant="ghost" onClick={onClose}>
            Cancel
          </Button>
          <Button
            variant="primary"
            loading={update.isPending}
            disabled={!name.trim()}
            onClick={() => update.mutate({ name: name.trim(), description }, { onSuccess: onClose })}
          >
            Save
          </Button>
        </>
      }
    >
      <div className="space-y-4">
        <div>
          <Label htmlFor="edit-name">Name</Label>
          <Input id="edit-name" value={name} onChange={(e) => setName(e.target.value)} />
        </div>
        <div>
          <Label htmlFor="edit-desc">Description</Label>
          <Textarea id="edit-desc" value={description} onChange={(e) => setDescription(e.target.value)} />
        </div>
        {update.isError && <ErrorBanner error={update.error} />}
      </div>
    </Modal>
  );
}

const byCreated = (a: Video, b: Video) => a.created_at.localeCompare(b.created_at);
const aspect = (v: Video | undefined) => (v?.width && v.height ? v.width / v.height : null);

/** Pick the shown video: the requested one if it exists, else the default. */
function pick(list: Video[], requested: string | null, fallback: () => Video | undefined): Video | undefined {
  return list.find((v) => v.id === requested) ?? fallback();
}

/** One side of the practice pair: the editor when ready, else its status row, else an upload area. */
function PairSlot({
  side,
  video,
  project,
  analysis,
  expanded,
  onToggleExpand,
  active,
  onActivate,
}: {
  side: PairSide;
  video: Video | undefined;
  project: ProjectDetail;
  analysis: PoseAnalysis | null | undefined;
  expanded: boolean;
  onToggleExpand: () => void;
  active: boolean;
  onActivate: () => void;
}) {
  if (video?.status === "ready") {
    return (
      <PairColumn
        key={video.id}
        video={video}
        analysis={analysis}
        expanded={expanded}
        onToggleExpand={onToggleExpand}
        active={active}
        onActivate={onActivate}
      />
    );
  }
  if (video) {
    // Not ready yet (or failed): its row with progress / Retry is in the list below.
    return (
      <Card className="flex min-h-40 flex-col justify-center gap-2 p-5" data-testid={`pair-placeholder-${side}`}>
        <p className="truncate text-sm font-semibold">{video.label}</p>
        {video.status === "failed" ? (
          <p className="text-xs text-bad">This video could not be processed — see its row below to retry or delete it.</p>
        ) : (
          <JobProgress jobId={video.ingest_job_id} fallbackLabel="Preparing the video…" />
        )}
      </Card>
    );
  }
  return side === "reference" ? (
    <UploadDropzone
      projectId={project.id}
      role="reference"
      title="Upload the reference choreography video"
      description="The video you are learning from. After upload it is converted to a seekable MP4; the original file is kept unchanged."
    />
  ) : (
    <UploadDropzone
      projectId={project.id}
      role="performance"
      title="Upload your performance video"
      description="A recording of you dancing the same choreography. Film from a similar angle as the reference for the most reliable comparison."
    />
  );
}

export default function ProjectWorkspacePage() {
  const { projectId = "" } = useParams();
  const navigate = useNavigate();
  const [search, setSearch] = useSearchParams();
  const { data: project, isLoading, error, refetch } = useProject(projectId);
  const [editing, setEditing] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [expanded, setExpanded] = useState<PairSide | null>(null);
  const [active, setActive] = useState<PairSide>("reference");
  const del = useDeleteProject();

  const videos = useMemo(() => project?.videos ?? [], [project?.videos]);
  const references = useMemo(() => videos.filter((v) => v.role === "reference").sort(byCreated), [videos]);
  const performances = useMemo(() => videos.filter((v) => v.role === "performance").sort(byCreated), [videos]);
  const latestAnalyses = useLatestAnalyses(videos.filter((v) => v.status === "ready").map((v) => v.id));

  // The pair: ?ref= / ?perf= when given, else the first ready reference and the newest ready take.
  const pairRef = pick(references, search.get("ref"), () => references.find((v) => v.status === "ready") ?? references[0]);
  const pairPerf = pick(performances, search.get("perf"), () => [...performances].reverse().find((v) => v.status === "ready") ?? performances.at(-1));
  const choose = useCallback(
    (side: PairSide, id: string) => {
      setSearch(
        (prev) => {
          const next = new URLSearchParams(prev);
          next.set(side === "reference" ? "ref" : "perf", id);
          return next;
        },
        { replace: true },
      );
    },
    [setSearch],
  );

  useEffect(() => {
    if (!expanded) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setExpanded(null);
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [expanded]);

  if (isLoading) {
    return (
      <div className="px-4 py-5 md:px-8 md:py-8">
        <Spinner />
      </div>
    );
  }
  if (error || !project) {
    return (
      <div className="mx-auto max-w-3xl px-4 py-5 md:px-8 md:py-8">
        <ErrorBanner error={error ?? new Error("Project not found")} title="Could not open this project" onRetry={() => void refetch()} />
        <Link to="/" className="mt-4 inline-block text-sm text-accent hover:underline">
          Back to projects
        </Link>
      </div>
    );
  }

  const readyRef = references.some((v) => v.status === "ready");
  const readyPerf = performances.some((v) => v.status === "ready");
  const compared = project.comparisons.some((c) => c.status === "completed");
  const readyTakes = performances.filter((v) => v.status === "ready");
  const toggle = (side: PairSide) => setExpanded((e) => (e === side ? null : side));

  return (
    <div className="mx-auto max-w-[1600px] px-4 py-5 md:px-8 md:py-8">
      <PageHeader
        breadcrumb={
          <Link to="/" className="hover:text-text">
            Projects
          </Link>
        }
        title={project.name}
        subtitle={project.description || undefined}
        actions={
          <>
            <Button variant="ghost" icon={<Pencil className="size-4" />} onClick={() => setEditing(true)}>
              Edit
            </Button>
            <Button variant="ghost" icon={<Trash2 className="size-4" />} onClick={() => setDeleting(true)}>
              Delete project
            </Button>
          </>
        }
      />
      <ol className="mb-6 flex flex-wrap gap-x-5 gap-y-1" aria-label="Workflow">
        <Step done={readyRef} label="1 · Reference video" />
        <Step done={references.some((v) => v.trim_start_s !== null)} label="2 · Trim the section (optional)" />
        <Step done={readyPerf} label="3 · Your performance" />
        <Step done={compared} label="4 · Analyze & compare" />
      </ol>

      <section className="mb-8" data-testid="practice-pair">
        <SectionTitle
          actions={
            readyTakes.length > 1 && pairPerf ? (
              <label className="flex items-center gap-2 text-xs text-muted">
                Take
                <Select className="h-8 w-56 text-xs" value={pairPerf.id} onChange={(e) => choose("performance", e.target.value)} aria-label="Take shown in the pair" data-testid="pair-take-select">
                  {readyTakes.map((v) => (
                    <option key={v.id} value={v.id}>
                      {v.label}
                    </option>
                  ))}
                </Select>
              </label>
            ) : undefined
          }
        >
          Reference and your take
        </SectionTitle>
        <VideoPair
          aspects={[aspect(pairRef), aspect(pairPerf)]}
          expanded={expanded}
          reference={
            <PairSlot
              side="reference"
              video={pairRef}
              project={project}
              analysis={pairRef ? latestAnalyses[pairRef.id] : null}
              expanded={expanded === "reference"}
              onToggleExpand={() => toggle("reference")}
              active={active === "reference"}
              onActivate={() => setActive("reference")}
            />
          }
          performance={
            <PairSlot
              side="performance"
              video={pairPerf}
              project={project}
              analysis={pairPerf ? latestAnalyses[pairPerf.id] : null}
              expanded={expanded === "performance"}
              onToggleExpand={() => toggle("performance")}
              active={active === "performance"}
              onActivate={() => setActive("performance")}
            />
          }
        />
      </section>

      <div className="grid gap-8 xl:grid-cols-[minmax(0,1fr)_380px]">
        <div className="min-w-0 space-y-8">
          {references.length > 0 && (
            <section>
              <SectionTitle>Reference choreography · {references.length}</SectionTitle>
              <div className="space-y-3">
                {references.map((v) => (
                  <VideoPanel key={v.id} video={v} projectId={project.id} inPair={v.id === pairRef?.id} onShowInPair={() => choose("reference", v.id)} />
                ))}
              </div>
            </section>
          )}
          <section data-testid="takes">
            <SectionTitle>Your takes · {performances.length}</SectionTitle>
            <div className="space-y-3">
              {performances.map((v) => (
                <VideoPanel key={v.id} video={v} projectId={project.id} inPair={v.id === pairPerf?.id} onShowInPair={() => choose("performance", v.id)} />
              ))}
              {performances.length > 0 && (
                <UploadDropzone
                  projectId={project.id}
                  role="performance"
                  compact
                  title="Upload another take"
                  description="Another recording of the same choreography; it is added to this project and can be compared on its own."
                  onUploaded={(v) => choose("performance", v.id)}
                />
              )}
            </div>
          </section>
        </div>
        <aside className="min-w-0 space-y-4">
          {references.length > 0 || performances.length > 0 ? (
            <ComparePanel
              project={project}
              references={references}
              performances={performances}
              refId={pairRef?.status === "ready" ? pairRef.id : undefined}
              perfId={pairPerf?.status === "ready" ? pairPerf.id : undefined}
              onRefChange={(id) => choose("reference", id)}
              onPerfChange={(id) => choose("performance", id)}
            />
          ) : (
            <Card>
              <EmptyState title="Nothing to compare yet" description="Upload a reference video and one of your performances to compare them." />
            </Card>
          )}
        </aside>
      </div>

      {editing && <EditProjectModal project={project} open={editing} onClose={() => setEditing(false)} />}
      <ConfirmDialog
        open={deleting}
        onClose={() => setDeleting(false)}
        title={`Delete "${project.name}"?`}
        description="All videos, analyses and comparisons in this project are permanently deleted from this computer."
        confirmLabel="Delete project"
        danger
        loading={del.isPending}
        onConfirm={() => del.mutate(project.id, { onSuccess: () => navigate("/") })}
      />
    </div>
  );
}
