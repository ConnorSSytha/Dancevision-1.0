import { ArrowRight, Film, FolderPlus, GitCompareArrows, Plus, Trash2 } from "lucide-react";
import { useState } from "react";
import { Link, useNavigate } from "react-router";
import {
  Badge,
  Button,
  Callout,
  Card,
  CardBody,
  CardHeader,
  ConfirmDialog,
  EmptyState,
  ErrorBanner,
  IconButton,
  Input,
  Label,
  Modal,
  PageHeader,
  SectionTitle,
  Spinner,
  StatusPill,
  Textarea,
} from "@/components/ui";
import { useCreateProject, useDashboard, useDeleteProject, useSystemStatus } from "@/hooks/queries";
import { formatDegrees, relativeTime } from "@/lib/format";
import type { Project } from "@/types/api";

function NewProjectModal({ open, onClose }: { open: boolean; onClose: () => void }) {
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const create = useCreateProject();
  const navigate = useNavigate();
  const submit = () => {
    if (!name.trim()) return;
    create.mutate(
      { name: name.trim(), description: description.trim() },
      {
        onSuccess: (p) => {
          onClose();
          setName("");
          setDescription("");
          navigate(`/projects/${p.id}`);
        },
      },
    );
  };
  return (
    <Modal
      open={open}
      onClose={onClose}
      title="New choreography project"
      footer={
        <>
          <Button variant="ghost" onClick={onClose}>
            Cancel
          </Button>
          <Button variant="primary" onClick={submit} loading={create.isPending} disabled={!name.trim()}>
            Create project
          </Button>
        </>
      }
    >
      <form
        className="space-y-4"
        onSubmit={(e) => {
          e.preventDefault();
          submit();
        }}
      >
        <div>
          <Label htmlFor="project-name">Name</Label>
          <Input id="project-name" autoFocus value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. Hiplet routine — chorus" />
        </div>
        <div>
          <Label htmlFor="project-desc" hint="optional">
            Description
          </Label>
          <Textarea id="project-desc" value={description} onChange={(e) => setDescription(e.target.value)} placeholder="Notes about the choreography or section" />
        </div>
        {create.isError && <ErrorBanner error={create.error} />}
      </form>
    </Modal>
  );
}

function ProjectCard({ project, onDelete }: { project: Project; onDelete: () => void }) {
  const s = project.stats;
  return (
    <Card className="group overflow-hidden transition-colors hover:border-border-strong" data-testid="project-card">
      <Link to={`/projects/${project.id}`} className="block">
        <div className="relative aspect-video bg-surface-3">
          {project.thumbnail_url ? (
            <img src={project.thumbnail_url} alt="" className="h-full w-full object-cover" />
          ) : (
            <Film className="absolute inset-0 m-auto size-8 text-faint" />
          )}
        </div>
        <div className="space-y-2 px-4 py-3">
          <div className="flex items-start justify-between gap-2">
            <p className="truncate text-sm font-semibold">{project.name}</p>
            <span className="shrink-0 text-[11px] text-faint">{relativeTime(s.last_activity_at ?? project.updated_at)}</span>
          </div>
          {project.description && <p className="line-clamp-2 text-xs text-muted">{project.description}</p>}
          <div className="flex flex-wrap gap-1.5">
            <Badge tone="ref">{s.reference_count} reference</Badge>
            <Badge tone="perf">{s.performance_count} performance{s.performance_count === 1 ? "" : "s"}</Badge>
            <Badge>{s.comparison_count} comparison{s.comparison_count === 1 ? "" : "s"}</Badge>
          </div>
          {s.latest_pose_difference_deg !== null && (
            <p className="text-xs text-muted">
              Latest pose difference <span className="tabular font-medium text-text">{formatDegrees(s.latest_pose_difference_deg, 1)}</span>
              {s.best_pose_difference_deg !== null && <span className="text-faint"> · best {formatDegrees(s.best_pose_difference_deg, 1)}</span>}
            </p>
          )}
        </div>
      </Link>
      <div className="flex justify-end border-t border-border px-2 py-1.5">
        <IconButton label={`Delete project ${project.name}`} icon={<Trash2 className="size-4" />} onClick={onDelete} />
      </div>
    </Card>
  );
}

function ModelStatusCard() {
  const { data, isLoading } = useSystemStatus();
  const mp = data?.backends.find((b) => b.id === "mediapipe_pose");
  return (
    <Card>
      <CardHeader title="Pose model" subtitle="Runs locally on this computer" />
      <CardBody className="space-y-2 text-sm">
        {isLoading || !data ? (
          <Spinner />
        ) : mp?.available ? (
          <p className="text-muted">
            <span className="font-medium text-ok">MediaPipe Pose Landmarker ready</span> · CPU inference
            {mp.last_processing_fps ? ` · ${mp.last_processing_fps.toFixed(0)} frames/s last run` : ""}
          </p>
        ) : (
          <Callout tone="warn" title="Pose model unavailable">
            {mp?.unavailable_reason ?? "The MediaPipe backend is not installed."} Run <code>make models</code> in a terminal to download it.
          </Callout>
        )}
        <Link to="/settings" className="inline-flex items-center gap-1 text-xs text-accent hover:underline">
          System details <ArrowRight className="size-3" />
        </Link>
      </CardBody>
    </Card>
  );
}

export default function DashboardPage() {
  const { data, isLoading, error, refetch } = useDashboard();
  const [creating, setCreating] = useState(false);
  const [toDelete, setToDelete] = useState<Project | null>(null);
  const del = useDeleteProject();

  return (
    <div className="mx-auto max-w-7xl px-4 py-5 md:px-8 md:py-8">
      <PageHeader
        title="Projects"
        subtitle="Compare your dancing with a reference choreography, measured from real pose estimation on this computer."
        actions={
          <Button variant="primary" icon={<Plus className="size-4" />} onClick={() => setCreating(true)}>
            New project
          </Button>
        }
      />
      {error && <ErrorBanner error={error} title="Could not load projects" onRetry={() => void refetch()} className="mb-6" />}
      {isLoading && <Spinner />}
      {data && data.projects.length === 0 && (
        <Card>
          <EmptyState
            icon={<FolderPlus className="size-6" />}
            title="Create your first choreography project"
            description="1 · Upload the reference choreography video and trim the section. 2 · Upload your own performance of it. 3 · Analyze & compare to see synchronized pose overlays and measured differences."
            action={
              <Button variant="primary" icon={<Plus className="size-4" />} onClick={() => setCreating(true)}>
                New project
              </Button>
            }
          />
        </Card>
      )}
      {data && data.projects.length > 0 && (
        <div className="grid gap-8 lg:grid-cols-[minmax(0,1fr)_320px]">
          <div>
            <SectionTitle>All projects · {data.projects.length}</SectionTitle>
            <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
              {data.projects.map((p) => (
                <ProjectCard key={p.id} project={p} onDelete={() => setToDelete(p)} />
              ))}
            </div>
          </div>
          <div className="space-y-6">
            <div>
              <SectionTitle>Recent comparisons</SectionTitle>
              <Card>
                {data.recent_sessions.length === 0 ? (
                  <p className="px-4 py-5 text-sm text-muted">No comparisons yet. Open a project and choose “Analyze & compare”.</p>
                ) : (
                  <ul className="divide-y divide-border">
                    {data.recent_sessions.map((s) => (
                      <li key={s.comparison_id}>
                        <Link to={`/projects/${s.project_id}/compare/${s.comparison_id}`} className="flex items-center gap-3 px-4 py-3 hover:bg-surface-2">
                          <GitCompareArrows className="size-4 shrink-0 text-muted" />
                          <div className="min-w-0 flex-1">
                            <p className="truncate text-sm">{s.project_name}</p>
                            <p className="text-[11px] text-faint">
                              {relativeTime(s.created_at)}
                              {s.overall_pose_difference_deg !== null && ` · ${formatDegrees(s.overall_pose_difference_deg, 1)} mean difference`}
                            </p>
                          </div>
                          <StatusPill status={s.status} />
                        </Link>
                      </li>
                    ))}
                  </ul>
                )}
              </Card>
            </div>
            <ModelStatusCard />
          </div>
        </div>
      )}
      <NewProjectModal open={creating} onClose={() => setCreating(false)} />
      <ConfirmDialog
        open={!!toDelete}
        onClose={() => setToDelete(null)}
        title={`Delete "${toDelete?.name}"?`}
        description="All videos, analyses and comparisons in this project are permanently deleted from this computer."
        confirmLabel="Delete project"
        danger
        loading={del.isPending}
        onConfirm={() => toDelete && del.mutate(toDelete.id, { onSuccess: () => setToDelete(null) })}
      />
    </div>
  );
}
