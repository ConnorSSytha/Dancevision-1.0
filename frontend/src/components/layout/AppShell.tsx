import { Activity, Cpu, FolderOpen, Gauge, LayoutDashboard, Menu, Settings, Sparkles, Wifi, WifiOff, X } from "lucide-react";
import { useEffect, useState } from "react";
import { Link, NavLink, Outlet, useLocation, useMatch } from "react-router";
import { Badge, IconButton, ProgressBar, cn } from "@/components/ui";
import { useCancelJob, useSystemStatus } from "@/hooks/queries";
import { useActiveJobs, useJobConnection } from "@/hooks/useJobs";
import type { Job } from "@/types/api";

const JOB_LABEL: Record<Job["type"], string> = {
  ingest_video: "Preparing video",
  segmentation: "SAM 2 tracking",
  pose_analysis: "Pose analysis",
  comparison: "Comparing",
  validate_models: "Validating models",
  download_model: "Downloading model",
  beat_analysis: "Beat analysis",
  precision3d: "Precision 3D",
};

function NavItem({ to, icon, label, end }: { to: string; icon: React.ReactNode; label: string; end?: boolean }) {
  return (
    <NavLink
      to={to}
      end={end}
      className={({ isActive }) =>
        cn(
          "flex items-center gap-2.5 rounded-lg px-3 py-2 text-sm font-medium transition-colors",
          isActive ? "bg-surface-3 text-text" : "text-muted hover:bg-surface-2 hover:text-text",
        )
      }
    >
      {icon}
      {label}
    </NavLink>
  );
}

function ActiveJobs() {
  const jobs = useActiveJobs();
  const cancel = useCancelJob();
  if (!jobs.length) return null;
  return (
    <div className="space-y-2 border-t border-border px-3 py-3">
      <p className="flex items-center gap-1.5 px-1 text-[11px] font-semibold tracking-wider text-faint uppercase">
        <Activity className="size-3" /> Running ({jobs.length})
      </p>
      {jobs.slice(0, 5).map((j) => (
        <div key={j.id} className="rounded-lg border border-border bg-surface-2 px-2.5 py-2">
          <div className="flex items-center justify-between gap-2">
            <span className="truncate text-xs font-medium">{JOB_LABEL[j.type] ?? j.type}</span>
            <IconButton
              label="Cancel job"
              size="xs"
              icon={<X className="size-3" />}
              onClick={() => cancel.mutate(j.id)}
            />
          </div>
          <ProgressBar value={j.progress} indeterminate={j.status === "queued"} className="mt-1.5" />
          <p className="mt-1 truncate text-[11px] text-faint" title={j.message ?? undefined}>
            {j.status === "queued" ? j.message ?? "Queued" : j.stage ?? j.message}
          </p>
        </div>
      ))}
    </div>
  );
}

function HardwareChip() {
  const { data } = useSystemStatus();
  const mp = data?.backends.find((b) => b.id === "mediapipe_pose");
  const validating = data?.validation_in_progress;
  return (
    <Link
      to="/settings"
      className="flex items-center gap-2 rounded-lg px-3 py-2 text-xs text-muted hover:bg-surface-2 hover:text-text"
      title="Hardware & models"
    >
      <Cpu className="size-3.5" />
      <span className="truncate">
        {!data ? "Checking models…" : mp?.available ? "Pose: MediaPipe · CPU" : "Pose model unavailable"}
      </span>
      {validating && <Badge tone="accent">validating</Badge>}
    </Link>
  );
}

function Brand({ compact = false }: { compact?: boolean }) {
  return (
    <Link to="/" className="flex items-center gap-2.5">
      <div className="grid size-8 place-items-center rounded-xl bg-accent-soft text-accent">
        <Sparkles className="size-4" />
      </div>
      <div>
        <p className="text-sm font-semibold tracking-tight">DanceVision</p>
        {!compact && <p className="text-[11px] text-faint">Choreography analysis</p>}
      </div>
    </Link>
  );
}

export function AppShell() {
  const connection = useJobConnection();
  const location = useLocation();
  const inProject = location.pathname.startsWith("/projects/");
  const studio = !!useMatch("/projects/:projectId/compare/:comparisonId");
  // The Studio and narrow screens use a drawer so playback can use the full width.
  const [navOpen, setNavOpen] = useState(false);
  useEffect(() => setNavOpen(false), [location.pathname]);
  return (
    <div className={cn("flex h-full flex-col", !studio && "md:flex-row")}>
      <header className={cn("flex shrink-0 items-center gap-3 border-b border-border bg-surface px-3 py-2", studio ? "md:px-6" : "md:hidden")} data-testid="mobile-topbar">
        <IconButton label="Menu" icon={<Menu className="size-4" />} onClick={() => setNavOpen(true)} data-testid="open-nav" />
        <Brand compact={studio} />
        {studio && (
          <Link to="/settings" className="ml-auto flex items-center gap-2 rounded-md px-2 py-1.5 text-xs text-muted hover:bg-surface-2 hover:text-text">
            <Settings className="size-4" /> System
          </Link>
        )}
      </header>
      {navOpen && <div className={cn("fixed inset-0 z-40 bg-black/50", !studio && "md:hidden")} onClick={() => setNavOpen(false)} />}
      <aside
        data-testid="sidebar"
        className={cn(
          "w-60 shrink-0 flex-col border-r border-border bg-surface",
          !studio && "md:static md:flex",
          navOpen ? "fixed inset-y-0 left-0 z-50 flex shadow-xl" : "hidden",
        )}
      >
        <div className="flex items-center justify-between px-5 py-5">
          <Brand />
          <IconButton label="Close menu" className={studio ? undefined : "md:hidden"} icon={<X className="size-4" />} onClick={() => setNavOpen(false)} />
        </div>
        <nav className="space-y-1 px-3">
          <NavItem to="/" end icon={<LayoutDashboard className="size-4" />} label="Dashboard" />
          {inProject && <ProjectNav />}
          <NavItem to="/settings" icon={<Settings className="size-4" />} label="System" />
        </nav>
        <div className="mt-auto">
          <ActiveJobs />
          <div className="space-y-1 border-t border-border px-3 py-3">
            <HardwareChip />
            <div className="flex items-center gap-2 px-3 text-[11px] text-faint">
              {connection === "open" ? <Wifi className="size-3 text-ok" /> : <WifiOff className="size-3 text-warn" />}
              {connection === "open" ? "Live updates connected" : "Reconnecting to backend…"}
            </div>
            <div className="flex items-center gap-2 px-3 text-[11px] text-faint">
              <Gauge className="size-3" /> Local-only · nothing leaves this computer
            </div>
          </div>
        </div>
      </aside>
      <main className="min-h-0 min-w-0 flex-1 overflow-y-auto">
        <Outlet />
      </main>
    </div>
  );
}

function ProjectNav() {
  const location = useLocation();
  const m = location.pathname.match(/^\/projects\/([^/]+)/);
  const projectId = m?.[1];
  if (!projectId) return null;
  return (
    <div className="my-2 space-y-1 border-y border-border py-2">
      <p className="px-3 pb-1 text-[11px] font-semibold tracking-wider text-faint uppercase">Project</p>
      <NavItem to={`/projects/${projectId}`} end icon={<FolderOpen className="size-4" />} label="Workspace" />
    </div>
  );
}
