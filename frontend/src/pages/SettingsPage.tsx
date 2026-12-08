import { Download, HardDrive, Lock, Moon, Sun } from "lucide-react";
import { useState } from "react";
import { JobProgress } from "@/components/project/JobProgress";
import {
  Badge,
  Button,
  Callout,
  Card,
  CardBody,
  CardHeader,
  ErrorBanner,
  PageHeader,
  SegmentedControl,
  Spinner,
} from "@/components/ui";
import { useDownloadModel, useSystemStatus } from "@/hooks/queries";
import { formatBytes, formatDateTime } from "@/lib/format";

function Row({ label, value }: { label: string; value: React.ReactNode }) {
  return (
    <div className="flex justify-between gap-4 border-b border-border py-2 text-sm last:border-0">
      <span className="text-muted">{label}</span>
      <span className="text-right text-text">{value}</span>
    </div>
  );
}

function ThemeToggle() {
  const [theme, setTheme] = useState<"dark" | "light">(() => (document.documentElement.dataset.theme === "light" ? "light" : "dark"));
  return (
    <SegmentedControl
      value={theme}
      onChange={(t) => {
        setTheme(t);
        document.documentElement.dataset.theme = t;
        try {
          localStorage.setItem("dv-theme", t);
        } catch {
          /* storage unavailable */
        }
      }}
      options={[
        { value: "dark", label: <span className="flex items-center gap-1.5"><Moon className="size-3.5" />Dark</span> },
        { value: "light", label: <span className="flex items-center gap-1.5"><Sun className="size-3.5" />Light</span> },
      ]}
    />
  );
}

export default function SettingsPage() {
  const { data, isLoading, error, refetch } = useSystemStatus();
  const download = useDownloadModel();
  const hw = data?.hardware;
  return (
    <div className="mx-auto max-w-5xl px-4 py-5 md:px-8 md:py-8">
      <PageHeader title="System" subtitle="Hardware, models, storage and privacy for this DanceVision installation." actions={<ThemeToggle />} />
      {error && <ErrorBanner error={error} onRetry={() => void refetch()} className="mb-6" />}
      {isLoading && <Spinner />}
      {data && (
        <div className="space-y-6">
          <Card>
            <CardHeader title="Pose estimation models" subtitle="A device is only used after a real warm-up inference succeeded on it." />
            <CardBody className="space-y-4">
              {data.backends.map((b) => (
                <div key={b.id} className="rounded-xl border border-border bg-surface-2 px-4 py-3" data-testid={`backend-${b.id}`}>
                  <div className="flex flex-wrap items-center gap-2">
                    <p className="text-sm font-medium">{b.name}</p>
                    <Badge tone={b.available ? "ok" : "neutral"}>{b.available ? "available" : "unavailable"}</Badge>
                    {b.loaded && <Badge tone="accent">loaded · {b.active_device}</Badge>}
                  </div>
                  {b.unavailable_reason && <p className="mt-1 text-xs text-muted">{b.unavailable_reason}</p>}
                  {b.validations.length > 0 && (
                    <ul className="mt-2 space-y-1 text-xs">
                      {b.validations.map((v) => (
                        <li key={v.device} className="flex flex-wrap gap-2">
                          <Badge tone={v.ok ? "ok" : "bad"}>{v.device}</Badge>
                          <span className="text-muted">
                            {v.ok ? `warm-up inference OK in ${v.latency_ms?.toFixed(0)} ms` : v.error}
                          </span>
                          <span className="text-faint">{formatDateTime(v.validated_at)}</span>
                        </li>
                      ))}
                    </ul>
                  )}
                  {b.last_processing_fps && <p className="mt-1 text-xs text-faint">Last analysis ran at {b.last_processing_fps.toFixed(1)} frames/s.</p>}
                </div>
              ))}
            </CardBody>
          </Card>

          <Card>
            <CardHeader title="Model files" subtitle={`Stored in ${data.storage.data_dir}/models · downloads are the only network access DanceVision makes`} />
            <CardBody>
              <ul className="divide-y divide-border">
                {data.models
                  .filter((mdl) => mdl.backend_id === "mediapipe_pose")
                  .map((mdl) => (
                    <li key={mdl.id} className="flex flex-wrap items-center gap-3 py-2.5">
                      <div className="min-w-0 flex-1">
                        <p className="text-sm">{mdl.name}</p>
                        <p className="text-[11px] text-faint">
                          {formatBytes(mdl.size_bytes)} · {mdl.license}
                        </p>
                      </div>
                      {mdl.download_job_id ? (
                        <div className="w-48">
                          <JobProgress jobId={mdl.download_job_id} compact />
                        </div>
                      ) : mdl.downloaded ? (
                        <Badge tone="ok">downloaded</Badge>
                      ) : (
                        <Button size="sm" variant="secondary" icon={<Download className="size-3.5" />} onClick={() => download.mutate(mdl.id)} loading={download.isPending}>
                          Download
                        </Button>
                      )}
                    </li>
                  ))}
              </ul>
              {download.isError && <ErrorBanner error={download.error} className="mt-3" />}
            </CardBody>
          </Card>

          <div className="grid gap-6 md:grid-cols-2">
            <Card>
              <CardHeader title="Hardware" subtitle={hw ? `Detected ${formatDateTime(hw.detected_at)}` : "Detecting…"} />
              <CardBody>
                {hw ? (
                  <>
                    <Row label="Computer" value={`${hw.cpu_name} · ${hw.cpu_count} cores`} />
                    <Row label="Memory" value={`${formatBytes(hw.ram_total_bytes)} (${formatBytes(hw.ram_available_bytes)} free)`} />
                    <Row label="System" value={`${hw.os_version} · ${hw.machine}`} />
                    <Row label="Python" value={hw.python_version} />
                    <Row label="MediaPipe" value={hw.library_versions.mediapipe ?? "not installed"} />
                    {hw.accelerators
                      .filter((a) => a.kind !== "cpu")
                      .map((a) => (
                        <div key={a.name} className="mt-3">
                          <Callout tone="info" title={a.name}>
                            {a.notes.join(" ")}
                          </Callout>
                        </div>
                      ))}
                  </>
                ) : (
                  <Spinner />
                )}
              </CardBody>
            </Card>
            <Card>
              <CardHeader icon={<HardDrive className="size-4" />} title="Storage" />
              <CardBody>
                <Row label="Data folder" value={<code className="text-xs">{data.storage.data_dir}</code>} />
                <Row label="Videos" value={formatBytes(data.storage.videos_bytes)} />
                <Row label="Analyses & comparisons" value={formatBytes(data.storage.analysis_bytes)} />
                <Row label="Models" value={formatBytes(data.storage.models_bytes)} />
                <Row label="Free disk space" value={formatBytes(data.storage.disk_free_bytes)} />
              </CardBody>
            </Card>
          </div>

          <Card>
            <CardHeader icon={<Lock className="size-4" />} title="Privacy" />
            <CardBody className="space-y-2 text-sm text-muted">
              <p>
                DanceVision runs entirely on this computer (server bound to <code>{data.privacy.bind_host}</code>). Your videos, poses and results
                never leave it.
              </p>
              <ul className="list-disc space-y-1 pl-5 text-xs">
                {data.privacy.network_features.map((n) => (
                  <li key={n}>{n}</li>
                ))}
                {data.privacy.third_party_notes.map((n) => (
                  <li key={n}>{n}</li>
                ))}
              </ul>
            </CardBody>
          </Card>
        </div>
      )}
    </div>
  );
}
