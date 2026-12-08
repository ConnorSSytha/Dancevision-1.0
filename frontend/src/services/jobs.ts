/**
 * Live job store fed by the backend WebSocket (/api/ws). Reconnects with backoff; on reconnect the
 * server sends a fresh snapshot so the store self-heals. React components read it through the hooks
 * in src/hooks/useJobs.ts (useSyncExternalStore).
 */
import type { Job, JobEvent } from "@/types/api";

type Listener = () => void;
export type ConnectionState = "connecting" | "open" | "closed";
export type JobUpdateHandler = (job: Job, previous: Job | undefined) => void;

const TERMINAL = new Set(["completed", "failed", "cancelled", "interrupted"]);

class JobStore {
  private jobs = new Map<string, Job>();
  private listeners = new Set<Listener>();
  private updateHandlers = new Set<JobUpdateHandler>();
  private snapshot: Job[] = [];
  private ws: WebSocket | null = null;
  private retryMs = 500;
  private stopped = true;
  private keepAlive: ReturnType<typeof setInterval> | null = null;
  connection: ConnectionState = "closed";

  subscribe = (l: Listener): (() => void) => {
    this.listeners.add(l);
    return () => this.listeners.delete(l);
  };

  getSnapshot = (): Job[] => this.snapshot;
  getConnection = (): ConnectionState => this.connection;

  onJobUpdate(handler: JobUpdateHandler): () => void {
    this.updateHandlers.add(handler);
    return () => this.updateHandlers.delete(handler);
  }

  get(id: string | null | undefined): Job | undefined {
    return id ? this.jobs.get(id) : undefined;
  }

  /** Insert/replace jobs (also used to seed from REST responses, e.g. a freshly submitted job). */
  upsert(jobs: Job[]): void {
    let changed = false;
    for (const job of jobs) {
      const prev = this.jobs.get(job.id);
      if (prev && prev.status === job.status && prev.progress === job.progress && prev.message === job.message &&
        prev.stage === job.stage && (prev.warnings?.length ?? 0) === (job.warnings?.length ?? 0) && prev.error === job.error) {
        continue;
      }
      this.jobs.set(job.id, job);
      changed = true;
      for (const h of this.updateHandlers) h(job, prev);
    }
    if (changed) this.emit();
  }

  private emit(): void {
    this.snapshot = [...this.jobs.values()].sort((a, b) => (a.created_at < b.created_at ? 1 : -1));
    for (const l of this.listeners) l();
  }

  private setConnection(state: ConnectionState): void {
    this.connection = state;
    for (const l of this.listeners) l();
  }

  connect(): void {
    if (!this.stopped) return;
    this.stopped = false;
    this.open();
  }

  disconnect(): void {
    this.stopped = true;
    if (this.keepAlive) clearInterval(this.keepAlive);
    this.ws?.close();
    this.ws = null;
  }

  private open(): void {
    if (this.stopped) return;
    const proto = window.location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${window.location.host}/api/ws`);
    this.ws = ws;
    this.setConnection("connecting");
    ws.onopen = () => {
      this.retryMs = 500;
      this.setConnection("open");
      if (this.keepAlive) clearInterval(this.keepAlive);
      this.keepAlive = setInterval(() => ws.readyState === WebSocket.OPEN && ws.send("ping"), 25_000);
    };
    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(String(ev.data)) as JobEvent;
        this.upsert(msg.jobs);
      } catch {
        /* ignore malformed */
      }
    };
    ws.onclose = () => {
      if (this.keepAlive) clearInterval(this.keepAlive);
      this.setConnection("closed");
      if (this.stopped) return;
      const delay = this.retryMs;
      this.retryMs = Math.min(this.retryMs * 2, 10_000);
      setTimeout(() => this.open(), delay);
    };
    ws.onerror = () => ws.close();
  }
}

export const jobStore = new JobStore();

export const isTerminal = (status: string | undefined): boolean => !!status && TERMINAL.has(status);
