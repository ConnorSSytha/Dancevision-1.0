import { useMemo, useSyncExternalStore } from "react";
import { jobStore, type ConnectionState } from "@/services/jobs";
import { isActive, type Job } from "@/types/api";

export function useJobs(): Job[] {
  return useSyncExternalStore(jobStore.subscribe, jobStore.getSnapshot);
}

export function useJob(jobId: string | null | undefined): Job | undefined {
  const jobs = useJobs();
  return useMemo(() => (jobId ? jobs.find((j) => j.id === jobId) : undefined), [jobs, jobId]);
}

export function useActiveJobs(filter?: (j: Job) => boolean): Job[] {
  const jobs = useJobs();
  return useMemo(() => jobs.filter((j) => isActive(j.status) && (!filter || filter(j))), [jobs, filter]);
}

/** Most recent job whose target_id matches (e.g. the analysis or video id). */
export function useLatestJobForTarget(targetId: string | null | undefined): Job | undefined {
  const jobs = useJobs();
  return useMemo(() => (targetId ? jobs.find((j) => j.target_id === targetId) : undefined), [jobs, targetId]);
}

export function useJobConnection(): ConnectionState {
  return useSyncExternalStore(jobStore.subscribe, jobStore.getConnection);
}
