import { useQueries } from "@tanstack/react-query";
import { useMemo } from "react";
import { qk } from "@/hooks/queries";
import { api } from "@/services/api";
import { isActive, type PoseAnalysis } from "@/types/api";

/** Latest *completed* pose analysis per video id (null when none). */
export function useLatestAnalyses(videoIds: string[]): Record<string, PoseAnalysis | null> {
  const results = useQueries({
    queries: videoIds.map((id) => ({
      queryKey: qk.analyses(id),
      queryFn: () => api.listAnalyses(id),
      refetchInterval: (q: { state: { data?: PoseAnalysis[] } }) => (q.state.data?.some((a) => isActive(a.status)) ? 2500 : false),
    })),
  });
  const key = results.map((r) => r.dataUpdatedAt).join(",");
  return useMemo(() => {
    const out: Record<string, PoseAnalysis | null> = {};
    videoIds.forEach((id, i) => {
      const list = results[i]?.data ?? [];
      const done = list.filter((a) => a.status === "completed").sort((a, b) => ((a.completed_at ?? "") < (b.completed_at ?? "") ? 1 : -1));
      out[id] = done[0] ?? null;
    });
    return out;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, videoIds.join(",")]);
}
