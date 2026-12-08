/**
 * React Query hooks for every backend resource. Live updates arrive via the job WebSocket
 * (see JobEventsBridge in src/main.tsx, which invalidates these keys); queries for in-progress
 * entities also poll as a fallback in case the socket drops.
 */
import { useMutation, useQuery, useQueryClient, type QueryClient } from "@tanstack/react-query";
import { api, type MaskQuery, type PoseQuery, type UploadVideoFields } from "@/services/api";
import { jobStore } from "@/services/jobs";
import {
  isActive,
  type Engine3D,
  type AnalysisCreate,
  type ComparisonCreate,
  type ComparisonRealign,
  type ComparisonUpdate,
  type Job,
  type ProjectCreate,
  type ProjectUpdate,
  type SegmentationCorrection,
  type SegmentationCreate,
  type SegmentationPromptInput,
  type UserPreferencesInput,
  type VideoUpdate,
  type PracticeData,
  type RepairRequest,
  type UseAnalysisRequest,
} from "@/types/api";

export const qk = {
  dashboard: ["dashboard"] as const,
  projects: ["projects"] as const,
  project: (id: string) => ["project", id] as const,
  video: (id: string) => ["video", id] as const,
  analyses: (videoId: string) => ["analyses", videoId] as const,
  analysis: (id: string) => ["analysis", id] as const,
  poses: (id: string, q: PoseQuery) => ["poses", id, q] as const,
  segmentations: (videoId: string) => ["segmentations", videoId] as const,
  segmentation: (id: string) => ["segmentation", id] as const,
  masks: (id: string, q: MaskQuery) => ["masks", id, q] as const,
  comparisons: (projectId: string) => ["comparisons", projectId] as const,
  comparison: (id: string) => ["comparison", id] as const,
  takeComparison: (id: string, q: object) => ["take-comparison", id, q] as const,
  comparisonAudioPreview: (id: string, offset: number) => ["comparison-audio-preview", id, offset] as const,
  comparisonBeats: (id: string) => ["comparison-beats", id] as const,
  practice: (id: string) => ["comparison-practice", id] as const,
  precision3d: (id: string, engine: string) => ["comparison-precision3d", id, engine] as const,
  progress: (projectId: string, ref?: string | null) => ["progress", projectId, ref ?? null] as const,
  recent: ["recent"] as const,
  beats: (videoId: string) => ["beats", videoId] as const,
  system: ["system"] as const,
  settings: ["settings"] as const,
};

const POLL_MS = 2500;

// ====================================================================== queries
export const useDashboard = () => useQuery({ queryKey: qk.dashboard, queryFn: api.dashboard });

export const useProjects = () => useQuery({ queryKey: qk.projects, queryFn: api.listProjects });

export const useProject = (id: string | undefined) =>
  useQuery({
    queryKey: qk.project(id ?? ""),
    queryFn: () => api.getProject(id!),
    enabled: !!id,
    refetchInterval: (q) =>
      q.state.data?.videos.some((v) => v.status === "processing") ||
      q.state.data?.comparisons.some((c) => isActive(c.status))
        ? POLL_MS
        : false,
  });

export const useVideo = (id: string | undefined | null) =>
  useQuery({
    queryKey: qk.video(id ?? ""),
    queryFn: () => api.getVideo(id!),
    enabled: !!id,
    refetchInterval: (q) => (q.state.data?.status === "processing" ? POLL_MS : false),
  });

export const useAnalyses = (videoId: string | undefined | null) =>
  useQuery({
    queryKey: qk.analyses(videoId ?? ""),
    queryFn: () => api.listAnalyses(videoId!),
    enabled: !!videoId,
    refetchInterval: (q) => (q.state.data?.some((a) => isActive(a.status)) ? POLL_MS : false),
  });

export const useAnalysis = (id: string | undefined | null) =>
  useQuery({
    queryKey: qk.analysis(id ?? ""),
    queryFn: () => api.getAnalysis(id!),
    enabled: !!id,
    refetchInterval: (q) => (isActive(q.state.data?.status) ? POLL_MS : false),
  });

/** Pose arrays are immutable once an analysis completes — cache forever. */
export const usePoseData = (analysisId: string | undefined | null, q: PoseQuery = {}, enabled = true) =>
  useQuery({
    queryKey: qk.poses(analysisId ?? "", q),
    queryFn: () => api.getPoses(analysisId!, q),
    enabled: !!analysisId && enabled,
    staleTime: Infinity,
    gcTime: 10 * 60_000,
  });

export const useSegmentations = (videoId: string | undefined | null) =>
  useQuery({
    queryKey: qk.segmentations(videoId ?? ""),
    queryFn: () => api.listSegmentations(videoId!),
    enabled: !!videoId,
    refetchInterval: (q) => (q.state.data?.some((s) => isActive(s.status)) ? POLL_MS : false),
  });

export const useSegmentation = (id: string | undefined | null) =>
  useQuery({
    queryKey: qk.segmentation(id ?? ""),
    queryFn: () => api.getSegmentation(id!),
    enabled: !!id,
    refetchInterval: (q) => (isActive(q.state.data?.status) ? POLL_MS : false),
  });

export const useMasks = (segmentationId: string | undefined | null, q: MaskQuery = {}, enabled = true) =>
  useQuery({
    queryKey: qk.masks(segmentationId ?? "", q),
    queryFn: () => api.getMasks(segmentationId!, q),
    enabled: !!segmentationId && enabled,
    staleTime: 60_000,
  });

export const useComparisons = (projectId: string | undefined) =>
  useQuery({
    queryKey: qk.comparisons(projectId ?? ""),
    queryFn: () => api.listComparisons(projectId!),
    enabled: !!projectId,
    refetchInterval: (q) => (q.state.data?.some((c) => isActive(c.status)) ? POLL_MS : false),
  });

export const useComparison = (id: string | undefined | null) =>
  useQuery({
    queryKey: qk.comparison(id ?? ""),
    queryFn: () => api.getComparison(id!),
    enabled: !!id,
    refetchInterval: (q) => (isActive(q.state.data?.status) || isActive(q.state.data?.pending_realign?.status) ? POLL_MS : false),
  });

export const useProgress = (projectId: string | undefined, referenceVideoId?: string | null) =>
  useQuery({
    queryKey: qk.progress(projectId ?? "", referenceVideoId),
    queryFn: () => api.getProgress(projectId!, referenceVideoId),
    enabled: !!projectId,
  });

export const useRecentSessions = (limit = 10) =>
  useQuery({ queryKey: [...qk.recent, limit], queryFn: () => api.recentSessions(limit) });

export const useBeats = (videoId: string | undefined | null, enabled = true) =>
  useQuery({
    queryKey: qk.beats(videoId ?? ""),
    queryFn: () => api.getBeats(videoId!),
    enabled: !!videoId && enabled,
    staleTime: Infinity,
  });

export const useSystemStatus = () =>
  useQuery({
    queryKey: qk.system,
    queryFn: api.systemStatus,
    refetchInterval: (q) => (q.state.data?.validation_in_progress || !q.state.data?.hardware ? 3000 : 30_000),
  });

export const useSettings = () => useQuery({ queryKey: qk.settings, queryFn: api.getSettings, staleTime: 60_000 });

// ====================================================================== mutations
/** Seed the live job store with a job returned by a REST call (WebSocket will update it). */
const seedJob = (job: Job | null | undefined) => {
  if (job) jobStore.upsert([job]);
};

export function useCreateProject() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: ProjectCreate) => api.createProject(body),
    onSuccess: (p) => {
      qc.setQueryData(qk.project(p.id), p);
      void qc.invalidateQueries({ queryKey: qk.projects });
      void qc.invalidateQueries({ queryKey: qk.dashboard });
    },
  });
}

export function useUpdateProject(id: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: ProjectUpdate) => api.updateProject(id, body),
    onSuccess: (p) => {
      qc.setQueryData(qk.project(id), p);
      void qc.invalidateQueries({ queryKey: qk.projects });
    },
  });
}

export function useDeleteProject() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (id: string) => api.deleteProject(id),
    onSuccess: (_r, id) => {
      qc.removeQueries({ queryKey: qk.project(id) });
      void qc.invalidateQueries({ queryKey: qk.projects });
      void qc.invalidateQueries({ queryKey: qk.dashboard });
      void qc.invalidateQueries({ queryKey: qk.recent });
    },
  });
}

export function useDeleteProjectDerived(id: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: () => api.deleteProjectDerived(id),
    onSuccess: () => invalidateProjectTree(qc, id),
  });
}

export function useUploadVideo(projectId: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (args: {
      file: Blob;
      fields: UploadVideoFields;
      onProgress?: (f: number) => void;
      signal?: AbortSignal;
      filename?: string;
    }) => api.uploadVideo(projectId, args.file, args.fields, args.onProgress, args.signal, args.filename),
    onSuccess: (video) => {
      qc.setQueryData(qk.video(video.id), video);
      void qc.invalidateQueries({ queryKey: qk.project(projectId) });
      void qc.invalidateQueries({ queryKey: qk.projects });
      void qc.invalidateQueries({ queryKey: qk.dashboard });
    },
  });
}

export function useUpdateVideo(videoId: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: VideoUpdate) => api.updateVideo(videoId, body),
    onSuccess: (video) => {
      qc.setQueryData(qk.video(videoId), video);
      void qc.invalidateQueries({ queryKey: qk.project(video.project_id) });
    },
  });
}

export function useReprocessVideo() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (videoId: string) => api.reprocessVideo(videoId),
    onSuccess: (video) => {
      qc.setQueryData(qk.video(video.id), video);
      if (video.ingest_job_id) void api.getJob(video.ingest_job_id).then(seedJob).catch(() => undefined);
      void qc.invalidateQueries({ queryKey: qk.project(video.project_id) });
    },
  });
}

export function useDeleteVideo(projectId: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (videoId: string) => api.deleteVideo(videoId),
    onSuccess: (_r, videoId) => {
      qc.removeQueries({ queryKey: qk.video(videoId) });
      invalidateProjectTree(qc, projectId);
    },
  });
}

export function useDetectPeople() {
  return useMutation({
    mutationFn: ({ videoId, timeS }: { videoId: string; timeS: number }) => api.detectPeople(videoId, timeS),
  });
}

export function useCreateAnalysis() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ videoId, body }: { videoId: string; body: AnalysisCreate }) => api.createAnalysis(videoId, body),
    onSuccess: (a) => {
      qc.setQueryData(qk.analysis(a.id), a);
      void qc.invalidateQueries({ queryKey: qk.analyses(a.video_id) });
      if (a.job_id) void api.getJob(a.job_id).then(seedJob).catch(() => undefined);
    },
  });
}

export function useDeleteAnalysis() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ id }: { id: string; videoId: string }) => api.deleteAnalysis(id),
    onSuccess: (_r, { id, videoId }) => {
      qc.removeQueries({ queryKey: qk.analysis(id) });
      qc.removeQueries({ queryKey: ["poses", id] });
      void qc.invalidateQueries({ queryKey: qk.analyses(videoId) });
      void qc.invalidateQueries({ queryKey: ["comparisons"] });
    },
  });
}

export function useSegmentPreview() {
  return useMutation({
    mutationFn: ({ videoId, prompt }: { videoId: string; prompt: SegmentationPromptInput }) =>
      api.segmentPreview(videoId, prompt),
  });
}

export function useCreateSegmentation() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ videoId, body }: { videoId: string; body: SegmentationCreate }) =>
      api.createSegmentation(videoId, body),
    onSuccess: (s) => {
      qc.setQueryData(qk.segmentation(s.id), s);
      void qc.invalidateQueries({ queryKey: qk.segmentations(s.video_id) });
      if (s.job_id) void api.getJob(s.job_id).then(seedJob).catch(() => undefined);
    },
  });
}

export function useAddCorrection() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ id, body }: { id: string; body: SegmentationCorrection }) => api.addCorrection(id, body),
    onSuccess: (s) => {
      qc.setQueryData(qk.segmentation(s.id), s);
      void qc.invalidateQueries({ queryKey: ["masks", s.id] });
      void qc.invalidateQueries({ queryKey: qk.segmentations(s.video_id) });
      if (s.job_id) void api.getJob(s.job_id).then(seedJob).catch(() => undefined);
    },
  });
}

export function useDeleteSegmentation() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ id }: { id: string; videoId: string }) => api.deleteSegmentation(id),
    onSuccess: (_r, { id, videoId }) => {
      qc.removeQueries({ queryKey: qk.segmentation(id) });
      void qc.invalidateQueries({ queryKey: qk.segmentations(videoId) });
    },
  });
}

export function useCreateComparison(projectId: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: ComparisonCreate) => api.createComparison(projectId, body),
    onSuccess: (c) => {
      void qc.invalidateQueries({ queryKey: qk.comparisons(projectId) });
      void qc.invalidateQueries({ queryKey: qk.project(projectId) });
      if (c.job_id) void api.getJob(c.job_id).then(seedJob).catch(() => undefined);
    },
  });
}

export const useTakeComparison = (id: string | undefined, q: { feature?: string; start?: number; end?: number }, enabled = true) =>
  useQuery({
    queryKey: qk.takeComparison(id ?? "", q),
    queryFn: () => api.takeComparison(id!, q),
    enabled: !!id && enabled,
    retry: false,
  });

export const useComparisonAudioPreview = (id: string, offset: number) =>
  useQuery({
    queryKey: qk.comparisonAudioPreview(id, offset),
    queryFn: () => api.comparisonAudioPreview(id, offset),
    staleTime: 60_000,
    retry: false,
  });

export const useComparisonBeats = (id: string) =>
  useQuery({ queryKey: qk.comparisonBeats(id), queryFn: () => api.comparisonBeats(id), staleTime: Infinity, retry: false });

export const usePractice = (id: string) => useQuery({ queryKey: qk.practice(id), queryFn: () => api.getPractice(id), staleTime: Infinity });

export function useSavePractice(id: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: PracticeData) => api.putPractice(id, body),
    onSuccess: (saved) => qc.setQueryData(qk.practice(id), saved),
  });
}

/** Precision 3D state; polls while its job (or the pose analyses it waits for) is running. */
export const usePrecision3D = (id: string, engine: Engine3D = "mediapipe") =>
  useQuery({
    queryKey: qk.precision3d(id, engine),
    queryFn: () => api.precision3d(id, engine),
    refetchInterval: (q) => (q.state.data?.job && isActive(q.state.data.job.status) ? 2000 : false),
  });

export function useStartPrecision3D(id: string, engine: Engine3D = "mediapipe") {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: () => api.startPrecision3d(id, engine),
    onSuccess: (state) => {
      qc.setQueryData(qk.precision3d(id, engine), state);
      for (const jid of [state.job?.id, ...Object.values(state.analysis_jobs ?? {})]) {
        if (jid) void api.getJob(jid).then(seedJob).catch(() => undefined);
      }
    },
  });
}

export function useRepairTracking(id: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: RepairRequest) => api.repairTracking(id, body),
    onSuccess: (c) => {
      void qc.invalidateQueries({ queryKey: qk.comparison(id) });
      if (c.job_id) void api.getJob(c.job_id).then(seedJob).catch(() => undefined);
    },
  });
}

export function useSwapAnalysis(id: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: UseAnalysisRequest) => api.useAnalysis(id, body),
    onSuccess: () => void qc.invalidateQueries({ queryKey: qk.comparison(id) }),
  });
}

export function useRealignComparison(id: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: ComparisonRealign) => api.realignComparison(id, body),
    onSuccess: (c) => {
      void qc.invalidateQueries({ queryKey: qk.comparison(id) });
      void qc.invalidateQueries({ queryKey: qk.comparisons(c.project_id) });
      if (c.job_id) void api.getJob(c.job_id).then(seedJob).catch(() => undefined);
    },
  });
}

export function useUpdateComparison(id: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: ComparisonUpdate) => api.updateComparison(id, body),
    onSuccess: (c) => {
      void qc.invalidateQueries({ queryKey: qk.comparison(id) });
      void qc.invalidateQueries({ queryKey: qk.comparisons(c.project_id) });
    },
  });
}

export function useDeleteComparison(projectId: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (id: string) => api.deleteComparison(id),
    onSuccess: (_r, id) => {
      qc.removeQueries({ queryKey: qk.comparison(id) });
      invalidateProjectTree(qc, projectId);
    },
  });
}

export function useUpdateSettings() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (prefs: UserPreferencesInput) => api.updateSettings(prefs),
    onSuccess: (p) => qc.setQueryData(qk.settings, p),
  });
}

export function useValidateModels() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: api.validateModels,
    onSuccess: (job) => {
      seedJob(job);
      void qc.invalidateQueries({ queryKey: qk.system });
    },
  });
}

export function useDownloadModel() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (assetId: string) => api.downloadModel(assetId),
    onSuccess: (job) => {
      seedJob(job);
      void qc.invalidateQueries({ queryKey: qk.system });
    },
  });
}

export function useDeleteModel() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (assetId: string) => api.deleteModel(assetId),
    onSuccess: () => void qc.invalidateQueries({ queryKey: qk.system }),
  });
}

export function useUnloadBackend() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (backendId: string) => api.unloadBackend(backendId),
    onSuccess: () => void qc.invalidateQueries({ queryKey: qk.system }),
  });
}

export function useCancelJob() {
  return useMutation({ mutationFn: (id: string) => api.cancelJob(id), onSuccess: seedJob });
}

export function useRetryJob() {
  return useMutation({ mutationFn: (id: string) => api.retryJob(id), onSuccess: seedJob });
}

export function useDeleteAllData() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: api.deleteAllData,
    onSuccess: () => void qc.invalidateQueries(),
  });
}

// ====================================================================== invalidation
export function invalidateProjectTree(qc: QueryClient, projectId: string | null | undefined): void {
  if (projectId) {
    void qc.invalidateQueries({ queryKey: qk.project(projectId) });
    void qc.invalidateQueries({ queryKey: qk.comparisons(projectId) });
    void qc.invalidateQueries({ queryKey: ["progress", projectId] });
  }
  void qc.invalidateQueries({ queryKey: qk.projects });
  void qc.invalidateQueries({ queryKey: qk.dashboard });
  void qc.invalidateQueries({ queryKey: qk.recent });
}

/** Called for every job update from the WebSocket: refresh whatever the job affected. */
export function invalidateForJob(qc: QueryClient, job: Job): void {
  const t = job.target_id;
  switch (job.type) {
    case "ingest_video":
      if (t) void qc.invalidateQueries({ queryKey: qk.video(t) });
      invalidateProjectTree(qc, job.project_id);
      break;
    case "pose_analysis":
      if (t) void qc.invalidateQueries({ queryKey: qk.analysis(t) });
      void qc.invalidateQueries({ queryKey: ["analyses"] });
      if (job.project_id) void qc.invalidateQueries({ queryKey: qk.project(job.project_id) });
      break;
    case "segmentation":
      if (t) {
        void qc.invalidateQueries({ queryKey: qk.segmentation(t) });
        void qc.invalidateQueries({ queryKey: ["masks", t] });
      }
      void qc.invalidateQueries({ queryKey: ["segmentations"] });
      break;
    case "comparison":
      if (t) void qc.invalidateQueries({ queryKey: qk.comparison(t) });
      invalidateProjectTree(qc, job.project_id);
      break;
    case "validate_models":
    case "download_model":
      void qc.invalidateQueries({ queryKey: qk.system });
      break;
    case "beat_analysis":
      if (t) void qc.invalidateQueries({ queryKey: qk.beats(t) });
      break;
  }
}
