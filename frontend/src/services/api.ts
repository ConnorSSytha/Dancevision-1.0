/**
 * Typed client for every DanceVision backend endpoint. Paths/models mirror backend/app/api/*.py.
 */
import type {
  AnalysisCreate,
  AudioPreview,
  BackendStatus,
  BeatInfo,
  BeatSuggestion,
  Comparison,
  ComparisonCreate,
  ComparisonDetail,
  ComparisonRealign,
  ComparisonUpdate,
  DashboardData,
  HardwareInfo,
  Job,
  MaskFrames,
  MeshFaces,
  MeshFrame,
  OkResponse,
  PeopleDetection,
  PoseAnalysis,
  PoseData,
  PracticeData,
  Precision3DState,
  Engine3D,
  ProgressHistory,
  Project,
  ProjectCreate,
  ProjectDetail,
  ProjectUpdate,
  RecentSession,
  RepairRequest,
  SegmentationCorrection,
  SegmentationCreate,
  SegmentationPromptInput,
  SegmentationTrack,
  SystemStatus,
  TakeComparison,
  UseAnalysisRequest,
  UserPreferences,
  UserPreferencesInput,
  Video,
  VideoRole,
  VideoUpdate,
} from "@/types/api";
import { http, uploadWithProgress, withQuery } from "./http";

export interface UploadVideoFields {
  role: VideoRole;
  source?: "upload" | "webcam";
  label?: string;
  reference_video_id?: string | null;
  practice_playback_rate?: number | null;
  practice_section_start_s?: number | null;
  practice_section_end_s?: number | null;
  recording_offset_s?: number | null;
}

export interface PoseQuery {
  start_s?: number;
  end_s?: number;
  stride?: number;
  include_3d?: boolean;
}

export interface MaskQuery {
  start_s?: number;
  end_s?: number;
  max_frames?: number;
}

const enc = encodeURIComponent;

export const api = {
  // ---------------------------------------------------------------- system
  health: () => http.get<{ status: string; version: string }>("/api/health"),
  systemStatus: () => http.get<SystemStatus>("/api/system/status"),
  hardware: (refresh = false) => http.get<HardwareInfo>("/api/system/hardware", { refresh }),
  validateModels: () => http.post<Job>("/api/system/validate"),
  downloadModel: (assetId: string) => http.post<Job>(`/api/system/models/${enc(assetId)}/download`),
  deleteModel: (assetId: string) => http.del<OkResponse>(`/api/system/models/${enc(assetId)}`),
  unloadBackend: (backendId: string) => http.post<BackendStatus>(`/api/system/backends/${enc(backendId)}/unload`),
  deleteAllData: () => http.del<OkResponse>("/api/system/data", { confirm: "DELETE" }),

  // ---------------------------------------------------------------- settings
  getSettings: () => http.get<UserPreferences>("/api/settings"),
  updateSettings: (prefs: UserPreferencesInput) => http.put<UserPreferences>("/api/settings", prefs),

  // ---------------------------------------------------------------- projects
  dashboard: () => http.get<DashboardData>("/api/dashboard"),
  listProjects: () => http.get<Project[]>("/api/projects"),
  createProject: (body: ProjectCreate) => http.post<ProjectDetail>("/api/projects", body),
  getProject: (id: string) => http.get<ProjectDetail>(`/api/projects/${enc(id)}`),
  updateProject: (id: string, body: ProjectUpdate) => http.patch<ProjectDetail>(`/api/projects/${enc(id)}`, body),
  deleteProject: (id: string) => http.del(`/api/projects/${enc(id)}`),
  deleteProjectDerived: (id: string) => http.del<OkResponse>(`/api/projects/${enc(id)}/derived`),

  // ---------------------------------------------------------------- videos
  uploadVideo: (
    projectId: string,
    file: Blob,
    fields: UploadVideoFields,
    onProgress?: (fraction: number) => void,
    signal?: AbortSignal,
    filename?: string,
  ) => {
    const form = new FormData();
    form.append("file", file, filename ?? (file instanceof File ? file.name : "recording.webm"));
    for (const [k, v] of Object.entries(fields)) {
      if (v !== undefined && v !== null) form.append(k, String(v));
    }
    return uploadWithProgress<Video>(`/api/projects/${enc(projectId)}/videos`, form, onProgress, signal);
  },
  listVideos: (projectId: string) => http.get<Video[]>(`/api/projects/${enc(projectId)}/videos`),
  getVideo: (id: string) => http.get<Video>(`/api/videos/${enc(id)}`),
  updateVideo: (id: string, body: VideoUpdate) => http.patch<Video>(`/api/videos/${enc(id)}`, body),
  deleteVideo: (id: string) => http.del(`/api/videos/${enc(id)}`),
  /** Retry processing (ingest) of a video whose processing failed, was cancelled or interrupted. */
  reprocessVideo: (id: string) => http.post<Video>(`/api/videos/${enc(id)}/reprocess`),
  mediaUrl: (id: string) => `/api/videos/${enc(id)}/media`,
  originalUrl: (id: string) => `/api/videos/${enc(id)}/original`,
  thumbnailUrl: (id: string) => `/api/videos/${enc(id)}/thumbnail`,
  frameUrl: (id: string, timeS: number, maxSide = 1280) =>
    withQuery(`/api/videos/${enc(id)}/frame`, { time_s: timeS.toFixed(3), max_side: maxSide }),
  getBeats: (videoId: string) => http.get<BeatInfo>(`/api/videos/${enc(videoId)}/beats`),

  // ---------------------------------------------------------------- analyses
  detectPeople: (videoId: string, timeS: number) =>
    http.post<PeopleDetection>(`/api/videos/${enc(videoId)}/detect-people`, undefined, { time_s: timeS }),
  createAnalysis: (videoId: string, body: AnalysisCreate) =>
    http.post<PoseAnalysis>(`/api/videos/${enc(videoId)}/analyses`, body),
  listAnalyses: (videoId: string) => http.get<PoseAnalysis[]>(`/api/videos/${enc(videoId)}/analyses`),
  getAnalysis: (id: string) => http.get<PoseAnalysis>(`/api/analyses/${enc(id)}`),
  getPoses: (id: string, q: PoseQuery = {}) => http.get<PoseData>(`/api/analyses/${enc(id)}/poses`, { ...q }),
  getMeshFaces: (id: string) => http.get<MeshFaces>(`/api/analyses/${enc(id)}/mesh`),
  getMeshFrame: (id: string, timeS: number) => http.get<MeshFrame>(`/api/analyses/${enc(id)}/mesh/frame`, { time_s: timeS }),
  deleteAnalysis: (id: string) => http.del(`/api/analyses/${enc(id)}`),

  // ---------------------------------------------------------------- segmentation (SAM 2)
  segmentPreview: (videoId: string, prompt: SegmentationPromptInput) =>
    http.post<MaskFrames>(`/api/videos/${enc(videoId)}/segment-preview`, prompt),
  createSegmentation: (videoId: string, body: SegmentationCreate) =>
    http.post<SegmentationTrack>(`/api/videos/${enc(videoId)}/segmentations`, body),
  listSegmentations: (videoId: string) => http.get<SegmentationTrack[]>(`/api/videos/${enc(videoId)}/segmentations`),
  getSegmentation: (id: string) => http.get<SegmentationTrack>(`/api/segmentations/${enc(id)}`),
  getMasks: (id: string, q: MaskQuery = {}) => http.get<MaskFrames>(`/api/segmentations/${enc(id)}/masks`, { ...q }),
  addCorrection: (id: string, body: SegmentationCorrection) =>
    http.post<SegmentationTrack>(`/api/segmentations/${enc(id)}/corrections`, body),
  deleteSegmentation: (id: string) => http.del(`/api/segmentations/${enc(id)}`),

  // ---------------------------------------------------------------- comparisons
  createComparison: (projectId: string, body: ComparisonCreate) =>
    http.post<Comparison>(`/api/projects/${enc(projectId)}/comparisons`, body),
  listComparisons: (projectId: string) => http.get<Comparison[]>(`/api/projects/${enc(projectId)}/comparisons`),
  getComparison: (id: string) => http.get<ComparisonDetail>(`/api/comparisons/${enc(id)}`),
  updateComparison: (id: string, body: ComparisonUpdate) => http.patch<Comparison>(`/api/comparisons/${enc(id)}`, body),
  realignComparison: (id: string, body: ComparisonRealign) =>
    http.post<Comparison>(`/api/comparisons/${enc(id)}/realign`, body),
  deleteComparison: (id: string) => http.del(`/api/comparisons/${enc(id)}`),
  repairTracking: (id: string, body: RepairRequest) => http.post<Comparison>(`/api/comparisons/${enc(id)}/repair`, body),
  useAnalysis: (id: string, body: UseAnalysisRequest) => http.post<Comparison>(`/api/comparisons/${enc(id)}/use-analysis`, body),
  comparisonAudioPreview: (id: string, offset: number) =>
    http.get<AudioPreview>(`/api/comparisons/${enc(id)}/audio-preview`, { offset_s: offset }),
  comparisonBeats: (id: string) => http.get<BeatSuggestion>(`/api/comparisons/${enc(id)}/beats`),
  getPractice: (id: string) => http.get<PracticeData>(`/api/comparisons/${enc(id)}/practice`),
  putPractice: (id: string, body: PracticeData) => http.put<PracticeData>(`/api/comparisons/${enc(id)}/practice`, body),
  precision3d: (id: string, engine: Engine3D = "mediapipe") =>
    http.get<Precision3DState>(`/api/comparisons/${enc(id)}/precision3d`, { engine }),
  startPrecision3d: (id: string, engine: Engine3D = "mediapipe") =>
    http.post<Precision3DState>(`/api/comparisons/${enc(id)}/precision3d`, { engine }),
  takeComparison: (id: string, q: { feature?: string; start?: number; end?: number } = {}) =>
    http.get<TakeComparison>(withQuery(`/api/comparisons/${enc(id)}/take-comparison`, q)),

  // ---------------------------------------------------------------- progress
  getProgress: (projectId: string, referenceVideoId?: string | null) =>
    http.get<ProgressHistory>(`/api/projects/${enc(projectId)}/progress`, { reference_video_id: referenceVideoId ?? undefined }),
  recentSessions: (limit = 10) => http.get<RecentSession[]>("/api/sessions/recent", { limit }),

  // ---------------------------------------------------------------- jobs
  listJobs: (q: { active?: boolean; project_id?: string; target_id?: string; limit?: number } = {}) =>
    http.get<Job[]>("/api/jobs", { ...q }),
  getJob: (id: string) => http.get<Job>(`/api/jobs/${enc(id)}`),
  cancelJob: (id: string) => http.post<Job>(`/api/jobs/${enc(id)}/cancel`),
  retryJob: (id: string) => http.post<Job>(`/api/jobs/${enc(id)}/retry`),
};

export type Api = typeof api;
