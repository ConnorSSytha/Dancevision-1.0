/**
 * Friendly aliases for the generated OpenAPI types (src/types/api.gen.ts).
 * Regenerate with `./scripts/gen_api_types.sh` whenever backend schemas change.
 */
import type { components } from "./api.gen";

type S = components["schemas"];

// Models used in both requests and responses are split by FastAPI into "-Input" (fields with
// defaults optional) and "-Output" (always-present fields required). The plain name is the
// response shape; use the *Input alias for request bodies.

export type AcceleratorInfo = S["AcceleratorInfo"];
export type AlignmentData = S["AlignmentData"];
export type AlignmentQuality = S["AlignmentQuality"];
export type AnalysisCreate = S["AnalysisCreate"];
export type AnalysisQuality = S["AnalysisQuality"];
export type AudioPreview = S["AudioPreview"];
export type BackendStatus = S["BackendStatus"];
export type BeatInfo = S["BeatInfo"];
export type CameraViewEstimate = S["CameraViewEstimate"];
export type Comparison = S["Comparison"];
export type ComparisonCreate = S["ComparisonCreate"];
export type ComparisonDetail = S["ComparisonDetail"];
export type ComparisonOptions = S["ComparisonOptions-Output"];
export type ComparisonOptionsInput = S["ComparisonOptions-Input"];
export type ComparisonRealign = S["ComparisonRealign"];
export type ComparisonResult = S["ComparisonResult"];
export type ComparisonSummary = S["ComparisonSummary"];
export type ComparisonUpdate = S["ComparisonUpdate"];
export type CountMark = S["CountMark"];
export type DancerSelection = S["DancerSelection-Output"];
export type DancerSelectionInput = S["DancerSelection-Input"];
export type DashboardData = S["DashboardData"];
export type DetectedPerson = S["DetectedPerson"];
export type DeviceValidation = S["DeviceValidation"];
export type FeaturePair = S["FeaturePair"];
export type FeatureTrend = S["FeatureTrend"];
export type Finding = S["Finding"];
export type HardwareInfo = S["HardwareInfo"];
export type IdentityGateSummary = S["IdentityGateSummary"];
export type Job = S["Job"];
export type MaskFrame = S["MaskFrame"];
export type MaskFrames = S["MaskFrames"];
export type Measurement = S["Measurement"];
export type MeshFaces = S["MeshFaces"];
export type MeshFrame = S["MeshFrame"];
export type ModelAsset = S["ModelAsset"];
export type OkResponse = S["OkResponse"];
export type PeopleDetection = S["PeopleDetection"];
export type PoseAnalysis = S["PoseAnalysis"];
export type PoseData = S["PoseData"];
export type PracticeSuggestion = S["PracticeSuggestion"];
export type PrivacyInfo = S["PrivacyInfo"];
export type ProgressHistory = S["ProgressHistory"];
export type ProgressPoint = S["ProgressPoint"];
export type Project = S["Project"];
export type ProjectCreate = S["ProjectCreate"];
export type ProjectDetail = S["ProjectDetail"];
export type ProjectStats = S["ProjectStats"];
export type ProjectUpdate = S["ProjectUpdate"];
export type RecentSession = S["RecentSession"];
export type RecoverySummary = S["RecoverySummary"];
export type RecurringFinding = S["RecurringFinding"];
export type RegionScore = S["RegionScore"];
export type SegmentationCorrection = S["SegmentationCorrection"];
export type SegmentationCreate = S["SegmentationCreate"];
export type SegmentationPrompt = S["SegmentationPrompt-Output"];
export type SegmentationPromptInput = S["SegmentationPrompt-Input"];
export type SegmentationQuality = S["SegmentationQuality"];
export type SegmentationTrack = S["SegmentationTrack"];
export type StorageInfo = S["StorageInfo"];
export type SyncAnchor = S["SyncAnchor"];
export type SystemStatus = S["SystemStatus"];
export type TimeSeriesData = S["TimeSeriesData"];
export type TimingSummary = S["TimingSummary"];
export type UnreliableSection = S["UnreliableSection"];
export type UserPreferences = S["UserPreferences-Output"];
export type UserPreferencesInput = S["UserPreferences-Input"];
export type Video = S["Video"];
export type VideoUpdate = S["VideoUpdate"];

export type TaskStatus = Job["status"];
export type JobType = Job["type"];
export type TakeComparison = S["TakeComparison"];
export type BeatSuggestion = S["BeatSuggestion"];
export type RepairRequest = S["RepairRequest"];
export type UseAnalysisRequest = S["UseAnalysisRequest"];
export type Precision3DState = S["Precision3DState"];
export type Engine3D = Precision3DState["engine"];
export type Precision3DResult = S["Precision3DResult"];
export type Correction3D = S["Correction3D"];
export type Metric3D = S["Metric3D"];
export type Replay3D = S["Replay3D"];
export type Side3D = S["Side3D"];
export type Motion3DBackend = S["Motion3DBackend"];
export type PracticeData = S["PracticeData-Input"];
export type ChoreoMarker = S["ChoreoMarker-Input"];
export type BaselineLink = S["BaselineLink-Input"];
export type VideoRole = Video["role"];
export type BodyRegion = Finding["region"];
export type ReliabilityLevel = Finding["reliability"];
export type Severity = Finding["severity"];
export type CameraView = CameraViewEstimate["dominant"];

export interface JobEvent {
  kind: "snapshot" | "job";
  jobs: Job[];
}

export const ACTIVE_STATUSES: ReadonlySet<TaskStatus> = new Set(["queued", "running"]);
export const isActive = (s: TaskStatus | undefined | null): boolean => !!s && ACTIVE_STATUSES.has(s);
