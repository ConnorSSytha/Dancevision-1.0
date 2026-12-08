"""API schemas (Pydantic). These are the single source of truth for frontend types:
``scripts/gen_api_types.sh`` exports the OpenAPI document and generates
``frontend/src/types/api.gen.ts``."""

from app.schemas.analysis import (
    AnalysisCreate,
    AnalysisQuality,
    CameraViewEstimate,
    CoverageGap,
    MeshFaces,
    MeshFrame,
    PoseAnalysis,
    PoseData,
)
from app.schemas.common import ErrorResponse, OkResponse, TimeRange
from app.schemas.comparison import (
    AlignmentData,
    AlignmentQuality,
    Comparison,
    ComparisonCreate,
    ComparisonDetail,
    ComparisonOptions,
    ComparisonRealign,
    ComparisonResult,
    ComparisonSummary,
    ComparisonUpdate,
    CountMark,
    FeaturePair,
    Finding,
    Measurement,
    PracticeSuggestion,
    RegionScore,
    SyncAnchor,
    TimeSeriesData,
    TimingSummary,
    UnreliableSection,
)
from app.schemas.jobs import Job, JobEvent
from app.schemas.precision3d import (
    Correction3D,
    Metric3D,
    Motion3DBackend,
    Precision3DResult,
    Precision3DState,
    Replay3D,
)
from app.schemas.progress import (
    DashboardData,
    DashboardTotals,
    FeatureTrend,
    ProgressHistory,
    ProgressPoint,
    RecentSession,
    RecurringFinding,
)
from app.schemas.projects import Project, ProjectCreate, ProjectDetail, ProjectStats, ProjectUpdate
from app.schemas.segmentation import (
    MaskFrame,
    MaskFrames,
    SegmentationCorrection,
    SegmentationCreate,
    SegmentationPrompt,
    SegmentationQuality,
    SegmentationTrack,
)
from app.schemas.settings import UserPreferences
from app.schemas.system import (
    AcceleratorInfo,
    BackendStatus,
    DeviceValidation,
    HardwareInfo,
    ModelAsset,
    PrivacyInfo,
    StorageInfo,
    SystemStatus,
)
from app.schemas.videos import BeatInfo, DancerSelection, DetectedPerson, PeopleDetection, Video, VideoUpdate

__all__ = [name for name in dir() if not name.startswith("_")]
