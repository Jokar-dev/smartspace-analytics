"""
Pydantic v2 schemas for API request/response validation.
Separated from ORM models to maintain clean layer boundaries.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, EmailStr, Field, field_validator


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------

class LoginRequest(BaseModel):
    username: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int
    user_id: str
    username: str
    role: str


class UserCreate(BaseModel):
    email: EmailStr
    username: str = Field(min_length=3, max_length=100)
    password: str = Field(min_length=8)
    full_name: Optional[str] = None
    role: Literal["admin", "analyst", "viewer"] = "viewer"


class UserResponse(BaseModel):
    id: str
    email: str
    username: str
    full_name: Optional[str]
    role: str
    is_active: bool
    created_at: datetime
    last_login: Optional[datetime]

    model_config = {"from_attributes": True}


class UserUpdate(BaseModel):
    full_name: Optional[str] = None
    role: Optional[Literal["admin", "analyst", "viewer"]] = None
    is_active: Optional[bool] = None


# ---------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------

class SessionCreate(BaseModel):
    mode: Literal["simulation", "camera"] = "simulation"
    max_capacity: int = Field(10, ge=1, le=100)
    notes: Optional[str] = None


class SessionResponse(BaseModel):
    id: str
    user_id: Optional[str]
    mode: str
    max_capacity: int
    started_at: datetime
    ended_at: Optional[datetime]
    total_frames: int
    notes: Optional[str]

    model_config = {"from_attributes": True}


# ---------------------------------------------------------------------------
# Frame inference
# ---------------------------------------------------------------------------

class PostureVector(BaseModel):
    shoulder_ear_angle_deg: float = Field(0.0, ge=0.0, le=90.0)
    forward_head_distance_normalized: float = Field(0.0, ge=0.0, le=1.0)
    symmetry_score: float = Field(1.0, ge=0.0, le=1.0)


class TelemetryMetrics(BaseModel):
    inference_latency_ms: float
    fps: float
    memory_used_mb: float
    memory_total_mb: float
    memory_pct: float
    cpu_pct: float
    uptime_seconds: float


class FrameRequest(BaseModel):
    session_id: str
    mode: Literal["simulation", "camera"] = "simulation"
    max_capacity: int = Field(10, ge=1, le=100)
    camera_index: int = Field(0, ge=0)


class FrameResponse(BaseModel):
    id: str
    session_id: str
    frame_seq: int
    captured_at: datetime
    occupancy: int
    max_capacity: int
    overcapacity: bool
    posture_state: str
    posture_score: float
    posture_vector: PostureVector
    engagement_score: float
    telemetry: TelemetryMetrics
    yolo_active: bool
    mediapipe_active: bool

    model_config = {"from_attributes": True}


# ---------------------------------------------------------------------------
# Analytics
# ---------------------------------------------------------------------------

class AnalyticsSummary(BaseModel):
    period_start: datetime
    period_end: datetime
    total_frames: int
    avg_occupancy: float
    max_occupancy: int
    avg_engagement: float
    posture_distribution: Dict[str, int]
    overcapacity_events: int
    avg_latency_ms: float
    peak_hour: Optional[int]
    peak_occupancy_time: Optional[datetime]


class OccupancyDataPoint(BaseModel):
    timestamp: datetime
    occupancy: int
    max_capacity: int
    utilization_pct: float


class EngagementDataPoint(BaseModel):
    timestamp: datetime
    engagement_score: float
    posture_state: str


class HeatmapCell(BaseModel):
    hour: int
    day_of_week: int
    avg_occupancy: float
    sample_count: int


class DailySummary(BaseModel):
    date: str
    avg_occupancy: float
    max_occupancy: int
    avg_engagement: float
    good_posture_pct: float
    slouched_pct: float
    absent_pct: float
    overcapacity_events: int
    total_frames: int


class WeeklySummary(BaseModel):
    week_start: str
    week_end: str
    daily_summaries: List[DailySummary]
    avg_occupancy: float
    avg_engagement: float


# ---------------------------------------------------------------------------
# Alerts
# ---------------------------------------------------------------------------

class AlertCreate(BaseModel):
    session_id: Optional[str] = None
    alert_type: str
    severity: Literal["info", "warning", "critical"] = "warning"
    message: str
    context: Optional[Dict[str, Any]] = None


class AlertResponse(BaseModel):
    id: str
    session_id: Optional[str]
    alert_type: str
    severity: str
    message: str
    context: Optional[Dict[str, Any]]
    triggered_at: datetime
    acknowledged: bool
    acknowledged_at: Optional[datetime]
    resolved: bool
    resolved_at: Optional[datetime]

    model_config = {"from_attributes": True}


class AlertAcknowledge(BaseModel):
    acknowledged: bool = True


# ---------------------------------------------------------------------------
# ML Pipeline
# ---------------------------------------------------------------------------

class ExperimentCreate(BaseModel):
    name: str = Field(min_length=3, max_length=255)
    model_type: Literal[
        "posture_classifier",
        "engagement_predictor",
        "occupancy_forecaster",
        "anomaly_detector",
    ]
    version: str = "1.0.0"
    hyperparams: Optional[Dict[str, Any]] = None
    notes: Optional[str] = None


class ExperimentResponse(BaseModel):
    id: str
    name: str
    model_type: str
    version: str
    status: str
    hyperparams: Optional[Dict[str, Any]]
    metrics: Optional[Dict[str, Any]]
    artifact_path: Optional[str]
    created_at: datetime
    completed_at: Optional[datetime]
    notes: Optional[str]

    model_config = {"from_attributes": True}


class TrainingResult(BaseModel):
    experiment_id: str
    model_type: str
    status: str
    metrics: Dict[str, float]
    training_samples: int
    validation_samples: int
    training_time_seconds: float
    artifact_path: str


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------

class ReportRequest(BaseModel):
    report_type: Literal["daily", "weekly", "monthly", "custom"]
    start_date: Optional[datetime] = None
    end_date: Optional[datetime] = None
    session_id: Optional[str] = None
    format: Literal["csv", "excel", "pdf"] = "csv"
    include_charts: bool = False
