"""
SQLAlchemy ORM models for SmartSpace Analytics Platform.
All tables use UTC timestamps and UUID primary keys.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    Boolean, Column, DateTime, Enum, Float, ForeignKey,
    Integer, JSON, String, Text,
)
from sqlalchemy.orm import relationship

from backend.database.connection import Base


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _uuid() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Users & Auth
# ---------------------------------------------------------------------------

class User(Base):
    __tablename__ = "users"

    id            = Column(String(36), primary_key=True, default=_uuid)
    email         = Column(String(255), unique=True, nullable=False, index=True)
    username      = Column(String(100), unique=True, nullable=False)
    hashed_password = Column(String(255), nullable=False)
    full_name     = Column(String(255), nullable=True)
    role          = Column(Enum("admin", "analyst", "viewer", name="user_role"),
                           nullable=False, default="viewer")
    is_active     = Column(Boolean, default=True, nullable=False)
    created_at    = Column(DateTime(timezone=True), default=_now, nullable=False)
    last_login    = Column(DateTime(timezone=True), nullable=True)

    sessions      = relationship("Session", back_populates="user", cascade="all, delete-orphan")
    alerts_acknowledged = relationship("AlertEvent", back_populates="acknowledged_by_user")


# ---------------------------------------------------------------------------
# Monitoring Sessions
# ---------------------------------------------------------------------------

class Session(Base):
    __tablename__ = "sessions"

    id            = Column(String(36), primary_key=True, default=_uuid)
    user_id       = Column(String(36), ForeignKey("users.id"), nullable=True)
    mode          = Column(String(20), nullable=False, default="simulation")
    max_capacity  = Column(Integer, nullable=False, default=10)
    started_at    = Column(DateTime(timezone=True), default=_now, nullable=False)
    ended_at      = Column(DateTime(timezone=True), nullable=True)
    total_frames  = Column(Integer, default=0, nullable=False)
    notes         = Column(Text, nullable=True)

    user          = relationship("User", back_populates="sessions")
    frames        = relationship("FrameRecord", back_populates="session",
                                 cascade="all, delete-orphan")


# ---------------------------------------------------------------------------
# Frame Records (per-inference snapshot)
# ---------------------------------------------------------------------------

class FrameRecord(Base):
    __tablename__ = "frame_records"

    id               = Column(String(36), primary_key=True, default=_uuid)
    session_id       = Column(String(36), ForeignKey("sessions.id"), nullable=False, index=True)
    frame_seq        = Column(Integer, nullable=False)
    captured_at      = Column(DateTime(timezone=True), default=_now, nullable=False, index=True)

    # Occupancy
    occupancy        = Column(Integer, nullable=False, default=0)
    max_capacity     = Column(Integer, nullable=False, default=10)
    overcapacity     = Column(Boolean, default=False, nullable=False)

    # Posture
    posture_state    = Column(String(20), nullable=False, default="Unknown")
    posture_score    = Column(Float, nullable=True)
    shoulder_ear_angle = Column(Float, nullable=True)
    forward_head_dist  = Column(Float, nullable=True)
    symmetry_score     = Column(Float, nullable=True)

    # Engagement
    engagement_score = Column(Float, nullable=True)

    # Telemetry
    inference_latency_ms = Column(Float, nullable=True)
    fps              = Column(Float, nullable=True)
    cpu_pct          = Column(Float, nullable=True)
    memory_pct       = Column(Float, nullable=True)

    # Model flags
    yolo_active      = Column(Boolean, default=False, nullable=False)
    mediapipe_active = Column(Boolean, default=False, nullable=False)

    # Raw detection metadata
    detection_meta   = Column(JSON, nullable=True)

    session          = relationship("Session", back_populates="frames")


# ---------------------------------------------------------------------------
# Occupancy History (aggregated, for analytics)
# ---------------------------------------------------------------------------

class OccupancyHistory(Base):
    __tablename__ = "occupancy_history"

    id           = Column(String(36), primary_key=True, default=_uuid)
    session_id   = Column(String(36), ForeignKey("sessions.id"), nullable=False, index=True)
    recorded_at  = Column(DateTime(timezone=True), default=_now, nullable=False, index=True)
    occupancy    = Column(Integer, nullable=False)
    max_capacity = Column(Integer, nullable=False)
    hour_of_day  = Column(Integer, nullable=False)
    day_of_week  = Column(Integer, nullable=False)


# ---------------------------------------------------------------------------
# Posture History (aggregated)
# ---------------------------------------------------------------------------

class PostureHistory(Base):
    __tablename__ = "posture_history"

    id              = Column(String(36), primary_key=True, default=_uuid)
    session_id      = Column(String(36), ForeignKey("sessions.id"), nullable=False, index=True)
    recorded_at     = Column(DateTime(timezone=True), default=_now, nullable=False, index=True)
    posture_state   = Column(String(20), nullable=False)
    posture_score   = Column(Float, nullable=True)
    duration_seconds = Column(Float, nullable=True)


# ---------------------------------------------------------------------------
# Engagement History (aggregated)
# ---------------------------------------------------------------------------

class EngagementHistory(Base):
    __tablename__ = "engagement_history"

    id               = Column(String(36), primary_key=True, default=_uuid)
    session_id       = Column(String(36), ForeignKey("sessions.id"), nullable=False, index=True)
    recorded_at      = Column(DateTime(timezone=True), default=_now, nullable=False, index=True)
    engagement_score = Column(Float, nullable=False)
    window_minutes   = Column(Integer, default=5, nullable=False)


# ---------------------------------------------------------------------------
# Alerts
# ---------------------------------------------------------------------------

class AlertEvent(Base):
    __tablename__ = "alert_events"

    id                  = Column(String(36), primary_key=True, default=_uuid)
    session_id          = Column(String(36), ForeignKey("sessions.id"), nullable=True, index=True)
    alert_type          = Column(String(50), nullable=False, index=True)
    severity            = Column(Enum("info", "warning", "critical", name="alert_severity"),
                                  nullable=False, default="warning")
    message             = Column(Text, nullable=False)
    context             = Column(JSON, nullable=True)
    triggered_at        = Column(DateTime(timezone=True), default=_now, nullable=False, index=True)
    acknowledged        = Column(Boolean, default=False, nullable=False)
    acknowledged_at     = Column(DateTime(timezone=True), nullable=True)
    acknowledged_by     = Column(String(36), ForeignKey("users.id"), nullable=True)
    resolved            = Column(Boolean, default=False, nullable=False)
    resolved_at         = Column(DateTime(timezone=True), nullable=True)

    acknowledged_by_user = relationship("User", back_populates="alerts_acknowledged")


# ---------------------------------------------------------------------------
# ML Experiments
# ---------------------------------------------------------------------------

class MLExperiment(Base):
    __tablename__ = "ml_experiments"

    id              = Column(String(36), primary_key=True, default=_uuid)
    name            = Column(String(255), nullable=False)
    model_type      = Column(String(100), nullable=False)
    version         = Column(String(50), nullable=False)
    status          = Column(String(30), nullable=False, default="pending")
    hyperparams     = Column(JSON, nullable=True)
    metrics         = Column(JSON, nullable=True)
    artifact_path   = Column(String(500), nullable=True)
    created_at      = Column(DateTime(timezone=True), default=_now, nullable=False)
    completed_at    = Column(DateTime(timezone=True), nullable=True)
    created_by      = Column(String(36), ForeignKey("users.id"), nullable=True)
    notes           = Column(Text, nullable=True)
