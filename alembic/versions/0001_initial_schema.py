"""Initial schema — create all SmartSpace tables

Revision ID: 0001_initial_schema
Revises:
Create Date: 2024-01-01 00:00:00.000000
"""
from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0001_initial_schema"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # ── users ──────────────────────────────────────────────────────────────
    op.create_table(
        "users",
        sa.Column("id",              sa.String(36),  primary_key=True),
        sa.Column("email",           sa.String(255), nullable=False, unique=True),
        sa.Column("username",        sa.String(100), nullable=False, unique=True),
        sa.Column("hashed_password", sa.String(255), nullable=False),
        sa.Column("full_name",       sa.String(255), nullable=True),
        sa.Column("role",            sa.String(20),  nullable=False, server_default="viewer"),
        sa.Column("is_active",       sa.Boolean(),   nullable=False, server_default=sa.true()),
        sa.Column("created_at",      sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_login",      sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_users_email",    "users", ["email"],    unique=True)
    op.create_index("ix_users_username", "users", ["username"], unique=True)

    # ── sessions ───────────────────────────────────────────────────────────
    op.create_table(
        "sessions",
        sa.Column("id",           sa.String(36),  primary_key=True),
        sa.Column("user_id",      sa.String(36),  sa.ForeignKey("users.id"), nullable=True),
        sa.Column("mode",         sa.String(20),  nullable=False, server_default="simulation"),
        sa.Column("max_capacity", sa.Integer(),   nullable=False, server_default="10"),
        sa.Column("started_at",   sa.DateTime(timezone=True), nullable=False),
        sa.Column("ended_at",     sa.DateTime(timezone=True), nullable=True),
        sa.Column("total_frames", sa.Integer(),   nullable=False, server_default="0"),
        sa.Column("notes",        sa.Text(),      nullable=True),
    )

    # ── frame_records ──────────────────────────────────────────────────────
    op.create_table(
        "frame_records",
        sa.Column("id",                  sa.String(36), primary_key=True),
        sa.Column("session_id",          sa.String(36), sa.ForeignKey("sessions.id"), nullable=False),
        sa.Column("frame_seq",           sa.Integer(),  nullable=False),
        sa.Column("captured_at",         sa.DateTime(timezone=True), nullable=False),
        sa.Column("occupancy",           sa.Integer(),  nullable=False, server_default="0"),
        sa.Column("max_capacity",        sa.Integer(),  nullable=False, server_default="10"),
        sa.Column("overcapacity",        sa.Boolean(),  nullable=False, server_default=sa.false()),
        sa.Column("posture_state",       sa.String(20), nullable=False, server_default="Unknown"),
        sa.Column("posture_score",       sa.Float(),    nullable=True),
        sa.Column("shoulder_ear_angle",  sa.Float(),    nullable=True),
        sa.Column("forward_head_dist",   sa.Float(),    nullable=True),
        sa.Column("symmetry_score",      sa.Float(),    nullable=True),
        sa.Column("engagement_score",    sa.Float(),    nullable=True),
        sa.Column("inference_latency_ms", sa.Float(),   nullable=True),
        sa.Column("fps",                 sa.Float(),    nullable=True),
        sa.Column("cpu_pct",             sa.Float(),    nullable=True),
        sa.Column("memory_pct",          sa.Float(),    nullable=True),
        sa.Column("yolo_active",         sa.Boolean(),  nullable=False, server_default=sa.false()),
        sa.Column("mediapipe_active",    sa.Boolean(),  nullable=False, server_default=sa.false()),
        sa.Column("detection_meta",      sa.JSON(),     nullable=True),
    )
    op.create_index("ix_frame_records_session_id",  "frame_records", ["session_id"])
    op.create_index("ix_frame_records_captured_at", "frame_records", ["captured_at"])

    # ── occupancy_history ──────────────────────────────────────────────────
    op.create_table(
        "occupancy_history",
        sa.Column("id",           sa.String(36), primary_key=True),
        sa.Column("session_id",   sa.String(36), sa.ForeignKey("sessions.id"), nullable=False),
        sa.Column("recorded_at",  sa.DateTime(timezone=True), nullable=False),
        sa.Column("occupancy",    sa.Integer(),  nullable=False),
        sa.Column("max_capacity", sa.Integer(),  nullable=False),
        sa.Column("hour_of_day",  sa.Integer(),  nullable=False),
        sa.Column("day_of_week",  sa.Integer(),  nullable=False),
    )
    op.create_index("ix_occupancy_history_session_id",  "occupancy_history", ["session_id"])
    op.create_index("ix_occupancy_history_recorded_at", "occupancy_history", ["recorded_at"])

    # ── posture_history ────────────────────────────────────────────────────
    op.create_table(
        "posture_history",
        sa.Column("id",               sa.String(36), primary_key=True),
        sa.Column("session_id",       sa.String(36), sa.ForeignKey("sessions.id"), nullable=False),
        sa.Column("recorded_at",      sa.DateTime(timezone=True), nullable=False),
        sa.Column("posture_state",    sa.String(20), nullable=False),
        sa.Column("posture_score",    sa.Float(),    nullable=True),
        sa.Column("duration_seconds", sa.Float(),    nullable=True),
    )
    op.create_index("ix_posture_history_session_id",  "posture_history", ["session_id"])
    op.create_index("ix_posture_history_recorded_at", "posture_history", ["recorded_at"])

    # ── engagement_history ─────────────────────────────────────────────────
    op.create_table(
        "engagement_history",
        sa.Column("id",               sa.String(36), primary_key=True),
        sa.Column("session_id",       sa.String(36), sa.ForeignKey("sessions.id"), nullable=False),
        sa.Column("recorded_at",      sa.DateTime(timezone=True), nullable=False),
        sa.Column("engagement_score", sa.Float(),    nullable=False),
        sa.Column("window_minutes",   sa.Integer(),  nullable=False, server_default="5"),
    )
    op.create_index("ix_engagement_history_session_id",  "engagement_history", ["session_id"])
    op.create_index("ix_engagement_history_recorded_at", "engagement_history", ["recorded_at"])

    # ── alert_events ───────────────────────────────────────────────────────
    op.create_table(
        "alert_events",
        sa.Column("id",               sa.String(36), primary_key=True),
        sa.Column("session_id",       sa.String(36), sa.ForeignKey("sessions.id"), nullable=True),
        sa.Column("alert_type",       sa.String(50), nullable=False),
        sa.Column("severity",         sa.String(20), nullable=False, server_default="warning"),
        sa.Column("message",          sa.Text(),     nullable=False),
        sa.Column("context",          sa.JSON(),     nullable=True),
        sa.Column("triggered_at",     sa.DateTime(timezone=True), nullable=False),
        sa.Column("acknowledged",     sa.Boolean(),  nullable=False, server_default=sa.false()),
        sa.Column("acknowledged_at",  sa.DateTime(timezone=True), nullable=True),
        sa.Column("acknowledged_by",  sa.String(36), sa.ForeignKey("users.id"), nullable=True),
        sa.Column("resolved",         sa.Boolean(),  nullable=False, server_default=sa.false()),
        sa.Column("resolved_at",      sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_alert_events_session_id",   "alert_events", ["session_id"])
    op.create_index("ix_alert_events_alert_type",   "alert_events", ["alert_type"])
    op.create_index("ix_alert_events_triggered_at", "alert_events", ["triggered_at"])

    # ── ml_experiments ─────────────────────────────────────────────────────
    op.create_table(
        "ml_experiments",
        sa.Column("id",             sa.String(36),  primary_key=True),
        sa.Column("name",           sa.String(255), nullable=False),
        sa.Column("model_type",     sa.String(100), nullable=False),
        sa.Column("version",        sa.String(50),  nullable=False),
        sa.Column("status",         sa.String(30),  nullable=False, server_default="pending"),
        sa.Column("hyperparams",    sa.JSON(),      nullable=True),
        sa.Column("metrics",        sa.JSON(),      nullable=True),
        sa.Column("artifact_path",  sa.String(500), nullable=True),
        sa.Column("created_at",     sa.DateTime(timezone=True), nullable=False),
        sa.Column("completed_at",   sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_by",     sa.String(36),  sa.ForeignKey("users.id"), nullable=True),
        sa.Column("notes",          sa.Text(),      nullable=True),
    )


def downgrade() -> None:
    op.drop_table("ml_experiments")
    op.drop_table("alert_events")
    op.drop_table("engagement_history")
    op.drop_table("posture_history")
    op.drop_table("occupancy_history")
    op.drop_table("frame_records")
    op.drop_table("sessions")
    op.drop_table("users")
