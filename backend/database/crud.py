"""
CRUD operations layer — database access functions for all entities.
All functions accept an AsyncSession and return ORM model instances or None.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone, timedelta
from typing import Any, Dict, List, Optional, Sequence

from sqlalchemy import select, func, and_, desc, update
from sqlalchemy.ext.asyncio import AsyncSession

from backend.database import models as m


# ---------------------------------------------------------------------------
# Users
# ---------------------------------------------------------------------------

async def get_user_by_id(db: AsyncSession, user_id: str) -> Optional[m.User]:
    result = await db.execute(select(m.User).where(m.User.id == user_id))
    return result.scalar_one_or_none()


async def get_user_by_username(db: AsyncSession, username: str) -> Optional[m.User]:
    result = await db.execute(select(m.User).where(m.User.username == username))
    return result.scalar_one_or_none()


async def get_user_by_email(db: AsyncSession, email: str) -> Optional[m.User]:
    result = await db.execute(select(m.User).where(m.User.email == email))
    return result.scalar_one_or_none()


async def list_users(db: AsyncSession, skip: int = 0, limit: int = 50) -> Sequence[m.User]:
    result = await db.execute(select(m.User).offset(skip).limit(limit))
    return result.scalars().all()


async def create_user(db: AsyncSession, **kwargs) -> m.User:
    user = m.User(id=str(uuid.uuid4()), **kwargs)
    db.add(user)
    await db.flush()
    return user


async def update_user(db: AsyncSession, user_id: str, **kwargs) -> Optional[m.User]:
    await db.execute(
        update(m.User).where(m.User.id == user_id).values(**kwargs)
    )
    return await get_user_by_id(db, user_id)


async def update_last_login(db: AsyncSession, user_id: str) -> None:
    await db.execute(
        update(m.User)
        .where(m.User.id == user_id)
        .values(last_login=datetime.now(timezone.utc))
    )


# ---------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------

async def create_session(
    db: AsyncSession,
    user_id: Optional[str],
    mode: str,
    max_capacity: int,
    notes: Optional[str] = None,
) -> m.Session:
    session = m.Session(
        id=str(uuid.uuid4()),
        user_id=user_id,
        mode=mode,
        max_capacity=max_capacity,
        notes=notes,
    )
    db.add(session)
    await db.flush()
    return session


async def get_session(db: AsyncSession, session_id: str) -> Optional[m.Session]:
    result = await db.execute(
        select(m.Session).where(m.Session.id == session_id)
    )
    return result.scalar_one_or_none()


async def list_sessions(
    db: AsyncSession,
    user_id: Optional[str] = None,
    skip: int = 0,
    limit: int = 50,
) -> Sequence[m.Session]:
    q = select(m.Session).order_by(desc(m.Session.started_at))
    if user_id:
        q = q.where(m.Session.user_id == user_id)
    result = await db.execute(q.offset(skip).limit(limit))
    return result.scalars().all()


async def end_session(db: AsyncSession, session_id: str) -> None:
    await db.execute(
        update(m.Session)
        .where(m.Session.id == session_id)
        .values(ended_at=datetime.now(timezone.utc))
    )


async def increment_session_frames(db: AsyncSession, session_id: str) -> None:
    await db.execute(
        update(m.Session)
        .where(m.Session.id == session_id)
        .values(total_frames=m.Session.total_frames + 1)
    )


# ---------------------------------------------------------------------------
# Frame records
# ---------------------------------------------------------------------------

async def create_frame_record(db: AsyncSession, **kwargs) -> m.FrameRecord:
    record = m.FrameRecord(id=str(uuid.uuid4()), **kwargs)
    db.add(record)
    await db.flush()
    return record


async def list_frame_records(
    db: AsyncSession,
    session_id: str,
    skip: int = 0,
    limit: int = 500,
) -> Sequence[m.FrameRecord]:
    result = await db.execute(
        select(m.FrameRecord)
        .where(m.FrameRecord.session_id == session_id)
        .order_by(desc(m.FrameRecord.captured_at))
        .offset(skip)
        .limit(limit)
    )
    return result.scalars().all()


async def get_frame_count(db: AsyncSession, session_id: str) -> int:
    result = await db.execute(
        select(func.count()).where(m.FrameRecord.session_id == session_id)
    )
    return result.scalar_one()


# ---------------------------------------------------------------------------
# Occupancy history
# ---------------------------------------------------------------------------

async def record_occupancy(
    db: AsyncSession,
    session_id: str,
    occupancy: int,
    max_capacity: int,
    recorded_at: datetime,
) -> m.OccupancyHistory:
    entry = m.OccupancyHistory(
        id=str(uuid.uuid4()),
        session_id=session_id,
        occupancy=occupancy,
        max_capacity=max_capacity,
        recorded_at=recorded_at,
        hour_of_day=recorded_at.hour,
        day_of_week=recorded_at.weekday(),
    )
    db.add(entry)
    await db.flush()
    return entry


async def get_occupancy_history(
    db: AsyncSession,
    session_id: Optional[str] = None,
    since: Optional[datetime] = None,
    limit: int = 1000,
) -> Sequence[m.OccupancyHistory]:
    q = select(m.OccupancyHistory).order_by(desc(m.OccupancyHistory.recorded_at))
    if session_id:
        q = q.where(m.OccupancyHistory.session_id == session_id)
    if since:
        q = q.where(m.OccupancyHistory.recorded_at >= since)
    result = await db.execute(q.limit(limit))
    return result.scalars().all()


async def get_occupancy_heatmap(
    db: AsyncSession,
    session_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    q = (
        select(
            m.OccupancyHistory.hour_of_day,
            m.OccupancyHistory.day_of_week,
            func.avg(m.OccupancyHistory.occupancy).label("avg_occupancy"),
            func.count().label("sample_count"),
        )
        .group_by(m.OccupancyHistory.hour_of_day, m.OccupancyHistory.day_of_week)
    )
    if session_id:
        q = q.where(m.OccupancyHistory.session_id == session_id)
    result = await db.execute(q)
    return [
        {
            "hour": r.hour_of_day,
            "day_of_week": r.day_of_week,
            "avg_occupancy": float(r.avg_occupancy),
            "sample_count": r.sample_count,
        }
        for r in result
    ]


# ---------------------------------------------------------------------------
# Posture history
# ---------------------------------------------------------------------------

async def record_posture(
    db: AsyncSession,
    session_id: str,
    posture_state: str,
    posture_score: float,
    recorded_at: datetime,
) -> m.PostureHistory:
    entry = m.PostureHistory(
        id=str(uuid.uuid4()),
        session_id=session_id,
        posture_state=posture_state,
        posture_score=posture_score,
        recorded_at=recorded_at,
    )
    db.add(entry)
    await db.flush()
    return entry


async def get_posture_distribution(
    db: AsyncSession,
    session_id: Optional[str] = None,
    since: Optional[datetime] = None,
) -> Dict[str, int]:
    q = select(
        m.PostureHistory.posture_state,
        func.count().label("cnt"),
    ).group_by(m.PostureHistory.posture_state)
    if session_id:
        q = q.where(m.PostureHistory.session_id == session_id)
    if since:
        q = q.where(m.PostureHistory.recorded_at >= since)
    result = await db.execute(q)
    return {r.posture_state: r.cnt for r in result}


# ---------------------------------------------------------------------------
# Engagement history
# ---------------------------------------------------------------------------

async def record_engagement(
    db: AsyncSession,
    session_id: str,
    engagement_score: float,
    recorded_at: datetime,
) -> m.EngagementHistory:
    entry = m.EngagementHistory(
        id=str(uuid.uuid4()),
        session_id=session_id,
        engagement_score=engagement_score,
        recorded_at=recorded_at,
    )
    db.add(entry)
    await db.flush()
    return entry


async def get_engagement_trend(
    db: AsyncSession,
    session_id: Optional[str] = None,
    since: Optional[datetime] = None,
    limit: int = 500,
) -> Sequence[m.EngagementHistory]:
    q = select(m.EngagementHistory).order_by(desc(m.EngagementHistory.recorded_at))
    if session_id:
        q = q.where(m.EngagementHistory.session_id == session_id)
    if since:
        q = q.where(m.EngagementHistory.recorded_at >= since)
    result = await db.execute(q.limit(limit))
    return result.scalars().all()


# ---------------------------------------------------------------------------
# Alerts
# ---------------------------------------------------------------------------

async def create_alert(db: AsyncSession, **kwargs) -> m.AlertEvent:
    alert = m.AlertEvent(id=str(uuid.uuid4()), **kwargs)
    db.add(alert)
    await db.flush()
    return alert


async def list_alerts(
    db: AsyncSession,
    session_id: Optional[str] = None,
    unresolved_only: bool = False,
    skip: int = 0,
    limit: int = 100,
) -> Sequence[m.AlertEvent]:
    q = select(m.AlertEvent).order_by(desc(m.AlertEvent.triggered_at))
    if session_id:
        q = q.where(m.AlertEvent.session_id == session_id)
    if unresolved_only:
        q = q.where(m.AlertEvent.resolved == False)  # noqa: E712
    result = await db.execute(q.offset(skip).limit(limit))
    return result.scalars().all()


async def acknowledge_alert(
    db: AsyncSession,
    alert_id: str,
    user_id: str,
) -> Optional[m.AlertEvent]:
    await db.execute(
        update(m.AlertEvent)
        .where(m.AlertEvent.id == alert_id)
        .values(
            acknowledged=True,
            acknowledged_at=datetime.now(timezone.utc),
            acknowledged_by=user_id,
        )
    )
    result = await db.execute(
        select(m.AlertEvent).where(m.AlertEvent.id == alert_id)
    )
    return result.scalar_one_or_none()


async def resolve_alert(db: AsyncSession, alert_id: str) -> None:
    await db.execute(
        update(m.AlertEvent)
        .where(m.AlertEvent.id == alert_id)
        .values(resolved=True, resolved_at=datetime.now(timezone.utc))
    )


async def get_alert_counts(db: AsyncSession, session_id: Optional[str] = None) -> Dict[str, int]:
    q_base = select(m.AlertEvent)
    if session_id:
        q_base = q_base.where(m.AlertEvent.session_id == session_id)

    total_r   = await db.execute(select(func.count()).select_from(q_base.subquery()))
    open_r    = await db.execute(
        select(func.count()).select_from(
            q_base.where(m.AlertEvent.resolved == False).subquery()  # noqa: E712
        )
    )
    critical_r = await db.execute(
        select(func.count()).select_from(
            q_base.where(m.AlertEvent.severity == "critical").subquery()
        )
    )
    return {
        "total": total_r.scalar_one(),
        "open": open_r.scalar_one(),
        "critical": critical_r.scalar_one(),
    }


# ---------------------------------------------------------------------------
# ML Experiments
# ---------------------------------------------------------------------------

async def create_experiment(db: AsyncSession, **kwargs) -> m.MLExperiment:
    exp = m.MLExperiment(id=str(uuid.uuid4()), **kwargs)
    db.add(exp)
    await db.flush()
    return exp


async def list_experiments(
    db: AsyncSession,
    model_type: Optional[str] = None,
    skip: int = 0,
    limit: int = 50,
) -> Sequence[m.MLExperiment]:
    q = select(m.MLExperiment).order_by(desc(m.MLExperiment.created_at))
    if model_type:
        q = q.where(m.MLExperiment.model_type == model_type)
    result = await db.execute(q.offset(skip).limit(limit))
    return result.scalars().all()


async def update_experiment(
    db: AsyncSession,
    exp_id: str,
    **kwargs,
) -> Optional[m.MLExperiment]:
    await db.execute(
        update(m.MLExperiment).where(m.MLExperiment.id == exp_id).values(**kwargs)
    )
    result = await db.execute(
        select(m.MLExperiment).where(m.MLExperiment.id == exp_id)
    )
    return result.scalar_one_or_none()


# ---------------------------------------------------------------------------
# Analytics aggregations
# ---------------------------------------------------------------------------

async def get_daily_summary(
    db: AsyncSession,
    date: datetime,
    session_id: Optional[str] = None,
) -> Dict[str, Any]:
    day_start = date.replace(hour=0, minute=0, second=0, microsecond=0)
    day_end   = day_start + timedelta(days=1)

    q = select(m.FrameRecord).where(
        and_(
            m.FrameRecord.captured_at >= day_start,
            m.FrameRecord.captured_at < day_end,
        )
    )
    if session_id:
        q = q.where(m.FrameRecord.session_id == session_id)

    result = await db.execute(q)
    frames = result.scalars().all()

    if not frames:
        return {"date": date.date().isoformat(), "total_frames": 0}

    occupancies   = [f.occupancy for f in frames]
    engagements   = [f.engagement_score for f in frames if f.engagement_score is not None]
    postures      = [f.posture_state for f in frames]
    total         = len(frames)

    return {
        "date": date.date().isoformat(),
        "total_frames": total,
        "avg_occupancy": round(sum(occupancies) / total, 2),
        "max_occupancy": max(occupancies),
        "avg_engagement": round(sum(engagements) / len(engagements), 2) if engagements else 0,
        "good_posture_pct": round(postures.count("Good") / total * 100, 1),
        "slouched_pct": round(postures.count("Slouched") / total * 100, 1),
        "absent_pct": round(postures.count("Absent") / total * 100, 1),
        "overcapacity_events": sum(1 for f in frames if f.overcapacity),
    }


async def get_peak_hour(
    db: AsyncSession,
    session_id: Optional[str] = None,
) -> Optional[int]:
    q = (
        select(
            m.OccupancyHistory.hour_of_day,
            func.avg(m.OccupancyHistory.occupancy).label("avg_occ"),
        )
        .group_by(m.OccupancyHistory.hour_of_day)
        .order_by(desc("avg_occ"))
        .limit(1)
    )
    if session_id:
        q = q.where(m.OccupancyHistory.session_id == session_id)
    result = await db.execute(q)
    row = result.first()
    return row.hour_of_day if row else None
