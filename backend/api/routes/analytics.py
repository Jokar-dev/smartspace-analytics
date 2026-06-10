"""Analytics endpoints — occupancy, engagement, posture, heatmaps, summaries."""

from datetime import datetime, timezone, timedelta
from typing import List, Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from backend.database.connection import get_db
from backend.database import crud
from backend.schemas.schemas import (
    AnalyticsSummary, OccupancyDataPoint, EngagementDataPoint, HeatmapCell, DailySummary,
)
from backend.utils.auth import get_current_user
from backend.database.models import User

router = APIRouter()


@router.get("/summary", response_model=AnalyticsSummary)
async def get_summary(
    session_id: Optional[str] = None,
    hours: int = Query(24, ge=1, le=720),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    since        = datetime.now(timezone.utc) - timedelta(hours=hours)
    occ_history  = await crud.get_occupancy_history(db, session_id, since, limit=5000)
    posture_dist = await crud.get_posture_distribution(db, session_id, since)
    peak_hour    = await crud.get_peak_hour(db, session_id)

    occupancies  = [o.occupancy for o in occ_history]
    caps         = [o.max_capacity for o in occ_history]

    eng_records  = await crud.get_engagement_trend(db, session_id, since, limit=5000)
    engagements  = [e.engagement_score for e in eng_records]

    if not occupancies:
        return AnalyticsSummary(
            period_start=since, period_end=datetime.now(timezone.utc),
            total_frames=0, avg_occupancy=0, max_occupancy=0,
            avg_engagement=0, posture_distribution={},
            overcapacity_events=0, avg_latency_ms=0, peak_hour=None,
            peak_occupancy_time=None,
        )

    overcap_events = sum(
        1 for o in occ_history if o.occupancy > o.max_capacity
    )

    return AnalyticsSummary(
        period_start=since,
        period_end=datetime.now(timezone.utc),
        total_frames=len(occupancies),
        avg_occupancy=round(sum(occupancies) / len(occupancies), 2),
        max_occupancy=max(occupancies),
        avg_engagement=round(sum(engagements) / max(len(engagements), 1), 2),
        posture_distribution=posture_dist,
        overcapacity_events=overcap_events,
        avg_latency_ms=0.0,
        peak_hour=peak_hour,
        peak_occupancy_time=None,
    )


@router.get("/occupancy", response_model=List[OccupancyDataPoint])
async def get_occupancy_trend(
    session_id: Optional[str] = None,
    hours: int = Query(4, ge=1, le=168),
    limit: int = Query(500, ge=1, le=2000),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    since   = datetime.now(timezone.utc) - timedelta(hours=hours)
    records = await crud.get_occupancy_history(db, session_id, since, limit=limit)
    return [
        OccupancyDataPoint(
            timestamp=r.recorded_at,
            occupancy=r.occupancy,
            max_capacity=r.max_capacity,
            utilization_pct=round(r.occupancy / max(r.max_capacity, 1) * 100, 1),
        )
        for r in reversed(list(records))
    ]


@router.get("/engagement", response_model=List[EngagementDataPoint])
async def get_engagement_trend(
    session_id: Optional[str] = None,
    hours: int = Query(4, ge=1, le=168),
    limit: int = Query(500, ge=1, le=2000),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    since   = datetime.now(timezone.utc) - timedelta(hours=hours)
    records = await crud.get_engagement_trend(db, session_id, since, limit=limit)
    return [
        EngagementDataPoint(
            timestamp=r.recorded_at,
            engagement_score=r.engagement_score,
            posture_state="",
        )
        for r in reversed(list(records))
    ]


@router.get("/heatmap", response_model=List[HeatmapCell])
async def get_heatmap(
    session_id: Optional[str] = None,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    rows = await crud.get_occupancy_heatmap(db, session_id)
    return [
        HeatmapCell(
            hour=r["hour"],
            day_of_week=r["day_of_week"],
            avg_occupancy=r["avg_occupancy"],
            sample_count=r["sample_count"],
        )
        for r in rows
    ]


@router.get("/posture-distribution")
async def get_posture_distribution(
    session_id: Optional[str] = None,
    hours: int = Query(24, ge=1, le=720),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    since = datetime.now(timezone.utc) - timedelta(hours=hours)
    dist  = await crud.get_posture_distribution(db, session_id, since)
    total = sum(dist.values()) or 1
    return {
        "distribution": dist,
        "percentages": {k: round(v / total * 100, 1) for k, v in dist.items()},
        "total": total,
    }


@router.get("/daily-summary", response_model=DailySummary)
async def get_daily_summary(
    date: Optional[str] = None,
    session_id: Optional[str] = None,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    if date:
        target = datetime.fromisoformat(date).replace(tzinfo=timezone.utc)
    else:
        target = datetime.now(timezone.utc)
    summary = await crud.get_daily_summary(db, target, session_id)
    return DailySummary(**summary) if summary.get("total_frames") else DailySummary(
        date=target.date().isoformat(),
        avg_occupancy=0, max_occupancy=0, avg_engagement=0,
        good_posture_pct=0, slouched_pct=0, absent_pct=0,
        overcapacity_events=0, total_frames=0,
    )
