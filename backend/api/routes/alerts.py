"""Alerts API route."""
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from backend.database.connection import get_db
from backend.database import crud
from backend.schemas.schemas import AlertResponse, AlertAcknowledge
from backend.utils.auth import get_current_user
from backend.database.models import User

router = APIRouter()


@router.get("/", response_model=List[AlertResponse])
async def list_alerts(
    session_id: Optional[str] = None,
    unresolved_only: bool = False,
    skip: int = 0, limit: int = 100,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    alerts = await crud.list_alerts(db, session_id, unresolved_only, skip, limit)
    return list(alerts)


@router.get("/counts")
async def get_alert_counts(
    session_id: Optional[str] = None,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    return await crud.get_alert_counts(db, session_id)


@router.patch("/{alert_id}/acknowledge", response_model=AlertResponse)
async def acknowledge_alert(
    alert_id: str,
    payload: AlertAcknowledge,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    alert = await crud.acknowledge_alert(db, alert_id, current_user.id)
    if not alert:
        raise HTTPException(status_code=404, detail="Alert not found")
    return alert


@router.patch("/{alert_id}/resolve")
async def resolve_alert(
    alert_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    await crud.resolve_alert(db, alert_id)
    return {"status": "resolved", "alert_id": alert_id}
