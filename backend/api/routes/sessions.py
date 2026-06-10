"""Sessions API route."""
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from backend.database.connection import get_db
from backend.database import crud
from backend.schemas.schemas import SessionCreate, SessionResponse
from backend.utils.auth import get_current_user
from backend.database.models import User

router = APIRouter()


@router.post("/", response_model=SessionResponse, status_code=201)
async def create_session(
    payload: SessionCreate,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    session = await crud.create_session(
        db,
        user_id=current_user.id,
        mode=payload.mode,
        max_capacity=payload.max_capacity,
        notes=payload.notes,
    )
    return session


@router.get("/", response_model=List[SessionResponse])
async def list_sessions(
    skip: int = 0, limit: int = 50,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    sessions = await crud.list_sessions(db, skip=skip, limit=limit)
    return list(sessions)


@router.get("/{session_id}", response_model=SessionResponse)
async def get_session(
    session_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    session = await crud.get_session(db, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    return session


@router.patch("/{session_id}/end", response_model=SessionResponse)
async def end_session(
    session_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    session = await crud.get_session(db, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    await crud.end_session(db, session_id)
    return await crud.get_session(db, session_id)
