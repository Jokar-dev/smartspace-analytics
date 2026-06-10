"""Authentication endpoints — login, register, me."""

from datetime import timedelta

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from backend.database.connection import get_db
from backend.database import crud
from backend.schemas.schemas import LoginRequest, TokenResponse, UserCreate, UserResponse
from backend.utils.auth import (
    hash_password, verify_password, create_access_token,
    get_current_user, TOKEN_EXPIRE_MINS,
)
from backend.database.models import User

router = APIRouter()


@router.post("/login", response_model=TokenResponse)
async def login(credentials: LoginRequest, db: AsyncSession = Depends(get_db)):
    user = await crud.get_user_by_username(db, credentials.username)
    if not user or not verify_password(credentials.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
        )
    if not user.is_active:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Account is disabled")

    await crud.update_last_login(db, user.id)
    token = create_access_token(
        {"sub": user.id, "role": user.role, "username": user.username},
        expires_delta=timedelta(minutes=TOKEN_EXPIRE_MINS),
    )
    return TokenResponse(
        access_token=token,
        expires_in=TOKEN_EXPIRE_MINS * 60,
        user_id=user.id,
        username=user.username,
        role=user.role,
    )


@router.post("/register", response_model=UserResponse, status_code=201)
async def register(payload: UserCreate, db: AsyncSession = Depends(get_db)):
    if await crud.get_user_by_username(db, payload.username):
        raise HTTPException(status_code=409, detail="Username already taken")
    if await crud.get_user_by_email(db, payload.email):
        raise HTTPException(status_code=409, detail="Email already registered")

    user = await crud.create_user(
        db,
        email=payload.email,
        username=payload.username,
        full_name=payload.full_name,
        hashed_password=hash_password(payload.password),
        role=payload.role,
    )
    return user


@router.get("/me", response_model=UserResponse)
async def me(current_user: User = Depends(get_current_user)):
    return current_user
