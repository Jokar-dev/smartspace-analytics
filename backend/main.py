"""
SmartSpace Analytics Platform — Backend API
FastAPI application entry point with JWT auth, CORS, automatic admin seeding,
and route registration.
"""

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware

from backend.api.routes import (
    auth,
    analytics,
    alerts,
    frames,
    sessions,
    users,
    reports,
    ml,
)
from backend.database.connection import engine, Base
from backend.database import models as db_models  # noqa: F401
from backend.utils.logging import get_logger

logger = get_logger(__name__)


async def _seed_admin() -> None:
    """Create the default admin user on first startup if none exists."""
    from backend.database.connection import AsyncSessionLocal
    from backend.database import crud
    from backend.utils.auth import hash_password

    username  = os.environ.get("ADMIN_USERNAME",  "admin")
    email     = os.environ.get("ADMIN_EMAIL",     "admin@smartspace.local")
    password  = os.environ.get("ADMIN_PASSWORD",  "smartspace2024")
    full_name = os.environ.get("ADMIN_FULL_NAME", "System Administrator")

    async with AsyncSessionLocal() as db:
        existing = await crud.get_user_by_username(db, username)
        if existing:
            logger.info(f"Admin user '{username}' already exists — skipping seed")
            return
        await crud.create_user(
            db,
            email=email,
            username=username,
            full_name=full_name,
            hashed_password=hash_password(password),
            role="admin",
        )
        await db.commit()
        logger.info(f"Admin user '{username}' created automatically on first startup")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("SmartSpace API starting — creating database tables")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    logger.info("Database tables ready")
    await _seed_admin()
    yield
    logger.info("SmartSpace API shutting down")


app = FastAPI(
    title="SmartSpace Analytics Platform",
    description=(
        "Real-time smart space monitoring using YOLOv11 occupancy detection "
        "and MediaPipe Pose ergonomics analysis. "
        "Provides occupancy forecasting, posture quality scoring, and engagement analytics."
    ),
    version="2.0.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    openapi_url="/api/openapi.json",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501", "http://frontend:8501"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_middleware(TrustedHostMiddleware, allowed_hosts=["*"])

app.include_router(auth.router,      prefix="/api/auth",      tags=["Authentication"])
app.include_router(frames.router,    prefix="/api/frames",    tags=["Frame Inference"])
app.include_router(analytics.router, prefix="/api/analytics", tags=["Analytics"])
app.include_router(alerts.router,    prefix="/api/alerts",    tags=["Alerts"])
app.include_router(sessions.router,  prefix="/api/sessions",  tags=["Sessions"])
app.include_router(users.router,     prefix="/api/users",     tags=["Users"])
app.include_router(reports.router,   prefix="/api/reports",   tags=["Reports"])
app.include_router(ml.router,        prefix="/api/ml",        tags=["ML Pipeline"])


@app.get("/api/health", tags=["System"])
async def health():
    return {
        "status": "healthy",
        "version": "2.0.0",
        "service": "SmartSpace Analytics Platform",
    }
