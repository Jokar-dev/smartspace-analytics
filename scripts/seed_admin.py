"""
scripts/seed_admin.py
=====================
Bootstrap script — creates the default admin user if it doesn't exist.
Run once after first deployment:

    python scripts/seed_admin.py

Or automatically at container startup via an entrypoint.
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

# Make project root importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.database.connection import AsyncSessionLocal, engine, Base
from backend.database import crud
from backend.utils.auth import hash_password
from backend.utils.logging import get_logger

logger = get_logger("seed_admin")

ADMIN_USERNAME  = os.environ.get("ADMIN_USERNAME",  "admin")
ADMIN_EMAIL     = os.environ.get("ADMIN_EMAIL",     "admin@smartspace.local")
ADMIN_PASSWORD  = os.environ.get("ADMIN_PASSWORD",  "smartspace2024")
ADMIN_FULL_NAME = os.environ.get("ADMIN_FULL_NAME", "System Administrator")


async def seed() -> None:
    # Ensure all tables exist
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async with AsyncSessionLocal() as db:
        existing = await crud.get_user_by_username(db, ADMIN_USERNAME)
        if existing:
            logger.info(f"Admin user '{ADMIN_USERNAME}' already exists — skipping seed.")
            return

        user = await crud.create_user(
            db,
            email=ADMIN_EMAIL,
            username=ADMIN_USERNAME,
            full_name=ADMIN_FULL_NAME,
            hashed_password=hash_password(ADMIN_PASSWORD),
            role="admin",
        )
        await db.commit()
        logger.info(f"Admin user created: {user.username} ({user.email})")
        logger.info(f"  → Login at the dashboard with username='{ADMIN_USERNAME}'")


if __name__ == "__main__":
    asyncio.run(seed())
