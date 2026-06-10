"""
Shared pytest fixtures for all backend tests.
Ensures database tables are created before any test runs,
and each test gets a clean state via table drop/recreate.
"""
import os
import pytest
import pytest_asyncio

# Point all tests at a dedicated in-memory-style test database
os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite:///./test_smartspace_pytest.db")
os.environ.setdefault("SECRET_KEY",   "test-secret-key-not-for-production")

# These must be imported AFTER env vars are set
from backend.database.connection import engine, Base, AsyncSessionLocal
from backend.database import crud
from backend.utils.auth import hash_password


@pytest_asyncio.fixture(autouse=True)
async def reset_database():
    """Drop and recreate all tables before each test for full isolation."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(Base.metadata.create_all)
    yield
    # cleanup after test
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)


@pytest_asyncio.fixture
async def db_session():
    """Yield a clean async DB session."""
    async with AsyncSessionLocal() as session:
        yield session
        await session.rollback()


@pytest_asyncio.fixture
async def admin_user(db_session):
    """Create and return a test admin user."""
    user = await crud.create_user(
        db_session,
        username="testadmin",
        email="testadmin@test.example.com",
        full_name="Test Admin",
        hashed_password=hash_password("testpassword"),
        role="admin",
    )
    await db_session.commit()
    return user
