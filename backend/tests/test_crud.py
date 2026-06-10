"""
backend/tests/test_crud.py
===========================
Unit tests for all CRUD database operations.
Uses an isolated in-memory SQLite database per test.

Run with:
    pytest backend/tests/test_crud.py -v
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
import pytest_asyncio

from backend.database.connection import AsyncSessionLocal, engine, Base
from backend.database import crud
from backend.utils.auth import hash_password






# ---------------------------------------------------------------------------
# User CRUD
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_create_and_get_user(db_session):
    user = await crud.create_user(
        db_session,
        username="alice",
        email="alice@test.example.com",
        full_name="Alice Smith",
        hashed_password=hash_password("password123"),
        role="analyst",
    )
    await db_session.commit()

    fetched = await crud.get_user_by_id(
        db_session, user.id)
    assert fetched is not None
    assert fetched.username == "alice"
    assert fetched.role     == "analyst"


@pytest.mark.asyncio
async def test_get_user_by_username(db_session):
    await crud.create_user(
        db_session, username="bob", email="bob@test.example.com",
        hashed_password=hash_password("pw"), role="viewer",
    )
    await db_session.commit()

    found = await crud.get_user_by_username(
        db_session, "bob")
    assert found is not None
    assert found.email == "bob@test.example.com"


@pytest.mark.asyncio
async def test_get_nonexistent_user_returns_none(db_session):
    result = await crud.get_user_by_id(
        db_session, "does-not-exist")
    assert result is None


@pytest.mark.asyncio
async def test_update_user(db_session):
    user = await crud.create_user(
        db_session, username="carol", email="carol@test.example.com",
        hashed_password=hash_password("pw"), role="viewer",
    )
    await db_session.commit()

    updated = await crud.update_user(
        db_session, user.id, role="analyst", full_name="Carol Jones")
    await db_session.commit()

    assert updated.role      == "analyst"
    assert updated.full_name == "Carol Jones"


@pytest.mark.asyncio
async def test_list_users(db_session):
    for i in range(3):
        await crud.create_user(
        db_session, username=f"user{i}", email=f"u{i}@test.example.com",
            hashed_password=hash_password("pw"), role="viewer",
        )
    await db_session.commit()

    users = await crud.list_users(
        db_session)
    assert len(users) >= 3


# ---------------------------------------------------------------------------
# Session CRUD
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_create_and_get_session(db_session):
    session = await crud.create_session(
        db_session, user_id=None, mode="simulation", max_capacity=8, notes="Test"
    )
    await db_session.commit()

    fetched = await crud.get_session(
        db_session, session.id)
    assert fetched is not None
    assert fetched.mode         == "simulation"
    assert fetched.max_capacity == 8
    assert fetched.total_frames == 0


@pytest.mark.asyncio
async def test_end_session(db_session):
    session = await crud.create_session(
        db_session, user_id=None, mode="simulation", max_capacity=5
    )
    await db_session.commit()

    await crud.end_session(
        db_session, session.id)
    await db_session.commit()

    fetched = await crud.get_session(
        db_session, session.id)
    assert fetched.ended_at is not None


@pytest.mark.asyncio
async def test_increment_session_frames(db_session):
    session = await crud.create_session(
        db_session, user_id=None, mode="simulation", max_capacity=5
    )
    await db_session.commit()

    for _ in range(5):
        await crud.increment_session_frames(
        db_session, session.id)
    await db_session.commit()

    fetched = await crud.get_session(
        db_session, session.id)
    assert fetched.total_frames == 5


# ---------------------------------------------------------------------------
# Frame records CRUD
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_create_and_list_frame_records(db_session):
    session = await crud.create_session(
        db_session, user_id=None, mode="simulation", max_capacity=10
    )
    await db_session.commit()

    now = datetime.now(timezone.utc)
    await crud.create_frame_record(
        db_session,
        session_id=session.id, frame_seq=1, captured_at=now,
        occupancy=5, max_capacity=10, overcapacity=False,
        posture_state="Good", posture_score=88.0,
        engagement_score=75.0, inference_latency_ms=22.5, fps=44.0,
        yolo_active=False, mediapipe_active=False,
    )
    await db_session.commit()

    records = await crud.list_frame_records(
        db_session, session.id)
    assert len(records) == 1
    assert records[0].occupancy == 5


@pytest.mark.asyncio
async def test_get_frame_count(db_session):
    session = await crud.create_session(
        db_session, user_id=None, mode="simulation", max_capacity=10
    )
    await db_session.commit()

    now = datetime.now(timezone.utc)
    for i in range(4):
        await crud.create_frame_record(
        db_session, session_id=session.id, frame_seq=i + 1, captured_at=now,
            occupancy=3, max_capacity=10, overcapacity=False,
            posture_state="Good", posture_score=85.0,
        )
    await db_session.commit()

    count = await crud.get_frame_count(
        db_session, session.id)
    assert count == 4


# ---------------------------------------------------------------------------
# Alert CRUD
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_create_and_list_alerts(db_session):
    session = await crud.create_session(
        db_session, user_id=None, mode="simulation", max_capacity=10
    )
    await db_session.commit()

    alert = await crud.create_alert(
        db_session,
        session_id=session.id,
        alert_type="overcapacity",
        severity="critical",
        message="Occupancy exceeded limit",
        context={"occupancy": 12, "max_capacity": 10},
    )
    await db_session.commit()

    alerts = await crud.list_alerts(
        db_session, session_id=session.id)
    assert len(alerts) == 1
    assert alerts[0].alert_type == "overcapacity"
    assert alerts[0].acknowledged is False


@pytest.mark.asyncio
async def test_acknowledge_alert(db_session):
    user = await crud.create_user(
        db_session, username="mod", email="mod@test.example.com",
        hashed_password=hash_password("pw"), role="analyst",
    )
    alert = await crud.create_alert(
        db_session, alert_type="low_engagement", severity="warning",
        message="Low focus", session_id=None,
    )
    await db_session.commit()

    updated = await crud.acknowledge_alert(
        db_session, alert.id, user.id)
    await db_session.commit()

    assert updated is not None
    assert updated.acknowledged is True
    assert updated.acknowledged_by == user.id


@pytest.mark.asyncio
async def test_alert_counts(db_session):
    for i in range(3):
        await crud.create_alert(
        db_session, alert_type=f"type_{i}", severity="warning", message=f"Alert {i}",
        )
    await crud.create_alert(
        db_session, alert_type="critical_one", severity="critical", message="Critical!",
    )
    await db_session.commit()

    counts = await crud.get_alert_counts(
        db_session)
    assert counts["total"]    >= 4
    assert counts["critical"] >= 1


# ---------------------------------------------------------------------------
# Occupancy history CRUD
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_record_and_retrieve_occupancy(db_session):
    session = await crud.create_session(
        db_session, user_id=None, mode="simulation", max_capacity=10
    )
    await db_session.commit()

    now = datetime.now(timezone.utc)
    await crud.record_occupancy(
        db_session, session.id, 7, 10, now)
    await db_session.commit()

    history = await crud.get_occupancy_history(
        db_session, session.id)
    assert len(history) >= 1
    assert history[0].occupancy == 7


@pytest.mark.asyncio
async def test_posture_distribution(db_session):
    session = await crud.create_session(
        db_session, user_id=None, mode="simulation", max_capacity=10
    )
    await db_session.commit()

    now = datetime.now(timezone.utc)
    for state, count in [("Good", 3), ("Slouched", 2), ("Absent", 1)]:
        for _ in range(count):
            await crud.record_posture(
        db_session, session.id, state, 80.0, now)
    await db_session.commit()

    dist = await crud.get_posture_distribution(
        db_session, session.id)
    assert dist.get("Good")     == 3
    assert dist.get("Slouched") == 2
    assert dist.get("Absent")   == 1
