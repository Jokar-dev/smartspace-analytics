"""
backend/tests/test_api.py
==========================
API integration tests using FastAPI's TestClient and an in-memory SQLite database.

Run with:
    pytest backend/tests/test_api.py -v
"""

from __future__ import annotations

import pytest
import pytest_asyncio
from httpx import AsyncClient, ASGITransport

from backend.main import app



# ---------------------------------------------------------------------------
# Test fixtures
# ---------------------------------------------------------------------------




@pytest_asyncio.fixture
async def client():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


@pytest_asyncio.fixture
async def auth_headers(client: AsyncClient):
    # Seed admin user directly since lifespan does not run in test client
    from backend.database.connection import AsyncSessionLocal
    from backend.database import crud
    from backend.utils.auth import hash_password as _hp
    async with AsyncSessionLocal() as db:
        if not await crud.get_user_by_username(db, "testadmin"):
            await crud.create_user(db, username="testadmin",
                email="testadmin@test.example.com", full_name="Test Admin",
                hashed_password=_hp("testpassword"), role="admin")
            await db.commit()
    resp = await client.post("/api/auth/login", json={
        "username": "testadmin",
        "password": "testpassword",
    })
    assert resp.status_code == 200, f"Login failed: {resp.text}"
    token = resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_health_check(client: AsyncClient):
    resp = await client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "healthy"
    assert "version" in data


# ---------------------------------------------------------------------------
# Authentication tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_login_success(client: AsyncClient, auth_headers: dict):
    # auth_headers fixture seeds the admin user; verify login works independently
    resp = await client.post("/api/auth/login", json={
        "username": "testadmin",
        "password": "testpassword",
    })
    assert resp.status_code == 200
    data = resp.json()
    assert "access_token" in data
    assert data["token_type"] == "bearer"
    assert data["role"] == "admin"


@pytest.mark.asyncio
async def test_login_wrong_password(client: AsyncClient, auth_headers: dict):
    resp = await client.post("/api/auth/login", json={
        "username": "testadmin",
        "password": "wrongpassword",
    })
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_login_unknown_user(client: AsyncClient, auth_headers: dict):
    resp = await client.post("/api/auth/login", json={
        "username": "ghost",
        "password": "whatever",
    })
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_me_endpoint(client: AsyncClient, auth_headers: dict):
    resp = await client.get("/api/auth/me", headers=auth_headers)
    assert resp.status_code == 200
    data = resp.json()
    assert data["username"] == "testadmin"
    assert data["role"] == "admin"


@pytest.mark.asyncio
async def test_protected_route_requires_auth(client: AsyncClient):
    resp = await client.get("/api/sessions/")
    assert resp.status_code == 401


# ---------------------------------------------------------------------------
# Session tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_create_session(client: AsyncClient, auth_headers: dict):
    resp = await client.post("/api/sessions/", headers=auth_headers, json={
        "mode": "simulation",
        "max_capacity": 12,
        "notes": "Test session",
    })
    assert resp.status_code == 201
    data = resp.json()
    assert data["mode"] == "simulation"
    assert data["max_capacity"] == 12
    assert "id" in data


@pytest.mark.asyncio
async def test_list_sessions(client: AsyncClient, auth_headers: dict):
    # Create one session first
    await client.post("/api/sessions/", headers=auth_headers, json={
        "mode": "simulation", "max_capacity": 5,
    })
    resp = await client.get("/api/sessions/", headers=auth_headers)
    assert resp.status_code == 200
    assert isinstance(resp.json(), list)
    assert len(resp.json()) >= 1


@pytest.mark.asyncio
async def test_get_session_not_found(client: AsyncClient, auth_headers: dict):
    resp = await client.get("/api/sessions/nonexistent-id", headers=auth_headers)
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_end_session(client: AsyncClient, auth_headers: dict):
    create_resp = await client.post("/api/sessions/", headers=auth_headers, json={
        "mode": "simulation", "max_capacity": 8,
    })
    session_id = create_resp.json()["id"]

    end_resp = await client.patch(f"/api/sessions/{session_id}/end", headers=auth_headers)
    assert end_resp.status_code == 200
    assert end_resp.json()["ended_at"] is not None


# ---------------------------------------------------------------------------
# Frame inference tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_process_frame_simulation(client: AsyncClient, auth_headers: dict):
    # Create session
    session_resp = await client.post("/api/sessions/", headers=auth_headers, json={
        "mode": "simulation", "max_capacity": 10,
    })
    session_id = session_resp.json()["id"]

    # Process frame
    resp = await client.post("/api/frames/process", headers=auth_headers, json={
        "session_id":   session_id,
        "mode":         "simulation",
        "max_capacity": 10,
    })
    assert resp.status_code == 200
    data = resp.json()
    assert "occupancy" in data
    assert "posture_state" in data
    assert "engagement_score" in data
    assert "telemetry" in data
    assert data["posture_state"] in ("Good", "Slouched", "Absent")
    assert 0 <= data["occupancy"] <= 15
    assert 0.0 <= data["engagement_score"] <= 100.0


@pytest.mark.asyncio
async def test_process_frame_invalid_session(client: AsyncClient, auth_headers: dict):
    resp = await client.post("/api/frames/process", headers=auth_headers, json={
        "session_id":   "bad-session-id",
        "mode":         "simulation",
        "max_capacity": 10,
    })
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Analytics tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_analytics_summary_empty(client: AsyncClient, auth_headers: dict):
    resp = await client.get("/api/analytics/summary?hours=24", headers=auth_headers)
    assert resp.status_code == 200
    data = resp.json()
    assert "total_frames" in data
    assert "avg_occupancy" in data


@pytest.mark.asyncio
async def test_analytics_occupancy_trend(client: AsyncClient, auth_headers: dict):
    resp = await client.get("/api/analytics/occupancy?hours=4", headers=auth_headers)
    assert resp.status_code == 200
    assert isinstance(resp.json(), list)


@pytest.mark.asyncio
async def test_analytics_posture_distribution(client: AsyncClient, auth_headers: dict):
    resp = await client.get("/api/analytics/posture-distribution?hours=24", headers=auth_headers)
    assert resp.status_code == 200
    data = resp.json()
    assert "distribution" in data
    assert "percentages" in data


# ---------------------------------------------------------------------------
# Alert tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_list_alerts_empty(client: AsyncClient, auth_headers: dict):
    resp = await client.get("/api/alerts/", headers=auth_headers)
    assert resp.status_code == 200
    assert isinstance(resp.json(), list)


@pytest.mark.asyncio
async def test_alert_counts(client: AsyncClient, auth_headers: dict):
    resp = await client.get("/api/alerts/counts", headers=auth_headers)
    assert resp.status_code == 200
    data = resp.json()
    assert "total" in data
    assert "open" in data
    assert "critical" in data


# ---------------------------------------------------------------------------
# User management tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_list_users_admin_only(client: AsyncClient, auth_headers: dict):
    resp = await client.get("/api/users/", headers=auth_headers)
    assert resp.status_code == 200
    users = resp.json()
    assert any(u["username"] == "testadmin" for u in users)


@pytest.mark.asyncio
async def test_create_user(client: AsyncClient, auth_headers: dict):
    resp = await client.post("/api/users/", headers=auth_headers, json={
        "username":  "newanalyst",
        "email":     "analyst@test.example.com",
        "password":  "securepass123",
        "role":      "analyst",
    })
    assert resp.status_code == 201
    data = resp.json()
    assert data["username"] == "newanalyst"
    assert data["role"] == "analyst"


@pytest.mark.asyncio
async def test_create_duplicate_user(client: AsyncClient, auth_headers: dict):
    await client.post("/api/users/", headers=auth_headers, json={
        "username": "dupuser", "email": "dup@test.example.com", "password": "pass1234",
    })
    resp = await client.post("/api/users/", headers=auth_headers, json={
        "username": "dupuser", "email": "dup2@test.example.com", "password": "pass1234",
    })
    assert resp.status_code == 409


# ---------------------------------------------------------------------------
# ML experiment tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_list_experiments_empty(client: AsyncClient, auth_headers: dict):
    resp = await client.get("/api/ml/experiments", headers=auth_headers)
    assert resp.status_code == 200
    assert isinstance(resp.json(), list)


@pytest.mark.asyncio
async def test_create_experiment(client: AsyncClient, auth_headers: dict):
    resp = await client.post("/api/ml/experiments", headers=auth_headers, json={
        "name":        "Test Posture Classifier",
        "model_type":  "posture_classifier",
        "version":     "1.0.0",
        "hyperparams": {"n_estimators": 50},
    })
    assert resp.status_code == 201
    data = resp.json()
    assert data["name"] == "Test Posture Classifier"
    assert data["status"] == "pending"
