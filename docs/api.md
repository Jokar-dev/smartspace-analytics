# SmartSpace API Documentation

Base URL: `http://localhost:8000`  
Interactive docs: `http://localhost:8000/api/docs` (Swagger UI)  
Alternative docs: `http://localhost:8000/api/redoc`

All protected endpoints require: `Authorization: Bearer <token>`

---

## Authentication

### POST /api/auth/login
Authenticate and receive a JWT token.

**Request body:**
```json
{ "username": "admin", "password": "smartspace2024" }
```
**Response 200:**
```json
{
  "access_token": "eyJ...",
  "token_type": "bearer",
  "expires_in": 28800,
  "user_id": "uuid",
  "username": "admin",
  "role": "admin"
}
```
**Errors:** 401 (wrong credentials), 403 (account disabled)

---

### POST /api/auth/register
Register a new user account.

**Request body:**
```json
{
  "email": "user@example.com",
  "username": "alice",
  "password": "securepassword",
  "full_name": "Alice Smith",
  "role": "viewer"
}
```
**Response 201:** `UserResponse`  
**Errors:** 409 (username/email taken)

---

### GET /api/auth/me
Return the currently authenticated user.

**Response 200:** `UserResponse`

---

## Sessions

### POST /api/sessions/
Create a new monitoring session.

**Request body:**
```json
{ "mode": "simulation", "max_capacity": 10, "notes": "Morning shift" }
```
`mode`: `"simulation"` | `"camera"`

**Response 201:** `SessionResponse`

---

### GET /api/sessions/
List all sessions (paginated).

**Query params:** `skip=0`, `limit=50`  
**Response 200:** `[SessionResponse]`

---

### GET /api/sessions/{session_id}
Get a specific session.

**Response 200:** `SessionResponse` | 404

---

### PATCH /api/sessions/{session_id}/end
Mark session as ended.

**Response 200:** `SessionResponse`

---

## Frame Inference

### POST /api/frames/process
Core inference endpoint. Runs YOLOv11 + MediaPipe (or simulation), persists all data, evaluates alert rules.

**Request body:**
```json
{
  "session_id": "uuid",
  "mode": "simulation",
  "max_capacity": 10,
  "camera_index": 0
}
```

**Response 200:**
```json
{
  "id": "uuid",
  "session_id": "uuid",
  "frame_seq": 42,
  "captured_at": "2024-01-15T09:30:00Z",
  "occupancy": 7,
  "max_capacity": 10,
  "overcapacity": false,
  "posture_state": "Good",
  "posture_score": 88.5,
  "posture_vector": {
    "shoulder_ear_angle_deg": 4.8,
    "forward_head_distance_normalized": 0.09,
    "symmetry_score": 0.94
  },
  "engagement_score": 76.2,
  "telemetry": {
    "inference_latency_ms": 22.4,
    "fps": 44.6,
    "memory_used_mb": 512.0,
    "memory_total_mb": 8192.0,
    "memory_pct": 6.2,
    "cpu_pct": 18.5,
    "uptime_seconds": 3600.0
  },
  "yolo_active": false,
  "mediapipe_active": false
}
```

---

## Analytics

### GET /api/analytics/summary
Aggregated KPIs for a time window.

**Query params:** `session_id` (optional), `hours=24`  
**Response 200:**
```json
{
  "period_start": "2024-01-15T00:00:00Z",
  "period_end": "2024-01-16T00:00:00Z",
  "total_frames": 2880,
  "avg_occupancy": 6.4,
  "max_occupancy": 12,
  "avg_engagement": 72.1,
  "posture_distribution": { "Good": 1800, "Slouched": 700, "Absent": 380 },
  "overcapacity_events": 3,
  "avg_latency_ms": 23.5,
  "peak_hour": 10
}
```

---

### GET /api/analytics/occupancy
Occupancy time series.

**Query params:** `session_id`, `hours=4`, `limit=500`  
**Response 200:** `[{ timestamp, occupancy, max_capacity, utilization_pct }]`

---

### GET /api/analytics/engagement
Engagement score time series.

**Query params:** `session_id`, `hours=4`, `limit=500`  
**Response 200:** `[{ timestamp, engagement_score, posture_state }]`

---

### GET /api/analytics/heatmap
Average occupancy by hour-of-day × day-of-week.

**Query params:** `session_id`  
**Response 200:** `[{ hour, day_of_week, avg_occupancy, sample_count }]`

---

### GET /api/analytics/posture-distribution
Posture state counts and percentages.

**Query params:** `session_id`, `hours=24`  
**Response 200:**
```json
{
  "distribution": { "Good": 1200, "Slouched": 450, "Absent": 150 },
  "percentages":  { "Good": 66.7, "Slouched": 25.0, "Absent": 8.3 },
  "total": 1800
}
```

---

### GET /api/analytics/daily-summary
Summary metrics for a single day.

**Query params:** `date` (ISO format, default today), `session_id`  
**Response 200:** `DailySummary`

---

## Alerts

### GET /api/alerts/
List alert events.

**Query params:** `session_id`, `unresolved_only=false`, `skip=0`, `limit=100`  
**Response 200:** `[AlertResponse]`

---

### GET /api/alerts/counts
Count totals, open, and critical alerts.

**Response 200:** `{ "total": 42, "open": 5, "critical": 1 }`

---

### PATCH /api/alerts/{alert_id}/acknowledge
Mark alert as acknowledged.

**Request body:** `{ "acknowledged": true }`  
**Response 200:** `AlertResponse`

---

### PATCH /api/alerts/{alert_id}/resolve
Mark alert as resolved.

**Response 200:** `{ "status": "resolved", "alert_id": "uuid" }`

---

## Reports

### GET /api/reports/export/csv
Download occupancy history as CSV.

**Query params:** `session_id`, `hours=24`  
**Response 200:** `text/csv` attachment

---

### GET /api/reports/export/excel
Download report as Excel workbook with two sheets.

**Query params:** `session_id`, `hours=24`  
**Response 200:** `.xlsx` attachment

---

### GET /api/reports/export/pdf
Download summary report as PDF (falls back to CSV if reportlab unavailable).

**Query params:** `session_id`, `hours=24`  
**Response 200:** `.pdf` or `.csv` attachment

---

## ML Pipeline

### POST /api/ml/experiments
Create and start a training experiment (runs in background thread).

**Request body:**
```json
{
  "name": "Posture Classifier v2",
  "model_type": "posture_classifier",
  "version": "1.0.0",
  "hyperparams": { "n_estimators": 150, "max_depth": 8 },
  "notes": "Increased estimators"
}
```
`model_type`: `"posture_classifier"` | `"engagement_predictor"` | `"occupancy_forecaster"` | `"anomaly_detector"`

**Response 201:** `ExperimentResponse` (status: `"pending"`)

---

### GET /api/ml/experiments
List all experiments (paginated, optional model_type filter).

**Query params:** `model_type`, `skip=0`, `limit=50`  
**Response 200:** `[ExperimentResponse]`

---

### GET /api/ml/experiments/{exp_id}
Get a specific experiment including final metrics.

**Response 200:** `ExperimentResponse` | 404

---

### GET /api/ml/models/status
Current status of all four model types.

**Response 200:**
```json
{
  "posture_classifier":   { "loaded": true, "artifact_path": "...", "version_count": 2 },
  "engagement_predictor": { "loaded": false, "artifact_path": null, "version_count": 0 },
  "occupancy_forecaster": { "loaded": false, "artifact_path": null, "version_count": 0 },
  "anomaly_detector":     { "loaded": false, "artifact_path": null, "version_count": 0 }
}
```

---

## Users (Admin only)

### GET /api/users/
List all users.

### POST /api/users/
Create a new user.

### GET /api/users/{user_id}
Get a specific user (admin or self).

### PATCH /api/users/{user_id}
Update user role or active status.

---

## System

### GET /api/health
Service health probe — no auth required.

**Response 200:** `{ "status": "healthy", "version": "2.0.0", "service": "..." }`

---

## Error Response Format

All errors follow RFC 7807 via FastAPI defaults:

```json
{
  "detail": "Human-readable error message"
}
```

Common status codes:
- `400` — Validation error
- `401` — Missing or invalid JWT
- `403` — Insufficient role permissions
- `404` — Resource not found
- `409` — Conflict (duplicate username/email)
- `422` — Request body validation failed
- `500` — Internal server error
