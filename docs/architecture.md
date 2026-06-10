# SmartSpace Architecture

## System Overview

SmartSpace is a decoupled microservices platform with three runtime containers:

```
Internet / LAN
      │
      ▼
┌─────────────────┐        ┌──────────────────────────────────────────────┐
│  Browser        │ HTTP   │  Docker Network: smartspace_net              │
│  :8501          │◄──────►│                                              │
└─────────────────┘        │  ┌──────────────┐    ┌────────────────────┐ │
                           │  │  Frontend    │    │  Backend API       │ │
                           │  │  Streamlit   │───►│  FastAPI + Uvicorn │ │
                           │  │  :8501       │    │  :8000             │ │
                           │  └──────────────┘    └────────┬───────────┘ │
                           │                               │             │
                           │                     ┌─────────▼───────────┐ │
                           │                     │  PostgreSQL 16      │ │
                           │                     │  :5432              │ │
                           │                     └─────────────────────┘ │
                           └──────────────────────────────────────────────┘
```

## Backend Layers

```
HTTP Request
     │
     ▼
FastAPI Router (backend/api/routes/)
     │  Route handlers — request validation, auth dependency injection
     ▼
Services (backend/services/)
     │  inference.py   — YOLOv11 + MediaPipe + simulation engine
     │  alert_engine.py — rule-based alert generation
     ▼
ML Pipeline (backend/ml/)
     │  models/  — inference wrappers (posture, engagement, occupancy, anomaly)
     │  pipeline/ — trainer, evaluator, validator, feature engineering, dataset collector
     ▼
Database Layer (backend/database/)
     │  crud.py       — all database access functions
     │  models.py     — SQLAlchemy ORM definitions
     │  connection.py — async engine + session factory
     ▼
PostgreSQL / SQLite
```

## Data Flow: Frame Inference

```
POST /api/frames/process
         │
         ├─ Auth middleware (JWT validation)
         │
         ├─ Load session from DB
         │
         ├─ Inference:
         │    mode=camera  → OpenCV capture → YOLOv11 → MediaPipe Pose
         │    mode=sim     → Stochastic simulation engine
         │
         ├─ Persist:
         │    frame_records, occupancy_history,
         │    posture_history, engagement_history
         │
         ├─ Alert engine: evaluate 5 rules → persist AlertEvents
         │
         └─ Return FrameResponse JSON
```

## Authentication Flow

```
POST /api/auth/login {username, password}
         │
         ├─ Load user by username from DB
         ├─ bcrypt.verify(password, hashed_password)
         ├─ Create JWT: {sub: user_id, role, username, exp}
         └─ Return {access_token, token_type, expires_in, role}

Subsequent requests:
  Authorization: Bearer <token>
         │
         └─ OAuth2PasswordBearer extracts token
              └─ jose.decode() → user_id → DB lookup → User ORM object
```

## ML Pipeline Architecture

```
Dataset Collection (dataset_collector.py)
     │  collect_posture_dataset()    → Parquet files in ml_pipeline/datasets/
     │  collect_engagement_dataset()
     │  collect_occupancy_dataset()
     ▼
Feature Engineering (feature_engineering.py)
     │  Cyclical time encodings (hour, day-of-week)
     │  Posture quality score formula
     │  Occupancy pressure feature
     ▼
Model Training (trainer.py)
     │  posture_classifier     — RandomForestClassifier (sklearn Pipeline)
     │  engagement_predictor   — GradientBoostingRegressor
     │  occupancy_forecaster   — Ridge Regression
     │  anomaly_detector       — IsolationForest
     ▼
Evaluation (evaluator.py)
     │  Classification: accuracy, F1-macro, confusion matrix, per-class metrics
     │  Regression: MAE, RMSE, R²
     │  Reports saved to ml_pipeline/experiments/
     ▼
Validation (validator.py)
     │  Smoke tests — confirms model is callable and produces correct output shape
     │  Threshold gates — acceptance criteria per model type
     │  Drift detection — mean/std shift on feature distributions
     ▼
Artifacts (ml_pipeline/weights/)
     │  {model_type}_{exp_id}.pkl — pickled sklearn Pipeline
     │  {model_type}_{exp_id}_metrics.json — evaluation report
```

## Database Schema

```
users ──────────────────────────────────────────────────────────────
  id, email, username, hashed_password, full_name, role,
  is_active, created_at, last_login

sessions ──────────────────────────────────────────────────────────
  id, user_id → users, mode, max_capacity, started_at,
  ended_at, total_frames, notes

frame_records ─────────────────────────────────────────────────────
  id, session_id → sessions, frame_seq, captured_at,
  occupancy, max_capacity, overcapacity,
  posture_state, posture_score, shoulder_ear_angle,
  forward_head_dist, symmetry_score,
  engagement_score, inference_latency_ms, fps,
  cpu_pct, memory_pct, yolo_active, mediapipe_active,
  detection_meta (JSON)

occupancy_history ─────────────────────────────────────────────────
  id, session_id, recorded_at, occupancy, max_capacity,
  hour_of_day, day_of_week

posture_history ───────────────────────────────────────────────────
  id, session_id, recorded_at, posture_state, posture_score,
  duration_seconds

engagement_history ────────────────────────────────────────────────
  id, session_id, recorded_at, engagement_score, window_minutes

alert_events ──────────────────────────────────────────────────────
  id, session_id, alert_type, severity, message, context (JSON),
  triggered_at, acknowledged, acknowledged_at, acknowledged_by,
  resolved, resolved_at

ml_experiments ────────────────────────────────────────────────────
  id, name, model_type, version, status, hyperparams (JSON),
  metrics (JSON), artifact_path, created_at, completed_at,
  created_by, notes
```

## Technology Stack

| Layer | Technology | Version |
|---|---|---|
| Backend framework | FastAPI | 0.111 |
| ASGI server | Uvicorn + uvloop | 0.30 |
| ORM | SQLAlchemy async | 2.0 |
| Migrations | Alembic | 1.13 |
| Database (prod) | PostgreSQL | 16 |
| Database (dev) | SQLite + aiosqlite | — |
| Auth | python-jose (JWT) + passlib (bcrypt) | — |
| Computer vision | OpenCV headless | 4.9 |
| Object detection | Ultralytics YOLOv11n | 8.2 |
| Pose estimation | MediaPipe | 0.10 |
| ML | scikit-learn | 1.5 |
| Frontend | Streamlit | 1.35 |
| Containerization | Docker + Compose | — |
| CI/CD | GitHub Actions | — |
