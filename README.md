# SmartSpace Analytics Platform

**Production-grade smart space monitoring and analytics platform.**  
Real-time occupancy detection · Ergonomics analysis · ML pipeline · PostgreSQL persistence

[![CI](https://github.com/your-org/smartspace/actions/workflows/ci.yml/badge.svg)](https://github.com/your-org/smartspace/actions)
[![Python](https://img.shields.io/badge/python-3.11-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green.svg)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35-red.svg)](https://streamlit.io)

---

## Overview

SmartSpace is a full-stack, production-style analytics platform for intelligent space management. It combines computer vision (YOLOv11 + MediaPipe Pose) with a complete ML pipeline, a PostgreSQL-backed analytics store, JWT authentication, and a professional enterprise dashboard.

**Built to demonstrate:**
- Decoupled microservices architecture
- Async FastAPI + SQLAlchemy patterns
- Real-time computer vision inference
- Complete ML training pipeline with experiment tracking
- Professional SaaS-grade UI design
- Production DevOps (Docker, GitHub Actions CI/CD)

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                      Docker Network                              │
│                                                                  │
│  ┌──────────────┐    ┌──────────────────┐    ┌──────────────┐  │
│  │  PostgreSQL  │◄───│  Backend API     │◄───│  Frontend    │  │
│  │  Port 5432   │    │  FastAPI :8000   │    │  Streamlit   │  │
│  │              │    │                  │    │  :8501       │  │
│  │  • users     │    │  • /api/auth     │    │              │  │
│  │  • sessions  │    │  • /api/frames   │    │  Dashboard   │  │
│  │  • frames    │    │  • /api/analytics│    │  Analytics   │  │
│  │  • alerts    │    │  • /api/alerts   │    │  Alerts      │  │
│  │  • history   │    │  • /api/ml       │    │  Reports     │  │
│  │  • ml_exps   │    │  • /api/reports  │    │  ML Pipeline │  │
│  └──────────────┘    │                  │    │  Users       │  │
│                      │  YOLOv11n        │    └──────────────┘  │
│                      │  MediaPipe Pose  │                       │
│                      │  scikit-learn    │                       │
│                      └──────────────────┘                       │
└─────────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
smartspace/
├── backend/
│   ├── api/routes/          # FastAPI route handlers
│   │   ├── auth.py          # JWT login/register
│   │   ├── frames.py        # Core inference endpoint
│   │   ├── analytics.py     # Trend & summary queries
│   │   ├── alerts.py        # Alert management
│   │   ├── sessions.py      # Session CRUD
│   │   ├── users.py         # User management
│   │   ├── reports.py       # CSV/Excel/PDF export
│   │   └── ml.py            # ML experiment API
│   ├── database/
│   │   ├── connection.py    # Async SQLAlchemy engine
│   │   ├── models.py        # ORM table definitions
│   │   └── crud.py          # Database access layer
│   ├── ml/
│   │   ├── models/          # Inference wrappers
│   │   └── pipeline/        # Training, evaluation, validation
│   ├── schemas/schemas.py   # Pydantic v2 request/response models
│   ├── services/
│   │   ├── inference.py     # YOLOv11 + MediaPipe + simulation
│   │   └── alert_engine.py  # Rule-based alert generation
│   ├── utils/
│   │   ├── auth.py          # JWT + password hashing
│   │   └── logging.py       # Structured logging
│   ├── tests/               # pytest test suite
│   └── main.py              # FastAPI app entry point
├── frontend/
│   └── app.py               # Streamlit dashboard
├── ml_pipeline/
│   ├── datasets/            # Parquet training datasets
│   ├── experiments/         # Evaluation reports
│   └── weights/             # Pickled model artifacts
├── scripts/
│   ├── seed_admin.py        # Bootstrap admin user
│   └── run_training.py      # CLI model trainer
├── alembic/                 # Database migrations
├── docs/                    # Documentation
├── .github/workflows/ci.yml # GitHub Actions CI/CD
├── docker-compose.yml
├── Dockerfile.backend
├── Dockerfile.frontend
├── requirements.txt
└── requirements-frontend.txt
```

---

## Quick Start

### Option A — Docker Compose (recommended)

```bash
# 1. Clone the repository
git clone https://github.com/your-org/smartspace.git
cd smartspace

# 2. Copy environment file
cp .env.example .env

# 3. Start all services
docker compose up --build -d

# 4. Seed the admin user (auto-runs on first boot)
docker compose exec backend python scripts/seed_admin.py

# 5. Open the dashboard
open http://localhost:8501
```

Default login: **admin / smartspace2024**

API documentation: http://localhost:8000/api/docs

### Option B — Local Development

```bash
# Install backend dependencies
pip install -r requirements.txt

# Install frontend dependencies  
pip install -r requirements-frontend.txt

# Copy and configure environment
cp .env.example .env

# Create database tables and seed admin
python scripts/seed_admin.py

# Terminal 1: start backend
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload

# Terminal 2: start frontend
BACKEND_URL=http://localhost:8000 streamlit run frontend/app.py --server.port 8501
```

---

## API Reference

| Method | Endpoint | Auth | Description |
|--------|----------|------|-------------|
| GET | `/api/health` | — | Service health probe |
| POST | `/api/auth/login` | — | Login, returns JWT |
| POST | `/api/auth/register` | — | Register new user |
| GET | `/api/auth/me` | JWT | Current user info |
| POST | `/api/sessions/` | JWT | Create monitoring session |
| GET | `/api/sessions/` | JWT | List sessions |
| POST | `/api/frames/process` | JWT | Core inference endpoint |
| GET | `/api/analytics/summary` | JWT | Aggregated KPIs |
| GET | `/api/analytics/occupancy` | JWT | Occupancy time series |
| GET | `/api/analytics/engagement` | JWT | Engagement time series |
| GET | `/api/analytics/heatmap` | JWT | Hour/day heatmap data |
| GET | `/api/alerts/` | JWT | List alerts |
| PATCH | `/api/alerts/{id}/acknowledge` | JWT | Acknowledge alert |
| GET | `/api/reports/export/csv` | JWT | Download CSV report |
| GET | `/api/reports/export/excel` | JWT | Download Excel report |
| GET | `/api/reports/export/pdf` | JWT | Download PDF report |
| POST | `/api/ml/experiments` | JWT | Start model training |
| GET | `/api/ml/experiments` | JWT | List experiments |
| GET | `/api/ml/models/status` | JWT | Model registry status |

Full interactive docs at `/api/docs` (Swagger UI).

---

## ML Pipeline

Four models are included:

| Model | Algorithm | Task | Key Features |
|-------|-----------|------|--------------|
| `posture_classifier` | Random Forest | 3-class classification | Shoulder-ear angle, FHD, symmetry |
| `engagement_predictor` | Gradient Boosting | Regression (0–100) | Posture label, occupancy ratio, time |
| `occupancy_forecaster` | Ridge Regression | Regression (persons) | Cyclical time, previous occupancy |
| `anomaly_detector` | Isolation Forest | Binary anomaly detection | Occupancy, latency, engagement |

### Training a model

```bash
# Via CLI
python scripts/run_training.py --model posture_classifier --n-estimators 150

# Train all models
python scripts/run_training.py --model all

# Via API (starts background training job)
curl -X POST http://localhost:8000/api/ml/experiments \
  -H "Authorization: Bearer <token>" \
  -d '{"name": "My Experiment", "model_type": "posture_classifier"}'
```

---

## Testing

```bash
# Run all tests
pytest

# Run with coverage report
pytest --cov=backend --cov-report=html

# Run specific test file
pytest backend/tests/test_api.py -v
```

---

## User Roles

| Role | Permissions |
|------|-------------|
| `admin` | Full access — user management, all data, all settings |
| `analyst` | Analytics, alerts, reports, ML pipeline |
| `viewer` | Dashboard and analytics read-only |

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `DATABASE_URL` | SQLite | Database connection string |
| `SECRET_KEY` | (dev key) | JWT signing secret — **change in production** |
| `TOKEN_EXPIRE_MINS` | `480` | JWT token lifetime (8 hours) |
| `ADMIN_USERNAME` | `admin` | Seed admin username |
| `ADMIN_PASSWORD` | `smartspace2024` | Seed admin password |
| `BACKEND_URL` | `http://localhost:8000` | Frontend → backend URL |
| `POLL_INTERVAL_S` | `1.2` | Dashboard refresh rate (seconds) |
| `ML_WEIGHTS_DIR` | `./ml_pipeline/weights` | Model artifact directory |

---

## Alerting Rules

| Alert Type | Trigger | Severity |
|------------|---------|----------|
| `overcapacity` | occupancy > max_capacity | Critical |
| `poor_posture` | posture_score < 40 AND state = Slouched | Warning |
| `low_engagement` | engagement_score < 30 | Warning |
| `high_inference_latency` | latency > 150ms | Info |
| `occupancy_spike` | occupancy doubles (≥3 person jump) | Warning |

All alerts have a 60-second cooldown to prevent flooding.

---

## Future Roadmap

- [ ] WebSocket real-time streaming (replace HTTP polling)
- [ ] Multi-zone / multi-camera support
- [ ] LDAP / SSO authentication
- [ ] Email/Slack alert notifications
- [ ] Scheduled report delivery
- [ ] Grafana metrics integration
- [ ] Edge deployment (Raspberry Pi / Jetson Nano)
- [ ] Mobile app companion
- [ ] Natural language analytics queries
- [ ] Federated multi-site deployment

---

## Screenshots

> Start the application and navigate to each page to generate screenshots for this section.

| Dashboard | Analytics | Alerts | ML Pipeline |
|-----------|-----------|--------|-------------|
| Real-time KPIs | Trend charts | Alert log | Experiment tracking |

---

## License

MIT License — see [LICENSE](LICENSE) for details.
