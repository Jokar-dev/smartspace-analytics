# SmartSpace — Setup Guide

## Prerequisites

| Requirement | Minimum version | Notes |
|---|---|---|
| Python | 3.11 | 3.12 also supported |
| pip | 23+ | |
| Docker | 20.10+ | For containerised deployment |
| Docker Compose | 2.0+ | |
| Git | Any | |
| PostgreSQL | 14+ | Only needed for production; SQLite used in dev |

---

## Option A — Local Development (SQLite, no Docker)

### 1. Clone and enter the project

```bash
git clone https://github.com/your-org/smartspace.git
cd smartspace
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
.venv\Scripts\activate           # Windows
```

### 3. Install backend dependencies

```bash
pip install -r requirements.txt
```

### 4. Install frontend dependencies

```bash
pip install -r requirements-frontend.txt
```

### 5. Configure environment

```bash
cp .env.example .env
# Edit .env if you want to change admin credentials or other settings
# Defaults work out of the box for local development
```

### 6. Start the backend

The admin user is created automatically on first startup.

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

You should see:
```
INFO  SmartSpace API starting — creating database tables
INFO  Database tables ready
INFO  Admin user 'admin' created automatically on first startup
INFO  Application startup complete.
```

### 7. Start the frontend (separate terminal)

```bash
BACKEND_URL=http://localhost:8000 streamlit run frontend/app.py --server.port 8501
```

### 8. Open the dashboard

Navigate to **http://localhost:8501**

Log in with: **admin / smartspace2024**

API documentation: **http://localhost:8000/api/docs**

---

## Option B — Docker Compose (PostgreSQL, production-like)

### 1. Clone and configure

```bash
git clone https://github.com/your-org/smartspace.git
cd smartspace
cp .env.example .env
# Edit .env — especially SECRET_KEY and ADMIN_PASSWORD for production
```

### 2. Build and start all services

```bash
docker compose up --build -d
```

This starts three containers:
- `smartspace_db` — PostgreSQL 16 on port 5432
- `smartspace_backend` — FastAPI on port 8000
- `smartspace_frontend` — Streamlit on port 8501

The backend waits for PostgreSQL to be healthy before starting.  
The admin user is created automatically when the backend first starts.

### 3. Monitor startup

```bash
docker compose logs -f backend
```

### 4. Open the dashboard

Navigate to **http://localhost:8501**

### 5. Useful Docker Compose commands

```bash
# View all service status
docker compose ps

# Tail logs
docker compose logs -f

# Restart a single service
docker compose restart backend

# Stop everything
docker compose down

# Stop and remove volumes (wipes database)
docker compose down -v

# Rebuild after code changes
docker compose up --build -d
```

---

## Option C — With Alembic Migrations (production workflow)

Instead of `create_all` (used by the app in development), use Alembic for proper migration tracking:

```bash
# Apply all migrations to the database
DATABASE_URL=sqlite+aiosqlite:///./smartspace.db alembic upgrade head

# Check current revision
alembic current

# View migration history
alembic history

# Auto-generate a new migration after ORM model changes
alembic revision --autogenerate -m "Add new_table"

# Roll back one migration
alembic downgrade -1
```

---

## Running the Test Suite

```bash
# Run all tests with coverage report
pytest

# Run a specific file
pytest backend/tests/test_api.py -v

# Run only fast unit tests (skip slow API tests)
pytest backend/tests/test_services.py backend/tests/test_crud.py -v

# Generate HTML coverage report
pytest --cov=backend --cov-report=html
open htmlcov/index.html
```

---

## Training ML Models

### Via CLI (no server required)

```bash
# Train a single model
python scripts/run_training.py --model posture_classifier

# Train all four models
python scripts/run_training.py --model all

# Custom hyperparameters
python scripts/run_training.py --model engagement_predictor \
  --n-estimators 200 \
  --learning-rate 0.03
```

### Via API (server must be running)

```bash
curl -X POST http://localhost:8000/api/ml/experiments \
  -H "Authorization: Bearer <token>" \
  -H "Content-Type: application/json" \
  -d '{"name": "My Experiment", "model_type": "posture_classifier", "hyperparams": {"n_estimators": 100}}'
```

---

## Environment Variables Reference

| Variable | Default | Description |
|---|---|---|
| `DATABASE_URL` | `sqlite+aiosqlite:///./smartspace.db` | Database connection string |
| `SECRET_KEY` | `change-this-...` | JWT signing secret — **must change in production** |
| `TOKEN_EXPIRE_MINS` | `480` | JWT lifetime (8 hours) |
| `ADMIN_USERNAME` | `admin` | Auto-created admin username |
| `ADMIN_EMAIL` | `admin@smartspace.local` | Admin email |
| `ADMIN_PASSWORD` | `smartspace2024` | Admin password — **change in production** |
| `ADMIN_FULL_NAME` | `System Administrator` | Admin display name |
| `ML_WEIGHTS_DIR` | `./ml_pipeline/weights` | Model artifact directory |
| `BACKEND_URL` | `http://localhost:8000` | Frontend → backend URL |
| `REQUEST_TIMEOUT` | `5` | HTTP timeout in seconds |
| `POLL_INTERVAL_S` | `1.2` | Dashboard refresh interval |
| `DB_ECHO` | `false` | Log all SQL queries (debug) |

---

## Troubleshooting

**Backend fails to start — "Address already in use"**
```bash
lsof -ti:8000 | xargs kill -9
```

**Frontend cannot reach backend**
- Confirm `BACKEND_URL` matches where the backend is running
- In Docker Compose, the frontend uses `http://backend:8000` (service name)
- For local dev, use `http://localhost:8000`

**Login fails — "Invalid credentials"**
- The admin user is auto-created only on first startup
- Check backend logs for: `Admin user 'admin' created automatically`
- If you changed `ADMIN_PASSWORD` in `.env` after first startup, the password will not update automatically — delete the database file and restart

**Database migration errors**
```bash
# Check current state
alembic current

# Reset to clean state (DEV ONLY — destroys all data)
alembic downgrade base
alembic upgrade head
```

**"ModuleNotFoundError: No module named 'backend'"**
- Run commands from the project root directory (`/path/to/smartspace`)
- Ensure virtual environment is activated
