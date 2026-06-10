"""
ML Training Pipeline — lightweight scikit-learn models for:
  - posture_classifier      (Random Forest)
  - engagement_predictor    (Gradient Boosting Regressor)
  - occupancy_forecaster    (Ridge Regression + time features)
  - anomaly_detector        (Isolation Forest)

Each model can be trained from the database history or synthetic data.
Experiment tracking writes JSON metrics files alongside pickled artifacts.
"""

from __future__ import annotations

import json
import os
import pickle
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

WEIGHTS_DIR = Path(os.environ.get("ML_WEIGHTS_DIR", "./ml_pipeline/weights"))
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

# Track model load status in-process
_loaded_models: Dict[str, Any] = {}


# ---------------------------------------------------------------------------
# Synthetic dataset generators
# ---------------------------------------------------------------------------

def _generate_posture_data(n: int = 2000) -> Tuple[np.ndarray, np.ndarray]:
    """
    Features: [shoulder_ear_angle, forward_head_dist, symmetry_score, occupancy_ratio]
    Labels:   0=Good, 1=Slouched, 2=Absent
    """
    rng = np.random.default_rng(42)
    X, y = [], []

    for _ in range(n // 3):
        X.append([rng.normal(5, 2.5), rng.normal(0.08, 0.02), rng.normal(0.95, 0.03), rng.uniform(0.2, 0.9)])
        y.append(0)
    for _ in range(n // 3):
        X.append([rng.normal(18, 4), rng.normal(0.35, 0.08), rng.normal(0.75, 0.08), rng.uniform(0.3, 1.0)])
        y.append(1)
    for _ in range(n // 3):
        X.append([rng.normal(35, 8), rng.normal(0.60, 0.10), rng.normal(0.5, 0.15), rng.uniform(0.0, 0.5)])
        y.append(2)

    X_arr = np.array(X, dtype=np.float32)
    y_arr = np.array(y, dtype=np.int32)
    idx   = rng.permutation(len(X_arr))
    return X_arr[idx], y_arr[idx]


def _generate_engagement_data(n: int = 3000) -> Tuple[np.ndarray, np.ndarray]:
    """
    Features: [posture_label, occ_ratio, hour_sin, hour_cos, symmetry_score]
    Labels:   engagement_score (float 0-100)
    """
    rng = np.random.default_rng(42)
    X, y = [], []

    for _ in range(n):
        posture       = rng.integers(0, 3)
        occ_ratio     = rng.uniform(0, 1.2)
        hour          = rng.integers(0, 24)
        hour_sin      = np.sin(2 * np.pi * hour / 24)
        hour_cos      = np.cos(2 * np.pi * hour / 24)
        symmetry      = rng.uniform(0.5, 1.0)

        base = 80.0 - posture * 15 - abs(occ_ratio - 0.6) * 20
        eng  = float(np.clip(base + rng.normal(0, 5), 0, 100))

        X.append([float(posture), occ_ratio, hour_sin, hour_cos, symmetry])
        y.append(eng)

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def _generate_occupancy_data(n: int = 5000) -> Tuple[np.ndarray, np.ndarray]:
    """
    Features: [hour_sin, hour_cos, dow_sin, dow_cos, prev_occupancy]
    Labels:   occupancy (int)
    """
    rng = np.random.default_rng(42)
    X, y = [], []

    for _ in range(n):
        hour  = rng.integers(0, 24)
        dow   = rng.integers(0, 7)
        prev  = rng.integers(0, 15)

        h_sin = np.sin(2 * np.pi * hour / 24)
        h_cos = np.cos(2 * np.pi * hour / 24)
        d_sin = np.sin(2 * np.pi * dow / 7)
        d_cos = np.cos(2 * np.pi * dow / 7)

        # Typical office pattern
        if 9 <= hour <= 17 and dow < 5:
            base = 7
        elif 12 <= hour <= 13 and dow < 5:
            base = 10
        else:
            base = 1

        occ = max(0, int(rng.normal(base, 2)))
        X.append([h_sin, h_cos, d_sin, d_cos, float(prev)])
        y.append(occ)

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def _generate_anomaly_data(n: int = 2000) -> np.ndarray:
    """Normal occupancy samples for Isolation Forest training."""
    rng = np.random.default_rng(42)
    rows = []
    for _ in range(n):
        occ        = rng.integers(0, 12)
        latency    = rng.gamma(4, 5) + 5
        engagement = rng.normal(70, 15)
        rows.append([float(occ), latency, float(np.clip(engagement, 0, 100))])
    return np.array(rows, dtype=np.float32)


# ---------------------------------------------------------------------------
# Training functions
# ---------------------------------------------------------------------------

def _train_posture_classifier(hyperparams: Dict[str, Any]) -> Dict[str, float]:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline

    X, y = _generate_posture_data(3000)
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=hyperparams.get("n_estimators", 100),
            max_depth=hyperparams.get("max_depth", 8),
            random_state=42,
            n_jobs=-1,
        )),
    ])
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_val)

    metrics = {
        "accuracy":  float(accuracy_score(y_val, y_pred)),
        "f1_macro":  float(f1_score(y_val, y_pred, average="macro")),
        "train_samples": len(X_train),
        "val_samples":   len(X_val),
    }
    return pipeline, metrics


def _train_engagement_predictor(hyperparams: Dict[str, Any]) -> Dict[str, float]:
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import mean_absolute_error, r2_score
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline

    X, y = _generate_engagement_data(4000)
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("reg", GradientBoostingRegressor(
            n_estimators=hyperparams.get("n_estimators", 150),
            learning_rate=hyperparams.get("learning_rate", 0.05),
            max_depth=hyperparams.get("max_depth", 4),
            random_state=42,
        )),
    ])
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_val)

    metrics = {
        "mae":  float(mean_absolute_error(y_val, y_pred)),
        "r2":   float(r2_score(y_val, y_pred)),
        "train_samples": len(X_train),
        "val_samples":   len(X_val),
    }
    return pipeline, metrics


def _train_occupancy_forecaster(hyperparams: Dict[str, Any]) -> Dict[str, float]:
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import mean_absolute_error
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline

    X, y = _generate_occupancy_data(6000)
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("reg", Ridge(alpha=hyperparams.get("alpha", 1.0))),
    ])
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_val)

    metrics = {
        "mae":  float(mean_absolute_error(y_val, y_pred)),
        "train_samples": len(X_train),
        "val_samples":   len(X_val),
    }
    return pipeline, metrics


def _train_anomaly_detector(hyperparams: Dict[str, Any]) -> Dict[str, float]:
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline

    X = _generate_anomaly_data(3000)

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("iso", IsolationForest(
            contamination=hyperparams.get("contamination", 0.05),
            n_estimators=hyperparams.get("n_estimators", 100),
            random_state=42,
        )),
    ])
    pipeline.fit(X)

    metrics = {
        "train_samples": len(X),
        "val_samples": 0,
        "contamination": hyperparams.get("contamination", 0.05),
    }
    return pipeline, metrics


_TRAINER_MAP = {
    "posture_classifier":   _train_posture_classifier,
    "engagement_predictor": _train_engagement_predictor,
    "occupancy_forecaster": _train_occupancy_forecaster,
    "anomaly_detector":     _train_anomaly_detector,
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_training(exp_id: str, model_type: str, hyperparams: Dict[str, Any]) -> None:
    """
    Background task — trains the requested model and saves artifact + metrics.
    Updates the experiment record in the database on completion.
    """
    import asyncio
    from backend.database.connection import AsyncSessionLocal
    from backend.database import crud as db_crud

    async def _update_db(status: str, metrics: dict, artifact_path: str) -> None:
        try:
            async with AsyncSessionLocal() as session:
                await db_crud.update_experiment(
                    session, exp_id,
                    status=status,
                    metrics=metrics,
                    artifact_path=artifact_path,
                    completed_at=datetime.now(timezone.utc),
                )
                await session.commit()
        except Exception as db_exc:
            # Non-fatal: log but do not crash the training job
            import sys
            print(f"[trainer] DB update skipped ({db_exc})", file=sys.stderr)

    t0 = time.time()
    trainer_fn = _TRAINER_MAP.get(model_type)
    if trainer_fn is None:
        asyncio.run(_update_db("failed", {"error": "Unknown model type"}, ""))
        return

    try:
        asyncio.run(_update_db("running", {}, ""))
        pipeline, metrics = trainer_fn(hyperparams)
        elapsed = round(time.time() - t0, 2)
        metrics["training_time_seconds"] = elapsed

        artifact_path = WEIGHTS_DIR / f"{model_type}_v{exp_id[:8]}.pkl"
        with open(artifact_path, "wb") as f:
            pickle.dump(pipeline, f)

        metrics_path = WEIGHTS_DIR / f"{model_type}_v{exp_id[:8]}_metrics.json"
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)

        _loaded_models[model_type] = pipeline
        asyncio.run(_update_db("completed", metrics, str(artifact_path)))

    except Exception as exc:
        asyncio.run(_update_db("failed", {"error": str(exc)}, ""))


def model_status(model_type: str) -> dict:
    """Return status of a loaded model."""
    artifact_files = list(WEIGHTS_DIR.glob(f"{model_type}_*.pkl"))
    latest = str(sorted(artifact_files)[-1]) if artifact_files else None
    return {
        "loaded":        model_type in _loaded_models,
        "artifact_path": latest,
        "version_count": len(artifact_files),
    }


def load_model(model_type: str) -> Optional[Any]:
    """Load latest artifact for a model type."""
    if model_type in _loaded_models:
        return _loaded_models[model_type]

    artifacts = sorted(WEIGHTS_DIR.glob(f"{model_type}_*.pkl"))
    if not artifacts:
        return None

    with open(artifacts[-1], "rb") as f:
        model = pickle.load(f)
    _loaded_models[model_type] = model
    return model
