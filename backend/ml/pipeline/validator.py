"""
backend/ml/pipeline/validator.py
==================================
Model validation utilities — run post-training checks to verify
a trained model meets quality thresholds before promotion to production.

Provides:
- Threshold-based acceptance criteria
- Input schema validation
- Inference smoke tests
- Drift detection helpers
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from backend.ml.pipeline.evaluator import classification_metrics, regression_metrics
from backend.ml.pipeline.feature_engineering import (
    frame_to_posture_features,
    frame_to_engagement_features,
    frame_to_occupancy_features,
)

# ---------------------------------------------------------------------------
# Acceptance thresholds
# ---------------------------------------------------------------------------

ACCEPTANCE_THRESHOLDS: Dict[str, Dict[str, float]] = {
    "posture_classifier": {
        "accuracy":  0.82,
        "f1_macro":  0.78,
    },
    "engagement_predictor": {
        "r2":  0.55,
        "mae": 15.0,    # max acceptable MAE in engagement score points
    },
    "occupancy_forecaster": {
        "mae": 2.5,     # max acceptable MAE in number of persons
    },
    "anomaly_detector": {
        "contamination_ratio": 0.15,  # max expected contamination
    },
}


# ---------------------------------------------------------------------------
# Smoke test data
# ---------------------------------------------------------------------------

_SMOKE_POSTURE_INPUTS = np.array([
    [5.0, 0.08, 0.95, 0.5],   # Good
    [18.0, 0.35, 0.75, 0.7],  # Slouched
    [35.0, 0.60, 0.50, 0.3],  # Absent
], dtype=np.float32)

_SMOKE_ENGAGEMENT_INPUTS = np.array([
    [0, 0.6, 0.0, 1.0, 0.95],  # Good posture, moderate density, noon
    [1, 0.9, 0.0, 1.0, 0.75],  # Slouched, crowded
    [2, 0.1, 0.0, 1.0, 0.50],  # Absent, empty
], dtype=np.float32)

_SMOKE_OCCUPANCY_INPUTS = np.array([
    [0.0, 1.0, 1.0, 0.0, 5.0],   # noon Monday, prev=5
    [-1.0, 0.0, -1.0, 0.0, 0.0], # midnight Sunday, prev=0
], dtype=np.float32)


# ---------------------------------------------------------------------------
# Smoke tests
# ---------------------------------------------------------------------------

def smoke_test(model: Any, model_type: str) -> Dict[str, Any]:
    """
    Run a small inference smoke test to confirm the model is callable.
    Returns {"passed": True/False, "predictions": [...], "error": None/str}
    """
    try:
        if model_type == "posture_classifier":
            preds = model.predict(_SMOKE_POSTURE_INPUTS)
            expected_shape = (3,)
        elif model_type == "engagement_predictor":
            preds = model.predict(_SMOKE_ENGAGEMENT_INPUTS)
            expected_shape = (3,)
        elif model_type == "occupancy_forecaster":
            preds = model.predict(_SMOKE_OCCUPANCY_INPUTS)
            expected_shape = (2,)
        elif model_type == "anomaly_detector":
            preds = model.predict(_SMOKE_POSTURE_INPUTS)
            expected_shape = (3,)
        else:
            return {"passed": False, "error": f"Unknown model type: {model_type}"}

        if preds.shape != expected_shape:
            return {
                "passed": False,
                "error":  f"Output shape {preds.shape} != expected {expected_shape}",
            }

        return {
            "passed":      True,
            "predictions": preds.tolist(),
            "error":       None,
        }
    except Exception as exc:
        return {"passed": False, "predictions": [], "error": str(exc)}


# ---------------------------------------------------------------------------
# Threshold validation
# ---------------------------------------------------------------------------

def validate_against_thresholds(
    model_type: str,
    metrics: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Check evaluation metrics against acceptance thresholds.
    Returns {"passed": bool, "checks": [{metric, value, threshold, passed}]}
    """
    thresholds = ACCEPTANCE_THRESHOLDS.get(model_type, {})
    checks: List[Dict[str, Any]] = []
    all_passed = True

    for metric, threshold in thresholds.items():
        value = metrics.get(metric)
        if value is None:
            checks.append({
                "metric": metric, "value": None,
                "threshold": threshold, "passed": False,
                "note": "Metric not present in evaluation results",
            })
            all_passed = False
            continue

        # Lower-is-better metrics
        if metric in ("mae", "mse", "rmse", "contamination_ratio"):
            passed = float(value) <= threshold
        else:
            passed = float(value) >= threshold

        if not passed:
            all_passed = False

        checks.append({
            "metric":    metric,
            "value":     round(float(value), 4),
            "threshold": threshold,
            "passed":    passed,
        })

    return {"passed": all_passed, "checks": checks}


# ---------------------------------------------------------------------------
# Full validation pipeline
# ---------------------------------------------------------------------------

def validate_model(
    model: Any,
    model_type: str,
    val_metrics: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Run the full validation pipeline for a trained model:
    1. Smoke test (basic inference check)
    2. Threshold validation (quality gates)
    """
    smoke  = smoke_test(model, model_type)
    thresh = validate_against_thresholds(model_type, val_metrics)

    overall_passed = smoke["passed"] and thresh["passed"]

    return {
        "model_type":     model_type,
        "overall_passed": overall_passed,
        "smoke_test":     smoke,
        "threshold_checks": thresh,
        "recommendation": "promote" if overall_passed else "retrain",
    }


# ---------------------------------------------------------------------------
# Drift detection
# ---------------------------------------------------------------------------

def detect_distribution_shift(
    reference: np.ndarray,
    current: np.ndarray,
    threshold: float = 0.1,
) -> Dict[str, Any]:
    """
    Simple univariate distribution shift detection using mean/std comparison.
    Uses Population Stability Index (PSI) approximation.
    Returns drift detected flag and per-feature statistics.
    """
    if reference.ndim == 1:
        reference = reference.reshape(-1, 1)
    if current.ndim == 1:
        current = current.reshape(-1, 1)

    n_features = min(reference.shape[1], current.shape[1])
    results    = []

    for i in range(n_features):
        ref_mean = float(reference[:, i].mean())
        cur_mean = float(current[:, i].mean())
        ref_std  = float(reference[:, i].std()) + 1e-9
        cur_std  = float(current[:, i].std())

        mean_shift = abs(cur_mean - ref_mean) / (ref_std)
        std_ratio  = cur_std / ref_std

        drifted = mean_shift > threshold or abs(std_ratio - 1.0) > threshold

        results.append({
            "feature_index": i,
            "ref_mean":      round(ref_mean, 4),
            "cur_mean":      round(cur_mean, 4),
            "mean_shift_z":  round(mean_shift, 4),
            "std_ratio":     round(std_ratio, 4),
            "drifted":       drifted,
        })

    any_drift = any(r["drifted"] for r in results)
    return {
        "drift_detected":  any_drift,
        "threshold":       threshold,
        "feature_results": results,
    }
