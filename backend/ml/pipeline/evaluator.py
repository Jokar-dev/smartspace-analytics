"""
backend/ml/pipeline/evaluator.py
=================================
Model evaluation metrics and reporting for all SmartSpace ML models.

Provides:
- Classification metrics (accuracy, F1, confusion matrix, per-class precision/recall)
- Regression metrics (MAE, RMSE, R²)
- Anomaly detection metrics (contamination ratio, score distribution)
- Human-readable evaluation reports
- Model comparison utilities
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPORTS_DIR = Path("./ml_pipeline/experiments")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Classification evaluation
# ---------------------------------------------------------------------------

def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Compute full classification evaluation metrics.
    Does not require sklearn at call time — uses numpy implementations.
    """
    try:
        from sklearn.metrics import (
            accuracy_score, f1_score, precision_score,
            recall_score, confusion_matrix, classification_report,
        )

        classes = class_names or [str(c) for c in sorted(set(y_true) | set(y_pred))]
        cm      = confusion_matrix(y_true, y_pred).tolist()

        return {
            "accuracy":             float(accuracy_score(y_true, y_pred)),
            "f1_macro":             float(f1_score(y_true, y_pred, average="macro",  zero_division=0)),
            "f1_weighted":          float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
            "precision_macro":      float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
            "recall_macro":         float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
            "confusion_matrix":     cm,
            "class_names":          classes,
            "n_samples":            int(len(y_true)),
            "per_class": {
                name: {
                    "precision": float(precision_score(y_true, y_pred, labels=[i], average="macro", zero_division=0)),
                    "recall":    float(recall_score(y_true, y_pred, labels=[i], average="macro", zero_division=0)),
                    "f1":        float(f1_score(y_true, y_pred, labels=[i], average="macro", zero_division=0)),
                    "support":   int((y_true == i).sum()),
                }
                for i, name in enumerate(classes)
            },
        }
    except ImportError:
        # Fallback numpy implementation
        correct = int((y_true == y_pred).sum())
        return {
            "accuracy":  correct / max(len(y_true), 1),
            "n_samples": int(len(y_true)),
        }


# ---------------------------------------------------------------------------
# Regression evaluation
# ---------------------------------------------------------------------------

def regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    """
    Compute regression evaluation metrics.
    """
    residuals = y_true - y_pred
    mae   = float(np.abs(residuals).mean())
    mse   = float((residuals ** 2).mean())
    rmse  = float(np.sqrt(mse))
    ss_res = float((residuals ** 2).sum())
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    r2    = float(1 - ss_res / (ss_tot + 1e-10))

    return {
        "mae":          round(mae,  4),
        "mse":          round(mse,  4),
        "rmse":         round(rmse, 4),
        "r2":           round(r2,   4),
        "n_samples":    int(len(y_true)),
        "mean_target":  round(float(y_true.mean()), 4),
        "std_target":   round(float(y_true.std()),  4),
        "mean_pred":    round(float(y_pred.mean()), 4),
    }


# ---------------------------------------------------------------------------
# Anomaly detection evaluation
# ---------------------------------------------------------------------------

def anomaly_metrics(
    scores: np.ndarray,
    labels: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Evaluate an anomaly detector.
    scores: raw decision function output (lower = more anomalous)
    labels: optional ground-truth (1=normal, -1=anomaly)
    """
    contamination = float((scores < 0).mean())
    result: Dict[str, Any] = {
        "contamination_ratio": round(contamination, 4),
        "score_mean":  round(float(scores.mean()),  4),
        "score_std":   round(float(scores.std()),   4),
        "score_min":   round(float(scores.min()),   4),
        "score_max":   round(float(scores.max()),   4),
        "n_anomalies": int((scores < 0).sum()),
        "n_samples":   int(len(scores)),
    }

    if labels is not None:
        try:
            from sklearn.metrics import roc_auc_score
            auc = float(roc_auc_score(labels == 1, scores))
            result["roc_auc"] = round(auc, 4)
        except Exception:
            pass

    return result


# ---------------------------------------------------------------------------
# Experiment report
# ---------------------------------------------------------------------------

def generate_report(
    experiment_id: str,
    model_type: str,
    hyperparams: Dict[str, Any],
    train_metrics: Dict[str, Any],
    val_metrics: Dict[str, Any],
    training_time_seconds: float,
    artifact_path: str,
) -> str:
    """
    Generate and persist a JSON evaluation report.
    Returns the path to the saved report file.
    """
    report = {
        "experiment_id":         experiment_id,
        "model_type":            model_type,
        "generated_at":          datetime.now(timezone.utc).isoformat(),
        "training_time_seconds": training_time_seconds,
        "hyperparams":           hyperparams,
        "train_metrics":         train_metrics,
        "val_metrics":           val_metrics,
        "artifact_path":         artifact_path,
    }

    report_path = REPORTS_DIR / f"report_{model_type}_{experiment_id[:8]}.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    return str(report_path)


def load_report(experiment_id: str, model_type: str) -> Optional[Dict[str, Any]]:
    """Load an experiment report by ID."""
    path = REPORTS_DIR / f"report_{model_type}_{experiment_id[:8]}.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def compare_experiments(experiment_ids: List[str], model_type: str) -> List[Dict[str, Any]]:
    """
    Load and compare multiple experiments for the same model type.
    Returns list of report dicts sorted by validation metric.
    """
    reports = []
    for eid in experiment_ids:
        report = load_report(eid, model_type)
        if report:
            reports.append(report)

    # Sort by validation accuracy (classification) or negative MAE (regression)
    def sort_key(r: Dict[str, Any]) -> float:
        vm = r.get("val_metrics", {})
        if "accuracy" in vm:
            return float(vm["accuracy"])
        if "r2" in vm:
            return float(vm["r2"])
        return -float(vm.get("mae", 999))

    return sorted(reports, key=sort_key, reverse=True)


# ---------------------------------------------------------------------------
# Cross-validation helper
# ---------------------------------------------------------------------------

def cross_validate_classifier(
    model_cls,
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
    **model_kwargs,
) -> Dict[str, Any]:
    """
    Run stratified k-fold cross-validation for a classifier.
    Returns mean ± std for accuracy and F1 macro.
    """
    try:
        from sklearn.model_selection import StratifiedKFold, cross_val_score
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        acc_scores = cross_val_score(model_cls(**model_kwargs), X, y, cv=cv, scoring="accuracy")
        f1_scores  = cross_val_score(model_cls(**model_kwargs), X, y, cv=cv, scoring="f1_macro")
        return {
            "cv_accuracy_mean": round(float(acc_scores.mean()), 4),
            "cv_accuracy_std":  round(float(acc_scores.std()),  4),
            "cv_f1_mean":       round(float(f1_scores.mean()),  4),
            "cv_f1_std":        round(float(f1_scores.std()),   4),
            "n_splits":         n_splits,
        }
    except ImportError:
        return {"error": "scikit-learn required for cross-validation"}
