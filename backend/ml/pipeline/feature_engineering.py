"""
backend/ml/pipeline/feature_engineering.py
==========================================
Feature engineering pipeline for all SmartSpace models.

Provides:
- Raw frame dict → feature vector transformations
- Time-based cyclical encodings
- Posture quality scoring formula
- Occupancy pressure feature
- Normalization helpers
"""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Posture quality score
# ---------------------------------------------------------------------------

def compute_posture_score(
    shoulder_ear_angle_deg: float,
    forward_head_distance: float,
    symmetry_score: float,
) -> float:
    """
    Composite posture quality score (0–100).

    Penalises:
    - Forward head displacement (shoulder–ear angle deviation from vertical)
    - Forward head distance (normalised by shoulder width)
    - Lateral asymmetry (shoulder height imbalance)

    Formula derived from clinical ergonomics guidelines:
    - Neutral head position: < 10° → minimal penalty
    - Each degree beyond 10° costs ~3 points
    - Forward head distance penalised quadratically
    """
    angle_penalty = max(0.0, shoulder_ear_angle_deg - 10.0) * 3.0
    fhd_penalty   = forward_head_distance ** 2 * 50.0
    asym_penalty  = (1.0 - symmetry_score) * 20.0

    score = 100.0 - angle_penalty - fhd_penalty - asym_penalty
    return round(float(np.clip(score, 0.0, 100.0)), 2)


# ---------------------------------------------------------------------------
# Cyclical time encodings
# ---------------------------------------------------------------------------

def encode_hour(hour: int) -> Tuple[float, float]:
    """Sine/cosine encoding of hour-of-day (0–23)."""
    return (
        math.sin(2 * math.pi * hour / 24),
        math.cos(2 * math.pi * hour / 24),
    )


def encode_day_of_week(dow: int) -> Tuple[float, float]:
    """Sine/cosine encoding of day-of-week (0=Monday … 6=Sunday)."""
    return (
        math.sin(2 * math.pi * dow / 7),
        math.cos(2 * math.pi * dow / 7),
    )


def encode_month(month: int) -> Tuple[float, float]:
    """Sine/cosine encoding of month (1–12)."""
    return (
        math.sin(2 * math.pi * (month - 1) / 12),
        math.cos(2 * math.pi * (month - 1) / 12),
    )


# ---------------------------------------------------------------------------
# Occupancy pressure feature
# ---------------------------------------------------------------------------

def occupancy_pressure(occupancy: int, max_capacity: int) -> float:
    """
    Scalar feature capturing how crowded the space is.
    Returns value in [-1, 1]:
      < 0 → underpopulated (low energy)
      ~ 0 → near-optimal density
      > 0 → overcrowded (stress)
    """
    ratio = occupancy / max(max_capacity, 1)
    if ratio <= 0.3:
        return -0.5 * (1.0 - ratio / 0.3)
    elif ratio <= 0.75:
        return 0.0
    else:
        return min(1.0, (ratio - 0.75) / 0.25)


# ---------------------------------------------------------------------------
# Frame → posture feature vector
# ---------------------------------------------------------------------------

def frame_to_posture_features(frame: Dict[str, Any]) -> np.ndarray:
    """
    Transform a raw frame dict into a posture classifier feature vector.

    Output: [shoulder_ear_angle, fhd, symmetry, occupancy_ratio]  shape=(4,)
    """
    pv  = frame.get("posture_vector", {})
    occ = frame.get("occupancy", 0)
    cap = frame.get("max_capacity", 10)
    return np.array([
        float(pv.get("shoulder_ear_angle_deg",             0.0)),
        float(pv.get("forward_head_distance_normalized",   0.0)),
        float(pv.get("symmetry_score",                     1.0)),
        float(occ) / max(cap, 1),
    ], dtype=np.float32)


# ---------------------------------------------------------------------------
# Frame → engagement feature vector
# ---------------------------------------------------------------------------

def frame_to_engagement_features(
    frame: Dict[str, Any],
    posture_label: int,
    timestamp: Optional[datetime] = None,
) -> np.ndarray:
    """
    Transform frame dict into engagement predictor feature vector.

    Output: [posture_label, occupancy_ratio, hour_sin, hour_cos, symmetry] shape=(5,)
    """
    pv   = frame.get("posture_vector", {})
    occ  = frame.get("occupancy", 0)
    cap  = frame.get("max_capacity", 10)
    now  = timestamp or datetime.utcnow()
    h_sin, h_cos = encode_hour(now.hour)

    return np.array([
        float(posture_label),
        float(occ) / max(cap, 1),
        h_sin,
        h_cos,
        float(pv.get("symmetry_score", 1.0)),
    ], dtype=np.float32)


# ---------------------------------------------------------------------------
# Frame → occupancy forecast feature vector
# ---------------------------------------------------------------------------

def frame_to_occupancy_features(
    prev_occupancy: int,
    timestamp: Optional[datetime] = None,
) -> np.ndarray:
    """
    Feature vector for occupancy forecasting.

    Output: [hour_sin, hour_cos, dow_sin, dow_cos, prev_occupancy] shape=(5,)
    """
    now          = timestamp or datetime.utcnow()
    h_sin, h_cos = encode_hour(now.hour)
    d_sin, d_cos = encode_day_of_week(now.weekday())
    return np.array(
        [h_sin, h_cos, d_sin, d_cos, float(prev_occupancy)],
        dtype=np.float32,
    )


# ---------------------------------------------------------------------------
# Batch transformation
# ---------------------------------------------------------------------------

def build_posture_feature_matrix(records: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert a list of frame records into (X, y) arrays for posture classification.
    Skips records with unknown posture states.
    """
    label_map = {"Good": 0, "Slouched": 1, "Absent": 2}
    X, y = [], []
    for r in records:
        state = r.get("posture_state", "")
        if state not in label_map:
            continue
        pv  = r.get("posture_vector", {})
        occ = r.get("occupancy", 0)
        cap = r.get("max_capacity", 10)
        X.append([
            float(pv.get("shoulder_ear_angle_deg",           0.0)),
            float(pv.get("forward_head_distance_normalized", 0.0)),
            float(pv.get("symmetry_score",                   1.0)),
            float(occ) / max(cap, 1),
        ])
        y.append(label_map[state])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)


def build_engagement_feature_matrix(
    records: List[Dict[str, Any]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert frame records into (X, y) arrays for engagement regression."""
    label_map = {"Good": 0, "Slouched": 1, "Absent": 2, "Unknown": 2}
    X, y = [], []
    for r in records:
        eng = r.get("engagement_score")
        if eng is None:
            continue
        ts    = r.get("captured_at")
        hour  = datetime.fromisoformat(str(ts)).hour if ts else 12
        h_sin, h_cos = encode_hour(hour)
        pv    = r.get("posture_vector", {})
        occ   = r.get("occupancy", 0)
        cap   = r.get("max_capacity", 10)
        X.append([
            float(label_map.get(r.get("posture_state", "Unknown"), 2)),
            float(occ) / max(cap, 1),
            h_sin,
            h_cos,
            float(pv.get("symmetry_score", 1.0)),
        ])
        y.append(float(eng))
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)
