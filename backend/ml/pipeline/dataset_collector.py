"""
backend/ml/pipeline/dataset_collector.py
=========================================
Dataset collection and storage utilities for the SmartSpace ML pipeline.

Responsibilities:
- Collect labeled samples from live frame records or CSV imports
- Persist raw datasets to disk as Parquet files for reproducibility
- Manage dataset versioning and metadata
- Provide train/validation split utilities
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

DATASETS_DIR = Path("./ml_pipeline/datasets")
DATASETS_DIR.mkdir(parents=True, exist_ok=True)

DATASET_REGISTRY = DATASETS_DIR / "registry.json"


# ---------------------------------------------------------------------------
# Registry helpers
# ---------------------------------------------------------------------------

def _load_registry() -> List[Dict[str, Any]]:
    if not DATASET_REGISTRY.exists():
        return []
    with open(DATASET_REGISTRY) as f:
        return json.load(f)


def _save_registry(registry: List[Dict[str, Any]]) -> None:
    with open(DATASET_REGISTRY, "w") as f:
        json.dump(registry, f, indent=2)


def _register_dataset(entry: Dict[str, Any]) -> None:
    registry = _load_registry()
    registry.append(entry)
    _save_registry(registry)


# ---------------------------------------------------------------------------
# Dataset collection from frame records
# ---------------------------------------------------------------------------

def collect_posture_dataset(frame_records: List[Dict[str, Any]]) -> pd.DataFrame:
    """
    Build a posture classification dataset from persisted frame records.

    Feature columns:
        shoulder_ear_angle_deg, forward_head_dist, symmetry_score, occupancy_ratio

    Label column:
        posture_label  (0=Good, 1=Slouched, 2=Absent)
    """
    label_map = {"Good": 0, "Slouched": 1, "Absent": 2, "Unknown": 2}
    rows = []
    for r in frame_records:
        if r.get("posture_state") not in label_map:
            continue
        rows.append({
            "shoulder_ear_angle_deg":           r.get("shoulder_ear_angle", 0.0),
            "forward_head_distance_normalized": r.get("forward_head_dist", 0.0),
            "symmetry_score":                   r.get("symmetry_score", 1.0),
            "occupancy_ratio":                  (
                r.get("occupancy", 0) / max(r.get("max_capacity", 10), 1)
            ),
            "posture_label": label_map[r["posture_state"]],
        })
    return pd.DataFrame(rows)


def collect_engagement_dataset(frame_records: List[Dict[str, Any]]) -> pd.DataFrame:
    """
    Build an engagement prediction dataset.

    Feature columns:
        posture_label, occupancy_ratio, hour_sin, hour_cos, symmetry_score

    Label column:
        engagement_score  (float 0–100)
    """
    label_map = {"Good": 0, "Slouched": 1, "Absent": 2, "Unknown": 2}
    rows = []
    for r in frame_records:
        ts = r.get("captured_at")
        if isinstance(ts, str):
            ts = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        hour = ts.hour if ts else 12

        rows.append({
            "posture_label":    label_map.get(r.get("posture_state", "Unknown"), 2),
            "occupancy_ratio":  r.get("occupancy", 0) / max(r.get("max_capacity", 10), 1),
            "hour_sin":         np.sin(2 * np.pi * hour / 24),
            "hour_cos":         np.cos(2 * np.pi * hour / 24),
            "symmetry_score":   r.get("symmetry_score", 1.0),
            "engagement_score": r.get("engagement_score", 70.0),
        })
    return pd.DataFrame(rows)


def collect_occupancy_dataset(occupancy_records: List[Dict[str, Any]]) -> pd.DataFrame:
    """
    Build an occupancy forecasting dataset from OccupancyHistory records.

    Feature columns:
        hour_sin, hour_cos, dow_sin, dow_cos, prev_occupancy

    Label column:
        occupancy  (int)
    """
    rows = []
    records = sorted(occupancy_records, key=lambda r: r.get("recorded_at", ""))
    for i, r in enumerate(records):
        ts = r.get("recorded_at")
        if isinstance(ts, str):
            ts = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        hour = ts.hour if ts else 0
        dow  = ts.weekday() if ts else 0
        prev = records[i - 1]["occupancy"] if i > 0 else r["occupancy"]

        rows.append({
            "hour_sin":       np.sin(2 * np.pi * hour / 24),
            "hour_cos":       np.cos(2 * np.pi * hour / 24),
            "dow_sin":        np.sin(2 * np.pi * dow / 7),
            "dow_cos":        np.cos(2 * np.pi * dow / 7),
            "prev_occupancy": float(prev),
            "occupancy":      float(r["occupancy"]),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_dataset(df: pd.DataFrame, dataset_type: str, notes: str = "") -> str:
    """
    Save a DataFrame as a Parquet file and register it.
    Returns the dataset ID.
    """
    dataset_id   = str(uuid.uuid4())[:8]
    timestamp    = datetime.now(timezone.utc).isoformat()
    filename     = f"{dataset_type}_{dataset_id}.parquet"
    filepath     = DATASETS_DIR / filename

    df.to_parquet(filepath, index=False, compression="snappy")

    entry = {
        "id":           dataset_id,
        "type":         dataset_type,
        "filename":     filename,
        "rows":         len(df),
        "columns":      list(df.columns),
        "created_at":   timestamp,
        "notes":        notes,
    }
    _register_dataset(entry)
    return dataset_id


def load_dataset(dataset_type: str, latest: bool = True) -> Optional[pd.DataFrame]:
    """Load the most recent dataset of a given type."""
    registry = _load_registry()
    matching = [e for e in registry if e["type"] == dataset_type]
    if not matching:
        return None

    entry    = matching[-1] if latest else matching[0]
    filepath = DATASETS_DIR / entry["filename"]
    if not filepath.exists():
        return None
    return pd.read_parquet(filepath)


def list_datasets() -> List[Dict[str, Any]]:
    return _load_registry()


# ---------------------------------------------------------------------------
# Train / validation split
# ---------------------------------------------------------------------------

def train_val_split(
    df: pd.DataFrame,
    val_fraction: float = 0.2,
    shuffle: bool = True,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (train_df, val_df) split."""
    if shuffle:
        df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    split_idx = int(len(df) * (1 - val_fraction))
    return df.iloc[:split_idx].copy(), df.iloc[split_idx:].copy()


# ---------------------------------------------------------------------------
# Label management
# ---------------------------------------------------------------------------

POSTURE_LABELS   = {0: "Good", 1: "Slouched", 2: "Absent"}
POSTURE_LABEL_INV = {v: k for k, v in POSTURE_LABELS.items()}


def decode_posture_label(label: int) -> str:
    return POSTURE_LABELS.get(label, "Unknown")


def encode_posture_label(state: str) -> int:
    return POSTURE_LABEL_INV.get(state, 2)


def dataset_stats(df: pd.DataFrame, label_col: str) -> Dict[str, Any]:
    """Return basic dataset statistics for a classification dataset."""
    counts = df[label_col].value_counts().to_dict()
    total  = max(len(df), 1)
    return {
        "total_samples": total,
        "class_distribution": counts,
        "class_balance": {k: round(v / total, 3) for k, v in counts.items()},
        "features": [c for c in df.columns if c != label_col],
        "missing_values": int(df.isnull().sum().sum()),
    }
