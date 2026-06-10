"""
backend/ml/models/posture_model.py
===================================
Posture quality classifier wrapper.
Wraps the scikit-learn pipeline trained in trainer.py with a clean
inference API, providing both class prediction and confidence scores.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from backend.ml.pipeline.trainer import load_model
from backend.ml.pipeline.feature_engineering import (
    compute_posture_score,
    frame_to_posture_features,
)

POSTURE_LABELS = {0: "Good", 1: "Slouched", 2: "Absent"}


class PostureClassifier:
    """
    Inference wrapper for the posture classification model.

    Usage:
        clf = PostureClassifier()
        result = clf.predict(frame_dict)
    """

    def __init__(self) -> None:
        self._model: Optional[Any] = None

    def _load(self) -> bool:
        if self._model is None:
            self._model = load_model("posture_classifier")
        return self._model is not None

    def predict(self, frame: Dict[str, Any]) -> Dict[str, Any]:
        """
        Predict posture state from a frame dict.
        Returns posture_state, confidence scores, and quality score.
        Falls back to rule-based classification if model unavailable.
        """
        pv    = frame.get("posture_vector", {})
        angle = float(pv.get("shoulder_ear_angle_deg",           0.0))
        fhd   = float(pv.get("forward_head_distance_normalized", 0.0))
        sym   = float(pv.get("symmetry_score",                   1.0))

        quality_score = compute_posture_score(angle, fhd, sym)

        if self._load():
            try:
                features = frame_to_posture_features(frame).reshape(1, -1)
                label    = int(self._model.predict(features)[0])
                if hasattr(self._model, "predict_proba"):
                    probs = self._model.predict_proba(features)[0].tolist()
                else:
                    probs = [0.0, 0.0, 0.0]
                    probs[label] = 1.0

                return {
                    "posture_state":   POSTURE_LABELS[label],
                    "posture_label":   label,
                    "quality_score":   quality_score,
                    "confidence":      round(float(max(probs)), 3),
                    "class_probs":     {POSTURE_LABELS[i]: round(p, 3) for i, p in enumerate(probs)},
                    "model_used":      "posture_classifier",
                }
            except Exception:
                pass

        # Rule-based fallback
        if angle < 10.0 and fhd < 0.15:
            state = "Good"
        elif angle < 22.0 or fhd < 0.30:
            state = "Slouched"
        else:
            state = "Absent"

        return {
            "posture_state":   state,
            "posture_label":   {"Good": 0, "Slouched": 1, "Absent": 2}[state],
            "quality_score":   quality_score,
            "confidence":      None,
            "class_probs":     None,
            "model_used":      "rule_based",
        }

    def batch_predict(self, frames: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return [self.predict(f) for f in frames]


# Module-level singleton
_classifier: Optional[PostureClassifier] = None


def get_classifier() -> PostureClassifier:
    global _classifier
    if _classifier is None:
        _classifier = PostureClassifier()
    return _classifier
