"""
backend/ml/models/engagement_model.py
=======================================
Engagement score predictor wrapper.
Uses a Gradient Boosting Regressor trained on posture + occupancy + time features.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np

from backend.ml.pipeline.trainer import load_model
from backend.ml.pipeline.feature_engineering import frame_to_engagement_features


class EngagementPredictor:
    """
    Inference wrapper for the engagement prediction model.

    Usage:
        predictor = EngagementPredictor()
        score = predictor.predict(frame_dict, posture_label=0)
    """

    # Fallback EMA state (used when model unavailable)
    _ema_state: float = 72.0
    _ema_alpha: float = 0.15

    def __init__(self) -> None:
        self._model: Optional[Any] = None

    def _load(self) -> bool:
        if self._model is None:
            self._model = load_model("engagement_predictor")
        return self._model is not None

    def predict(
        self,
        frame: Dict[str, Any],
        posture_label: int,
        timestamp: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """
        Predict engagement score from frame context.
        Returns predicted score and source ('model' or 'heuristic').
        """
        if self._load():
            try:
                features = frame_to_engagement_features(
                    frame, posture_label, timestamp
                ).reshape(1, -1)
                score = float(self._model.predict(features)[0])
                score = round(float(np.clip(score, 0.0, 100.0)), 2)

                # Update EMA with model output
                EngagementPredictor._ema_state = (
                    self._ema_alpha * score + (1 - self._ema_alpha) * EngagementPredictor._ema_state
                )

                return {
                    "engagement_score": score,
                    "ema_score":        round(EngagementPredictor._ema_state, 2),
                    "source":           "model",
                }
            except Exception:
                pass

        # Heuristic fallback
        posture_bonus = {0: 12.0, 1: -8.0, 2: -20.0}.get(posture_label, 0.0)
        occ           = frame.get("occupancy", 0)
        cap           = frame.get("max_capacity", 10)
        ratio         = occ / max(cap, 1)
        pressure      = 8.0 if 0.3 <= ratio <= 0.9 else -5.0
        target        = 70.0 + posture_bonus + pressure

        EngagementPredictor._ema_state = (
            self._ema_alpha * target + (1 - self._ema_alpha) * EngagementPredictor._ema_state
        )

        return {
            "engagement_score": round(float(np.clip(EngagementPredictor._ema_state, 0, 100)), 2),
            "ema_score":        round(EngagementPredictor._ema_state, 2),
            "source":           "heuristic",
        }

    def batch_predict(
        self,
        frames: List[Dict[str, Any]],
        posture_labels: List[int],
    ) -> List[Dict[str, Any]]:
        return [
            self.predict(f, pl)
            for f, pl in zip(frames, posture_labels)
        ]


_predictor: Optional[EngagementPredictor] = None


def get_predictor() -> EngagementPredictor:
    global _predictor
    if _predictor is None:
        _predictor = EngagementPredictor()
    return _predictor
