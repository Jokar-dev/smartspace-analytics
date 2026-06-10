"""
backend/ml/models/anomaly_model.py
====================================
Anomaly detection model wrapper using Isolation Forest.
Detects abnormal patterns in occupancy, latency, and engagement.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from backend.ml.pipeline.trainer import load_model


class AnomalyDetector:
    """
    Inference wrapper for the Isolation Forest anomaly detector.

    Detects anomalies in the joint feature space of:
    [occupancy, inference_latency_ms, engagement_score]

    Anomaly score < 0 indicates an anomaly.

    Usage:
        detector = AnomalyDetector()
        result = detector.predict(frame_dict)
    """

    def __init__(self) -> None:
        self._model: Optional[Any] = None
        # Rolling window for online anomaly detection (fallback)
        self._window: List[float] = []
        self._window_size: int    = 30

    def _load(self) -> bool:
        if self._model is None:
            self._model = load_model("anomaly_detector")
        return self._model is not None

    def _frame_to_features(self, frame: Dict[str, Any]) -> np.ndarray:
        occ     = float(frame.get("occupancy",             0))
        latency = float(frame.get("inference_latency_ms",  20.0))
        engage  = float(frame.get("engagement_score",      70.0))
        return np.array([[occ, latency, engage]], dtype=np.float32)

    def predict(self, frame: Dict[str, Any]) -> Dict[str, Any]:
        """
        Predict whether the current frame represents an anomalous system state.
        Returns is_anomaly flag, anomaly score, and severity.
        """
        features = self._frame_to_features(frame)
        engage   = float(frame.get("engagement_score", 70.0))

        # Update rolling window for fallback
        self._window.append(engage)
        if len(self._window) > self._window_size:
            self._window.pop(0)

        if self._load():
            try:
                prediction    = int(self._model.predict(features)[0])
                score         = float(self._model.decision_function(features)[0])
                is_anomaly    = prediction == -1

                # Severity based on score magnitude
                if not is_anomaly:
                    severity = "normal"
                elif score > -0.1:
                    severity = "mild"
                elif score > -0.3:
                    severity = "moderate"
                else:
                    severity = "severe"

                return {
                    "is_anomaly":    is_anomaly,
                    "anomaly_score": round(score, 4),
                    "severity":      severity,
                    "source":        "isolation_forest",
                    "features_used": ["occupancy", "inference_latency_ms", "engagement_score"],
                }
            except Exception:
                pass

        # Statistical fallback — z-score on engagement window
        if len(self._window) < 10:
            return {
                "is_anomaly":    False,
                "anomaly_score": 0.0,
                "severity":      "normal",
                "source":        "insufficient_data",
                "features_used": ["engagement_score"],
            }

        mean  = np.mean(self._window)
        std   = np.std(self._window) + 1e-6
        z     = abs((engage - mean) / std)
        is_anomaly = bool(z > 3.0)

        return {
            "is_anomaly":    is_anomaly,
            "anomaly_score": round(float(-z / 5.0), 4),  # Normalise to Isolation Forest scale
            "severity":      "moderate" if is_anomaly else "normal",
            "source":        "zscore_fallback",
            "features_used": ["engagement_score"],
        }

    def batch_predict(self, frames: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return [self.predict(f) for f in frames]


_detector: Optional[AnomalyDetector] = None


def get_detector() -> AnomalyDetector:
    global _detector
    if _detector is None:
        _detector = AnomalyDetector()
    return _detector
