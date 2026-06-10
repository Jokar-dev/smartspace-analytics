"""
backend/ml/models/occupancy_model.py
=====================================
Occupancy forecasting model wrapper.
Uses a Ridge Regression model trained on cyclical time features
and the previous occupancy value to forecast the next interval.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import numpy as np

from backend.ml.pipeline.trainer import load_model
from backend.ml.pipeline.feature_engineering import frame_to_occupancy_features


class OccupancyForecaster:
    """
    Inference wrapper for the occupancy forecasting model.

    Predicts the expected occupancy at the next monitoring interval
    based on time-of-day, day-of-week, and the current occupancy.

    Usage:
        forecaster = OccupancyForecaster()
        result = forecaster.predict(current_occupancy=5)
    """

    def __init__(self) -> None:
        self._model: Optional[Any] = None
        self._prev_occupancy: int  = 0

    def _load(self) -> bool:
        if self._model is None:
            self._model = load_model("occupancy_forecaster")
        return self._model is not None

    def predict(
        self,
        current_occupancy: int,
        timestamp: Optional[datetime] = None,
        horizon_minutes: int = 15,
    ) -> Dict[str, Any]:
        """
        Forecast occupancy at +horizon_minutes from now.

        Returns:
            predicted_occupancy: int
            confidence_interval: (low, high) — ±1 sigma estimate
            source: 'model' | 'heuristic'
        """
        now     = timestamp or datetime.utcnow()
        horizon = now + timedelta(minutes=horizon_minutes)

        if self._load():
            try:
                features = frame_to_occupancy_features(current_occupancy, horizon).reshape(1, -1)
                raw_pred = float(self._model.predict(features)[0])
                pred     = max(0, int(round(raw_pred)))

                # Simple confidence interval: ±2 persons (empirical estimate)
                low  = max(0, pred - 2)
                high = pred + 2

                self._prev_occupancy = current_occupancy
                return {
                    "predicted_occupancy":      pred,
                    "confidence_interval_low":  low,
                    "confidence_interval_high": high,
                    "horizon_minutes":          horizon_minutes,
                    "forecast_timestamp":       horizon.isoformat(),
                    "source":                   "model",
                }
            except Exception:
                pass

        # Heuristic fallback — assume gradual reversion to mean
        hour = horizon.hour
        if 9 <= hour <= 17 and horizon.weekday() < 5:
            base = 6
        else:
            base = 1

        pred = int(round(0.6 * current_occupancy + 0.4 * base))
        pred = max(0, pred)

        return {
            "predicted_occupancy":      pred,
            "confidence_interval_low":  max(0, pred - 3),
            "confidence_interval_high": pred + 3,
            "horizon_minutes":          horizon_minutes,
            "forecast_timestamp":       horizon.isoformat(),
            "source":                   "heuristic",
        }

    def forecast_series(
        self,
        current_occupancy: int,
        steps: int = 4,
        step_minutes: int = 15,
    ) -> List[Dict[str, Any]]:
        """
        Generate a multi-step forecast series.
        Returns list of predictions at each step interval.
        """
        results   = []
        occ       = current_occupancy
        timestamp = datetime.utcnow()

        for step in range(1, steps + 1):
            result    = self.predict(occ, timestamp, horizon_minutes=step * step_minutes)
            occ       = result["predicted_occupancy"]
            timestamp = datetime.utcnow() + timedelta(minutes=step * step_minutes)
            results.append(result)

        return results


_forecaster: Optional[OccupancyForecaster] = None


def get_forecaster() -> OccupancyForecaster:
    global _forecaster
    if _forecaster is None:
        _forecaster = OccupancyForecaster()
    return _forecaster
