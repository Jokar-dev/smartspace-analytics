"""
backend/tests/test_ml.py
=========================
Unit tests for the ML pipeline:
  - feature_engineering
  - dataset_collector
  - evaluator
  - validator
  - trainer (lightweight smoke)
  - model wrappers (posture, engagement, occupancy, anomaly)

Run with:
    pytest backend/tests/test_ml.py -v
"""

from __future__ import annotations

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Feature engineering tests
# ---------------------------------------------------------------------------

class TestFeatureEngineering:
    from backend.ml.pipeline.feature_engineering import (
        compute_posture_score,
        encode_hour,
        encode_day_of_week,
        occupancy_pressure,
        frame_to_posture_features,
        frame_to_engagement_features,
        frame_to_occupancy_features,
    )

    def test_posture_score_perfect_posture(self):
        from backend.ml.pipeline.feature_engineering import compute_posture_score
        score = compute_posture_score(5.0, 0.08, 0.95)
        assert 70.0 <= score <= 100.0

    def test_posture_score_severe_slouch(self):
        from backend.ml.pipeline.feature_engineering import compute_posture_score
        score = compute_posture_score(35.0, 0.65, 0.50)
        assert score < 40.0

    def test_posture_score_bounded(self):
        from backend.ml.pipeline.feature_engineering import compute_posture_score
        for angle in [0, 5, 10, 20, 45, 90]:
            score = compute_posture_score(float(angle), 0.5, 0.8)
            assert 0.0 <= score <= 100.0

    def test_encode_hour_full_cycle(self):
        from backend.ml.pipeline.feature_engineering import encode_hour
        for h in range(24):
            sin_v, cos_v = encode_hour(h)
            assert -1.0 <= sin_v <= 1.0
            assert -1.0 <= cos_v <= 1.0
        # Noon and midnight should be different
        assert encode_hour(0) != encode_hour(12)

    def test_encode_hour_periodicity(self):
        from backend.ml.pipeline.feature_engineering import encode_hour
        # Hour 0 and hour 24 should produce the same encoding
        import math
        s0, c0 = encode_hour(0)
        s24_sin = math.sin(2 * math.pi * 24 / 24)
        assert abs(s0 - s24_sin) < 1e-9

    def test_encode_day_of_week_bounds(self):
        from backend.ml.pipeline.feature_engineering import encode_day_of_week
        for d in range(7):
            s, c = encode_day_of_week(d)
            assert -1.0 <= s <= 1.0
            assert -1.0 <= c <= 1.0

    def test_occupancy_pressure_overcrowded(self):
        from backend.ml.pipeline.feature_engineering import occupancy_pressure
        p = occupancy_pressure(12, 10)
        assert p > 0.0

    def test_occupancy_pressure_empty(self):
        from backend.ml.pipeline.feature_engineering import occupancy_pressure
        p = occupancy_pressure(0, 10)
        assert p < 0.0

    def test_occupancy_pressure_optimal(self):
        from backend.ml.pipeline.feature_engineering import occupancy_pressure
        p = occupancy_pressure(7, 10)
        assert p == 0.0

    def test_occupancy_pressure_bounded(self):
        from backend.ml.pipeline.feature_engineering import occupancy_pressure
        for occ in [0, 2, 5, 8, 10, 15, 20]:
            p = occupancy_pressure(occ, 10)
            assert -1.0 <= p <= 1.0

    def test_frame_to_posture_features_shape(self):
        from backend.ml.pipeline.feature_engineering import frame_to_posture_features
        frame = {
            "occupancy": 5, "max_capacity": 10,
            "posture_vector": {
                "shoulder_ear_angle_deg": 8.0,
                "forward_head_distance_normalized": 0.12,
                "symmetry_score": 0.92,
            },
        }
        features = frame_to_posture_features(frame)
        assert features.shape == (4,)
        assert features.dtype == np.float32

    def test_frame_to_posture_features_values(self):
        from backend.ml.pipeline.feature_engineering import frame_to_posture_features
        frame = {
            "occupancy": 6, "max_capacity": 10,
            "posture_vector": {
                "shoulder_ear_angle_deg": 10.0,
                "forward_head_distance_normalized": 0.20,
                "symmetry_score": 0.85,
            },
        }
        f = frame_to_posture_features(frame)
        assert f[0] == 10.0   # angle
        assert f[1] == 0.20   # fhd
        assert f[2] == 0.85   # symmetry
        assert abs(f[3] - 0.6) < 1e-5  # occupancy ratio 6/10

    def test_frame_to_engagement_features_shape(self):
        from backend.ml.pipeline.feature_engineering import frame_to_engagement_features
        frame = {"occupancy": 5, "max_capacity": 10, "posture_vector": {"symmetry_score": 0.9}}
        features = frame_to_engagement_features(frame, posture_label=0)
        assert features.shape == (5,)

    def test_frame_to_occupancy_features_shape(self):
        from backend.ml.pipeline.feature_engineering import frame_to_occupancy_features
        features = frame_to_occupancy_features(prev_occupancy=5)
        assert features.shape == (5,)

    def test_build_posture_feature_matrix(self):
        from backend.ml.pipeline.feature_engineering import build_posture_feature_matrix
        records = [
            {"posture_state": "Good",     "posture_vector": {"shoulder_ear_angle_deg": 5, "forward_head_distance_normalized": 0.1, "symmetry_score": 0.9}, "occupancy": 3, "max_capacity": 10},
            {"posture_state": "Slouched", "posture_vector": {"shoulder_ear_angle_deg": 18, "forward_head_distance_normalized": 0.35, "symmetry_score": 0.7}, "occupancy": 5, "max_capacity": 10},
            {"posture_state": "Unknown",  "posture_vector": {}, "occupancy": 1, "max_capacity": 10},  # skipped
        ]
        X, y = build_posture_feature_matrix(records)
        assert X.shape == (2, 4)
        assert y.shape == (2,)
        assert y[0] == 0  # Good
        assert y[1] == 1  # Slouched


# ---------------------------------------------------------------------------
# Dataset collector tests
# ---------------------------------------------------------------------------

class TestDatasetCollector:
    def test_collect_posture_dataset(self):
        from backend.ml.pipeline.dataset_collector import collect_posture_dataset
        records = [
            {"posture_state": "Good",    "shoulder_ear_angle": 5.0,  "forward_head_dist": 0.1,  "symmetry_score": 0.9,  "occupancy": 4, "max_capacity": 10},
            {"posture_state": "Slouched","shoulder_ear_angle": 18.0, "forward_head_dist": 0.35, "symmetry_score": 0.7,  "occupancy": 6, "max_capacity": 10},
            {"posture_state": "Absent",  "shoulder_ear_angle": 35.0, "forward_head_dist": 0.6,  "symmetry_score": 0.5,  "occupancy": 2, "max_capacity": 10},
        ]
        df = collect_posture_dataset(records)
        assert len(df) == 3
        assert "posture_label" in df.columns
        assert set(df["posture_label"].unique()) == {0, 1, 2}

    def test_collect_posture_dataset_skips_unknown(self):
        from backend.ml.pipeline.dataset_collector import collect_posture_dataset
        records = [
            {"posture_state": "Good",    "shoulder_ear_angle": 5.0, "forward_head_dist": 0.1, "symmetry_score": 0.9, "occupancy": 4, "max_capacity": 10},
            {"posture_state": "Invalid", "shoulder_ear_angle": 0.0, "forward_head_dist": 0.0, "symmetry_score": 0.0, "occupancy": 0, "max_capacity": 10},
        ]
        df = collect_posture_dataset(records)
        assert len(df) == 1  # Only "Good" included

    def test_train_val_split_sizes(self):
        from backend.ml.pipeline.dataset_collector import train_val_split
        import pandas as pd
        df = pd.DataFrame({"x": range(100), "y": range(100)})
        train_df, val_df = train_val_split(df, val_fraction=0.2)
        assert len(train_df) == 80
        assert len(val_df) == 20

    def test_train_val_split_no_overlap(self):
        from backend.ml.pipeline.dataset_collector import train_val_split
        import pandas as pd
        df = pd.DataFrame({"idx": range(50)})
        train_df, val_df = train_val_split(df, val_fraction=0.2, shuffle=False)
        train_indices = set(train_df["idx"])
        val_indices   = set(val_df["idx"])
        assert train_indices.isdisjoint(val_indices)

    def test_encode_decode_posture_label(self):
        from backend.ml.pipeline.dataset_collector import (
            encode_posture_label, decode_posture_label,
        )
        for state, label in [("Good", 0), ("Slouched", 1), ("Absent", 2)]:
            assert encode_posture_label(state)  == label
            assert decode_posture_label(label)  == state

    def test_dataset_stats(self):
        from backend.ml.pipeline.dataset_collector import dataset_stats
        import pandas as pd
        df = pd.DataFrame({"feature_a": [1, 2, 3, 4], "label": [0, 0, 1, 2]})
        stats = dataset_stats(df, "label")
        assert stats["total_samples"] == 4
        assert "class_distribution" in stats
        assert stats["missing_values"] == 0


# ---------------------------------------------------------------------------
# Evaluator tests
# ---------------------------------------------------------------------------

class TestEvaluator:
    def test_classification_metrics_perfect(self):
        from backend.ml.pipeline.evaluator import classification_metrics
        y_true = np.array([0, 1, 2, 0, 1, 2])
        y_pred = np.array([0, 1, 2, 0, 1, 2])
        m = classification_metrics(y_true, y_pred)
        assert m["accuracy"] == 1.0
        assert abs(m["f1_macro"] - 1.0) < 1e-6

    def test_classification_metrics_wrong(self):
        from backend.ml.pipeline.evaluator import classification_metrics
        y_true = np.array([0, 0, 0, 0])
        y_pred = np.array([1, 1, 1, 1])
        m = classification_metrics(y_true, y_pred)
        assert m["accuracy"] == 0.0

    def test_classification_metrics_keys(self):
        from backend.ml.pipeline.evaluator import classification_metrics
        y_true = np.array([0, 1, 0, 1, 2, 2])
        y_pred = np.array([0, 1, 1, 0, 2, 1])
        m = classification_metrics(y_true, y_pred)
        for key in ("accuracy", "f1_macro", "f1_weighted", "confusion_matrix", "n_samples"):
            assert key in m

    def test_regression_metrics_perfect(self):
        from backend.ml.pipeline.evaluator import regression_metrics
        y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        m = regression_metrics(y, y)
        assert m["mae"] == 0.0
        assert m["rmse"] == 0.0
        assert abs(m["r2"] - 1.0) < 1e-6

    def test_regression_metrics_keys(self):
        from backend.ml.pipeline.evaluator import regression_metrics
        y_true = np.array([10.0, 20.0, 30.0])
        y_pred = np.array([12.0, 18.0, 33.0])
        m = regression_metrics(y_true, y_pred)
        for key in ("mae", "mse", "rmse", "r2", "n_samples"):
            assert key in m

    def test_regression_metrics_mae_value(self):
        from backend.ml.pipeline.evaluator import regression_metrics
        y_true = np.array([0.0, 10.0, 20.0])
        y_pred = np.array([2.0, 12.0, 22.0])
        m = regression_metrics(y_true, y_pred)
        assert abs(m["mae"] - 2.0) < 1e-6

    def test_anomaly_metrics_keys(self):
        from backend.ml.pipeline.evaluator import anomaly_metrics
        scores = np.random.randn(100)
        m = anomaly_metrics(scores)
        for key in ("contamination_ratio", "score_mean", "score_std", "n_samples"):
            assert key in m

    def test_anomaly_metrics_contamination_bounds(self):
        from backend.ml.pipeline.evaluator import anomaly_metrics
        scores = np.array([-1.0] * 5 + [1.0] * 15)
        m = anomaly_metrics(scores)
        assert abs(m["contamination_ratio"] - 0.25) < 1e-6


# ---------------------------------------------------------------------------
# Validator tests
# ---------------------------------------------------------------------------

class TestValidator:
    def test_threshold_validation_passes(self):
        from backend.ml.pipeline.validator import validate_against_thresholds
        result = validate_against_thresholds(
            "posture_classifier",
            {"accuracy": 0.90, "f1_macro": 0.88},
        )
        assert result["passed"] is True
        assert all(c["passed"] for c in result["checks"])

    def test_threshold_validation_fails_accuracy(self):
        from backend.ml.pipeline.validator import validate_against_thresholds
        result = validate_against_thresholds(
            "posture_classifier",
            {"accuracy": 0.70, "f1_macro": 0.88},
        )
        assert result["passed"] is False
        acc_check = next(c for c in result["checks"] if c["metric"] == "accuracy")
        assert acc_check["passed"] is False

    def test_threshold_validation_missing_metric(self):
        from backend.ml.pipeline.validator import validate_against_thresholds
        result = validate_against_thresholds(
            "engagement_predictor",
            {"r2": 0.70},  # mae missing
        )
        # mae missing means check fails
        mae_check = next((c for c in result["checks"] if c["metric"] == "mae"), None)
        assert mae_check is not None
        assert mae_check["passed"] is False

    def test_regression_lower_is_better(self):
        from backend.ml.pipeline.validator import validate_against_thresholds
        # MAE threshold is max-value, so 1.0 < 2.5 should pass
        result = validate_against_thresholds(
            "engagement_predictor",
            {"r2": 0.70, "mae": 1.0},
        )
        mae_check = next(c for c in result["checks"] if c["metric"] == "mae")
        assert mae_check["passed"] is True

    def test_drift_detection_no_drift(self):
        from backend.ml.pipeline.validator import detect_distribution_shift
        rng = np.random.default_rng(42)
        reference = rng.normal(0, 1, (200, 3))
        current   = rng.normal(0, 1, (100, 3))
        result = detect_distribution_shift(reference, current, threshold=0.5)
        assert result["drift_detected"] is False

    def test_drift_detection_detects_shift(self):
        from backend.ml.pipeline.validator import detect_distribution_shift
        reference = np.ones((200, 1)) * 0.0
        current   = np.ones((100, 1)) * 5.0   # strong shift
        result = detect_distribution_shift(reference, current, threshold=0.1)
        assert result["drift_detected"] is True

    def test_drift_result_structure(self):
        from backend.ml.pipeline.validator import detect_distribution_shift
        ref = np.random.randn(50, 2)
        cur = np.random.randn(30, 2)
        result = detect_distribution_shift(ref, cur)
        assert "drift_detected" in result
        assert "feature_results" in result
        assert len(result["feature_results"]) == 2


# ---------------------------------------------------------------------------
# Trainer smoke tests (lightweight — uses synthetic data)
# ---------------------------------------------------------------------------

class TestTrainer:
    def test_posture_classifier_trains(self):
        from backend.ml.pipeline.trainer import _train_posture_classifier
        pipeline, metrics = _train_posture_classifier({"n_estimators": 10, "max_depth": 3})
        assert "accuracy" in metrics
        assert metrics["accuracy"] > 0.5
        assert hasattr(pipeline, "predict")

    def test_engagement_predictor_trains(self):
        from backend.ml.pipeline.trainer import _train_engagement_predictor
        pipeline, metrics = _train_engagement_predictor({"n_estimators": 10, "learning_rate": 0.1, "max_depth": 3})
        assert "mae" in metrics
        assert "r2" in metrics
        assert hasattr(pipeline, "predict")

    def test_occupancy_forecaster_trains(self):
        from backend.ml.pipeline.trainer import _train_occupancy_forecaster
        pipeline, metrics = _train_occupancy_forecaster({"alpha": 1.0})
        assert "mae" in metrics
        assert hasattr(pipeline, "predict")

    def test_anomaly_detector_trains(self):
        from backend.ml.pipeline.trainer import _train_anomaly_detector
        pipeline, metrics = _train_anomaly_detector({"contamination": 0.05, "n_estimators": 10})
        assert "train_samples" in metrics
        assert hasattr(pipeline, "predict")

    def test_all_trainers_produce_sklearn_pipeline(self):
        from backend.ml.pipeline.trainer import _TRAINER_MAP
        from sklearn.pipeline import Pipeline
        for model_type, fn in _TRAINER_MAP.items():
            pipeline, _ = fn({"n_estimators": 5})
            assert isinstance(pipeline, Pipeline), f"{model_type} did not return a sklearn Pipeline"

    def test_posture_classifier_predict_shape(self):
        from backend.ml.pipeline.trainer import _train_posture_classifier
        pipeline, _ = _train_posture_classifier({"n_estimators": 10})
        X_test = np.array([[5.0, 0.1, 0.9, 0.5], [20.0, 0.4, 0.7, 0.8]], dtype=np.float32)
        preds = pipeline.predict(X_test)
        assert preds.shape == (2,)
        assert all(p in (0, 1, 2) for p in preds)

    def test_engagement_predictor_predict_bounds(self):
        from backend.ml.pipeline.trainer import _train_engagement_predictor
        pipeline, _ = _train_engagement_predictor({"n_estimators": 10, "learning_rate": 0.1, "max_depth": 3})
        import numpy as np
        X_test = np.array([[0, 0.5, 0.0, 1.0, 0.9], [2, 1.2, 0.0, -1.0, 0.5]], dtype=np.float32)
        preds = pipeline.predict(X_test)
        assert preds.shape == (2,)


# ---------------------------------------------------------------------------
# Model wrapper tests
# ---------------------------------------------------------------------------

class TestPostureClassifierWrapper:
    def test_predict_returns_required_keys(self):
        from backend.ml.models.posture_model import PostureClassifier
        clf = PostureClassifier()
        frame = {
            "occupancy": 5, "max_capacity": 10,
            "posture_vector": {"shoulder_ear_angle_deg": 6.0, "forward_head_distance_normalized": 0.1, "symmetry_score": 0.92},
        }
        result = clf.predict(frame)
        for key in ("posture_state", "posture_label", "quality_score", "model_used"):
            assert key in result

    def test_predict_valid_state(self):
        from backend.ml.models.posture_model import PostureClassifier
        clf = PostureClassifier()
        frame = {
            "occupancy": 3, "max_capacity": 10,
            "posture_vector": {"shoulder_ear_angle_deg": 5.0, "forward_head_distance_normalized": 0.08, "symmetry_score": 0.95},
        }
        result = clf.predict(frame)
        assert result["posture_state"] in ("Good", "Slouched", "Absent")
        assert result["posture_label"] in (0, 1, 2)

    def test_quality_score_bounded(self):
        from backend.ml.models.posture_model import PostureClassifier
        clf = PostureClassifier()
        for angle, fhd in [(5, 0.08), (18, 0.35), (40, 0.7)]:
            frame = {
                "occupancy": 5, "max_capacity": 10,
                "posture_vector": {"shoulder_ear_angle_deg": angle, "forward_head_distance_normalized": fhd, "symmetry_score": 0.8},
            }
            result = clf.predict(frame)
            assert 0.0 <= result["quality_score"] <= 100.0

    def test_batch_predict_length(self):
        from backend.ml.models.posture_model import PostureClassifier
        clf = PostureClassifier()
        frames = [
            {"occupancy": i, "max_capacity": 10, "posture_vector": {"shoulder_ear_angle_deg": float(i * 3), "forward_head_distance_normalized": 0.1, "symmetry_score": 0.9}}
            for i in range(5)
        ]
        results = clf.batch_predict(frames)
        assert len(results) == 5


class TestEngagementPredictorWrapper:
    def test_predict_returns_score(self):
        from backend.ml.models.engagement_model import EngagementPredictor
        pred = EngagementPredictor()
        frame = {"occupancy": 5, "max_capacity": 10, "posture_vector": {"symmetry_score": 0.9}}
        result = pred.predict(frame, posture_label=0)
        assert "engagement_score" in result
        assert "source" in result
        assert 0.0 <= result["engagement_score"] <= 100.0

    def test_predict_heuristic_fallback(self):
        from backend.ml.models.engagement_model import EngagementPredictor
        pred = EngagementPredictor()
        pred._model = None  # Force heuristic path
        frame = {"occupancy": 5, "max_capacity": 10, "posture_vector": {"symmetry_score": 0.9}}
        result = pred.predict(frame, posture_label=0)
        assert result["source"] == "heuristic"
        assert 0.0 <= result["engagement_score"] <= 100.0


class TestOccupancyForecasterWrapper:
    def test_predict_returns_forecast(self):
        from backend.ml.models.occupancy_model import OccupancyForecaster
        forecaster = OccupancyForecaster()
        result = forecaster.predict(current_occupancy=6)
        assert "predicted_occupancy" in result
        assert "horizon_minutes" in result
        assert result["predicted_occupancy"] >= 0

    def test_forecast_series_length(self):
        from backend.ml.models.occupancy_model import OccupancyForecaster
        forecaster = OccupancyForecaster()
        series = forecaster.forecast_series(current_occupancy=5, steps=4)
        assert len(series) == 4

    def test_confidence_interval_order(self):
        from backend.ml.models.occupancy_model import OccupancyForecaster
        forecaster = OccupancyForecaster()
        result = forecaster.predict(current_occupancy=7)
        assert result["confidence_interval_low"] <= result["predicted_occupancy"]
        assert result["predicted_occupancy"] <= result["confidence_interval_high"]


class TestAnomalyDetectorWrapper:
    def test_predict_returns_required_keys(self):
        from backend.ml.models.anomaly_model import AnomalyDetector
        detector = AnomalyDetector()
        frame = {"occupancy": 5, "inference_latency_ms": 22.0, "engagement_score": 72.0}
        result = detector.predict(frame)
        for key in ("is_anomaly", "anomaly_score", "severity", "source"):
            assert key in result

    def test_predict_normal_frame(self):
        from backend.ml.models.anomaly_model import AnomalyDetector
        detector = AnomalyDetector()
        # Seed window with normal values
        for _ in range(15):
            detector.predict({"occupancy": 5, "inference_latency_ms": 22.0, "engagement_score": 72.0})
        result = detector.predict({"occupancy": 5, "inference_latency_ms": 23.0, "engagement_score": 70.0})
        assert result["severity"] in ("normal", "mild", "moderate", "severe")

    def test_severity_values(self):
        from backend.ml.models.anomaly_model import AnomalyDetector
        detector = AnomalyDetector()
        frame = {"occupancy": 3, "inference_latency_ms": 20.0, "engagement_score": 68.0}
        result = detector.predict(frame)
        assert result["severity"] in ("normal", "mild", "moderate", "severe")

    def test_batch_predict_length(self):
        from backend.ml.models.anomaly_model import AnomalyDetector
        detector = AnomalyDetector()
        frames = [{"occupancy": i, "inference_latency_ms": 22.0, "engagement_score": 70.0} for i in range(5)]
        results = detector.batch_predict(frames)
        assert len(results) == 5
