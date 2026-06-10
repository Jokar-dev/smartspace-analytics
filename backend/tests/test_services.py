"""
backend/tests/test_services.py
================================
Unit tests for the inference service and alert engine.

Run with:
    pytest backend/tests/test_services.py -v
"""

from __future__ import annotations

import pytest
import numpy as np

from backend.services.inference import (
    simulate_frame,
    _compute_engagement,
)
from backend.services.alert_engine import (
    OvercapacityRule,
    PoorPostureRule,
    LowEngagementRule,
    HighLatencyRule,
    AnomalyOccupancyRule,
)
from backend.services.inference import POSTURE_TRANSITIONS


# ---------------------------------------------------------------------------
# Simulation engine tests
# ---------------------------------------------------------------------------

class TestSimulateFrame:
    def test_returns_required_keys(self):
        result = simulate_frame(max_capacity=10)
        required = {
            "occupancy", "posture_state", "posture_score", "posture_vector",
            "engagement_score", "inference_latency_ms", "fps",
            "memory_pct", "cpu_pct", "yolo_active", "mediapipe_active",
        }
        for key in required:
            assert key in result, f"Missing key: {key}"

    def test_occupancy_bounds(self):
        for _ in range(50):
            result = simulate_frame(max_capacity=10)
            assert result["occupancy"] >= 0
            assert result["occupancy"] <= 12  # allows slight overcap

    def test_posture_state_valid(self):
        valid_states = {"Good", "Slouched", "Absent"}
        for _ in range(30):
            result = simulate_frame(max_capacity=10)
            assert result["posture_state"] in valid_states

    def test_engagement_score_bounds(self):
        for _ in range(30):
            result = simulate_frame(max_capacity=10)
            assert 0.0 <= result["engagement_score"] <= 100.0

    def test_posture_score_bounds(self):
        for _ in range(30):
            result = simulate_frame(max_capacity=10)
            assert 0.0 <= result["posture_score"] <= 100.0

    def test_fps_positive(self):
        result = simulate_frame(max_capacity=10)
        assert result["fps"] > 0

    def test_latency_positive(self):
        result = simulate_frame(max_capacity=10)
        assert result["inference_latency_ms"] > 0

    def test_flags_off_in_simulation(self):
        result = simulate_frame(max_capacity=10)
        assert result["yolo_active"]      is False
        assert result["mediapipe_active"] is False

    def test_posture_vector_keys(self):
        result = simulate_frame(max_capacity=10)
        pv     = result["posture_vector"]
        assert "shoulder_ear_angle_deg" in pv
        assert "forward_head_distance_normalized" in pv
        assert "symmetry_score" in pv

    def test_posture_vector_bounds(self):
        for _ in range(20):
            result = simulate_frame(max_capacity=10)
            pv     = result["posture_vector"]
            assert pv["shoulder_ear_angle_deg"] >= 0
            assert 0.0 <= pv["forward_head_distance_normalized"] <= 1.0
            assert 0.0 <= pv["symmetry_score"] <= 1.0


class TestEngagement:
    def test_good_posture_boosts_engagement(self):
        base = _compute_engagement.__doc__  # just ensure it's callable
        import backend.services.inference as inf
        inf._sim_engagement = 70.0
        result_good    = inf._compute_engagement("Good",    5, 10)
        inf._sim_engagement = 70.0
        result_slouched = inf._compute_engagement("Slouched", 5, 10)
        # Good posture should yield higher engagement than slouched
        assert result_good > result_slouched

    def test_engagement_always_bounded(self):
        import backend.services.inference as inf
        for posture in ["Good", "Slouched", "Absent"]:
            for occ in [0, 5, 10, 15]:
                result = inf._compute_engagement(posture, occ, 10)
                assert 0.0 <= result <= 100.0


# ---------------------------------------------------------------------------
# Alert rule tests
# ---------------------------------------------------------------------------

class TestAlertRules:
    def _frame(self, **kwargs):
        defaults = {
            "occupancy": 5, "max_capacity": 10,
            "posture_state": "Good", "posture_score": 80.0,
            "engagement_score": 70.0,
            "inference_latency_ms": 25.0,
        }
        return {**defaults, **kwargs}

    def test_overcapacity_triggers(self):
        rule   = OvercapacityRule()
        result = rule.evaluate(self._frame(occupancy=12, max_capacity=10))
        assert result is not None
        assert result["alert_type"] == "overcapacity"
        assert result["severity"]   == "critical"

    def test_overcapacity_no_trigger_within_cap(self):
        rule   = OvercapacityRule()
        result = rule.evaluate(self._frame(occupancy=8, max_capacity=10))
        assert result is None

    def test_overcapacity_no_trigger_at_exact_cap(self):
        rule   = OvercapacityRule()
        result = rule.evaluate(self._frame(occupancy=10, max_capacity=10))
        assert result is None

    def test_poor_posture_triggers(self):
        rule   = PoorPostureRule()
        result = rule.evaluate(self._frame(posture_state="Slouched", posture_score=30.0))
        assert result is not None
        assert result["alert_type"] == "poor_posture"

    def test_poor_posture_no_trigger_good_state(self):
        rule   = PoorPostureRule()
        result = rule.evaluate(self._frame(posture_state="Good", posture_score=30.0))
        assert result is None  # Only triggers when state is Slouched

    def test_low_engagement_triggers(self):
        rule   = LowEngagementRule()
        result = rule.evaluate(self._frame(engagement_score=20.0))
        assert result is not None
        assert result["alert_type"] == "low_engagement"

    def test_low_engagement_no_trigger_above_threshold(self):
        rule   = LowEngagementRule()
        result = rule.evaluate(self._frame(engagement_score=50.0))
        assert result is None

    def test_high_latency_triggers(self):
        rule   = HighLatencyRule()
        result = rule.evaluate(self._frame(inference_latency_ms=200.0))
        assert result is not None
        assert result["alert_type"] == "high_inference_latency"
        assert result["severity"]   == "info"

    def test_high_latency_no_trigger_normal(self):
        rule   = HighLatencyRule()
        result = rule.evaluate(self._frame(inference_latency_ms=30.0))
        assert result is None

    def test_anomaly_occupancy_triggers_on_spike(self):
        rule = AnomalyOccupancyRule()
        rule._prev = 2
        result = rule.evaluate(self._frame(occupancy=8))
        assert result is not None
        assert result["alert_type"] == "occupancy_spike"

    def test_anomaly_occupancy_no_trigger_gradual(self):
        rule = AnomalyOccupancyRule()
        rule._prev = 6
        result = rule.evaluate(self._frame(occupancy=8))
        # 8 is not double 6, so no trigger
        assert result is None


# ---------------------------------------------------------------------------
# Posture transition tests
# ---------------------------------------------------------------------------

class TestPostureTransitions:
    def test_all_states_present(self):
        assert "Good"     in POSTURE_TRANSITIONS
        assert "Slouched" in POSTURE_TRANSITIONS
        assert "Absent"   in POSTURE_TRANSITIONS

    def test_transition_probabilities_sum_to_one(self):
        for state, table in POSTURE_TRANSITIONS.items():
            total = sum(table.values())
            assert abs(total - 1.0) < 1e-6, f"Probs for '{state}' sum to {total}"

    def test_all_target_states_valid(self):
        valid = {"Good", "Slouched", "Absent"}
        for state, table in POSTURE_TRANSITIONS.items():
            for target in table:
                assert target in valid
