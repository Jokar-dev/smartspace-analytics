"""
Alert rule engine — evaluates incoming frame data against configurable
thresholds and persists AlertEvent records to the database.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy.ext.asyncio import AsyncSession

from backend.database import crud


# ---------------------------------------------------------------------------
# Rule definitions
# ---------------------------------------------------------------------------

OVERCAPACITY_THRESHOLD_MULT: float = 1.0      # occupancy / max_cap > 1.0
POOR_POSTURE_SCORE_THRESHOLD: float = 40.0    # posture_score < 40
LOW_ENGAGEMENT_THRESHOLD: float = 30.0        # engagement_score < 30
HIGH_LATENCY_MS_THRESHOLD: float = 150.0      # inference latency > 150 ms


class AlertRule:
    """Encapsulates a single alert rule evaluation."""

    def __init__(
        self,
        alert_type: str,
        severity: str,
        message_template: str,
    ) -> None:
        self.alert_type       = alert_type
        self.severity         = severity
        self.message_template = message_template

    def evaluate(self, frame: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        raise NotImplementedError


class OvercapacityRule(AlertRule):
    def __init__(self):
        super().__init__(
            alert_type="overcapacity",
            severity="critical",
            message_template="Space occupancy {occupancy} exceeds maximum capacity of {max_capacity}.",
        )

    def evaluate(self, frame: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        occ = frame.get("occupancy", 0)
        cap = frame.get("max_capacity", 10)
        if cap > 0 and occ > cap:
            return {
                "alert_type": self.alert_type,
                "severity": self.severity,
                "message": self.message_template.format(occupancy=occ, max_capacity=cap),
                "context": {"occupancy": occ, "max_capacity": cap, "excess": occ - cap},
            }
        return None


class PoorPostureRule(AlertRule):
    def __init__(self):
        super().__init__(
            alert_type="poor_posture",
            severity="warning",
            message_template="Sustained poor posture detected. Score: {score:.1f}/100.",
        )

    def evaluate(self, frame: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        score = frame.get("posture_score")
        state = frame.get("posture_state", "")
        if score is not None and score < POOR_POSTURE_SCORE_THRESHOLD and state == "Slouched":
            return {
                "alert_type": self.alert_type,
                "severity": self.severity,
                "message": self.message_template.format(score=score),
                "context": {"posture_score": score, "posture_state": state},
            }
        return None


class LowEngagementRule(AlertRule):
    def __init__(self):
        super().__init__(
            alert_type="low_engagement",
            severity="warning",
            message_template="Focus index dropped to {score:.1f}%. Intervention may be needed.",
        )

    def evaluate(self, frame: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        score = frame.get("engagement_score")
        if score is not None and score < LOW_ENGAGEMENT_THRESHOLD:
            return {
                "alert_type": self.alert_type,
                "severity": self.severity,
                "message": self.message_template.format(score=score),
                "context": {"engagement_score": score},
            }
        return None


class HighLatencyRule(AlertRule):
    def __init__(self):
        super().__init__(
            alert_type="high_inference_latency",
            severity="info",
            message_template="Inference latency {latency:.1f}ms exceeds acceptable threshold.",
        )

    def evaluate(self, frame: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        latency = frame.get("inference_latency_ms")
        if latency is not None and latency > HIGH_LATENCY_MS_THRESHOLD:
            return {
                "alert_type": self.alert_type,
                "severity": self.severity,
                "message": self.message_template.format(latency=latency),
                "context": {"inference_latency_ms": latency},
            }
        return None


class AnomalyOccupancyRule(AlertRule):
    """Detects sudden spikes — occupancy doubles in one frame."""

    def __init__(self):
        super().__init__(
            alert_type="occupancy_spike",
            severity="warning",
            message_template="Abnormal occupancy spike: {prev} → {current} persons.",
        )
        self._prev: int = 0

    def evaluate(self, frame: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        current = frame.get("occupancy", 0)
        prev    = self._prev
        self._prev = current

        if prev > 0 and current >= prev * 2 and (current - prev) >= 3:
            return {
                "alert_type": self.alert_type,
                "severity": self.severity,
                "message": self.message_template.format(prev=prev, current=current),
                "context": {"previous_occupancy": prev, "current_occupancy": current},
            }
        return None


# ---------------------------------------------------------------------------
# Rule engine
# ---------------------------------------------------------------------------

_RULES: List[AlertRule] = [
    OvercapacityRule(),
    PoorPostureRule(),
    LowEngagementRule(),
    HighLatencyRule(),
    AnomalyOccupancyRule(),
]

# Cooldown tracking — prevent alert flooding (alert_type → last_triggered_ts)
_cooldowns: Dict[str, datetime] = {}
COOLDOWN_SECONDS = 60


async def evaluate_and_persist(
    db: AsyncSession,
    session_id: str,
    frame: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """
    Run all alert rules against the frame payload.
    Persist new alerts to the database with cooldown deduplication.
    Returns list of alert dicts that were persisted.
    """
    now      = datetime.now(timezone.utc)
    fired: List[Dict[str, Any]] = []

    for rule in _RULES:
        result = rule.evaluate(frame)
        if result is None:
            continue

        last = _cooldowns.get(rule.alert_type)
        if last and (now - last).total_seconds() < COOLDOWN_SECONDS:
            continue

        _cooldowns[rule.alert_type] = now

        alert = await crud.create_alert(
            db,
            session_id=session_id,
            alert_type=result["alert_type"],
            severity=result["severity"],
            message=result["message"],
            context=result.get("context"),
            triggered_at=now,
        )
        fired.append(result)

    return fired
