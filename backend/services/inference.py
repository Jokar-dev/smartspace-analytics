"""
Core inference service.
Orchestrates YOLOv11 occupancy detection and MediaPipe Pose ergonomics.
Falls back to a physics-based simulation engine when hardware is unavailable.
"""

from __future__ import annotations

import math
import random
import time
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple

import numpy as np
import psutil

try:
    from ultralytics import YOLO
    _YOLO_AVAILABLE = True
except ImportError:
    _YOLO_AVAILABLE = False

try:
    import cv2
    import mediapipe as mp
    if hasattr(mp, 'solutions') and hasattr(mp.solutions, 'pose'):
        _mp_pose    = mp.solutions.pose
        _mp_drawing = mp.solutions.drawing_utils
        _MEDIAPIPE_AVAILABLE = True
    else:
        _MEDIAPIPE_AVAILABLE = False
except (ImportError, AttributeError):
    _MEDIAPIPE_AVAILABLE = False

from backend.utils.logging import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Singleton model handles
# ---------------------------------------------------------------------------

_yolo_model   = None
_pose_handle  = None
_session_start: datetime = datetime.now(timezone.utc)

# Simulation state
_sim_occupancy:      float = 3.0
_sim_occ_drift:      float = 0.0
_sim_posture:        str   = "Good"
_sim_posture_timer:  int   = 0
_sim_engagement:     float = 75.0
_frame_counter:      int   = 0

POSTURE_TRANSITIONS = {
    "Good":     {"Good": 0.92, "Slouched": 0.06, "Absent": 0.02},
    "Slouched": {"Good": 0.30, "Slouched": 0.60, "Absent": 0.10},
    "Absent":   {"Good": 0.25, "Slouched": 0.15, "Absent": 0.60},
}


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_yolo() -> Optional[Any]:
    global _yolo_model
    if not _YOLO_AVAILABLE:
        return None
    if _yolo_model is None:
        try:
            _yolo_model = YOLO("yolo11n.pt")
            logger.info("YOLOv11n loaded")
        except Exception as exc:
            logger.warning(f"YOLOv11 load failed: {exc}")
    return _yolo_model


def load_pose() -> Optional[Any]:
    global _pose_handle
    if not _MEDIAPIPE_AVAILABLE:
        return None
    if _pose_handle is None:
        try:
            _pose_handle = _mp_pose.Pose(
                static_image_mode=False,
                model_complexity=1,
                smooth_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            logger.info("MediaPipe Pose loaded")
        except Exception as exc:
            logger.warning(f"MediaPipe load failed: {exc}")
    return _pose_handle


# ---------------------------------------------------------------------------
# YOLO inference
# ---------------------------------------------------------------------------

def detect_persons(frame_bgr: np.ndarray) -> Tuple[int, list]:
    """
    Run YOLOv11 inference on BGR frame.
    Returns (person_count, list of bounding box dicts).
    """
    model = load_yolo()
    if model is None:
        return 0, []

    try:
        results = model(frame_bgr, classes=[0], verbose=False)
        boxes = []
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                conf = float(box.conf[0])
                boxes.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2, "conf": round(conf, 3)})
        return len(boxes), boxes
    except Exception as exc:
        logger.error(f"YOLO inference error: {exc}")
        return 0, []


# ---------------------------------------------------------------------------
# MediaPipe Pose inference
# ---------------------------------------------------------------------------

def estimate_posture(frame_bgr: np.ndarray) -> Tuple[str, float, Dict[str, float]]:
    """
    Estimate posture from BGR frame.
    Returns (posture_state, posture_score_0_100, vector_dict).

    Posture score:
      100 = perfect upright posture
      0   = severely slouched / absent
    """
    pose = load_pose()
    if pose is None:
        return "Unknown", 50.0, {}

    try:
        rgb    = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = pose.process(rgb)

        if not result.pose_landmarks:
            return "Absent", 10.0, {}

        lm = result.pose_landmarks.landmark
        PL = _mp_pose.PoseLandmark

        ls = lm[PL.LEFT_SHOULDER]
        rs = lm[PL.RIGHT_SHOULDER]
        le = lm[PL.LEFT_EAR]
        re = lm[PL.RIGHT_EAR]

        mid_sx = (ls.x + rs.x) / 2
        mid_sy = (ls.y + rs.y) / 2
        mid_ex = (le.x + re.x) / 2
        mid_ey = (le.y + re.y) / 2

        dx = mid_ex - mid_sx
        dy = mid_sy - mid_ey
        angle_deg = abs(math.degrees(math.atan2(dx, dy))) if dy != 0 else 0.0

        inter_shoulder = abs(ls.x - rs.x) + 1e-6
        fhd = abs(mid_ex - mid_sx) / inter_shoulder
        symmetry = max(0.0, 1.0 - abs(ls.y - rs.y) * 10)

        # Score: penalise angle deviation and forward head
        score = 100.0 - (angle_deg * 2.5) - (fhd * 40)
        score = round(max(0.0, min(100.0, score)), 1)

        if angle_deg < 10.0 and fhd < 0.15:
            state = "Good"
        elif angle_deg < 22.0 or fhd < 0.30:
            state = "Slouched"
        else:
            state = "Absent"

        return state, score, {
            "shoulder_ear_angle_deg": round(angle_deg, 2),
            "forward_head_distance_normalized": round(fhd, 4),
            "symmetry_score": round(symmetry, 4),
        }
    except Exception as exc:
        logger.error(f"MediaPipe inference error: {exc}")
        return "Unknown", 50.0, {}


def annotate_frame(
    frame_bgr: np.ndarray,
    boxes: list,
    posture_state: str,
    posture_score: float,
    occupancy: int,
    engagement_score: float,
) -> np.ndarray:
    """
    Draw YOLO bounding boxes and posture labels onto the frame.
    Returns annotated BGR frame.
    """
    if not _MEDIAPIPE_AVAILABLE:
        return frame_bgr

    annotated = frame_bgr.copy()

    color_map = {
        "Good":     (76, 153, 0),
        "Slouched": (0, 165, 255),
        "Absent":   (0, 0, 220),
        "Unknown":  (120, 120, 120),
    }
    color = color_map.get(posture_state, (120, 120, 120))

    for box in boxes:
        x1, y1, x2, y2 = box["x1"], box["y1"], box["x2"], box["y2"]
        conf = box["conf"]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        label = f"Person {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(annotated, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(annotated, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # HUD overlay
    h, w = annotated.shape[:2]
    cv2.rectangle(annotated, (0, 0), (w, 28), (30, 30, 30), -1)
    cv2.putText(annotated,
                f"Occupancy: {occupancy}  Posture: {posture_state} ({posture_score:.0f})  "
                f"Focus: {engagement_score:.1f}%",
                (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)
    return annotated


# ---------------------------------------------------------------------------
# Camera pipeline
# ---------------------------------------------------------------------------

def process_camera_frame(
    camera_index: int,
    max_capacity: int,
) -> Optional[Dict[str, Any]]:
    """
    Capture one frame, run YOLOv11 + MediaPipe, return payload dict.
    Returns None if camera is unavailable.
    """
    if not _MEDIAPIPE_AVAILABLE:
        return None

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        return None

    ret, frame = cap.read()
    cap.release()

    if not ret:
        return None

    t0 = time.perf_counter()
    occupancy, boxes    = detect_persons(frame)
    posture_state, posture_score, vector = estimate_posture(frame)
    latency_ms = (time.perf_counter() - t0) * 1000

    engagement = _compute_engagement(posture_state, occupancy, max_capacity)
    annotated  = annotate_frame(frame, boxes, posture_state, posture_score, occupancy, engagement)

    mem = psutil.virtual_memory()
    return {
        "occupancy":         occupancy,
        "posture_state":     posture_state,
        "posture_score":     posture_score,
        "posture_vector":    vector,
        "engagement_score":  engagement,
        "inference_latency_ms": round(latency_ms, 2),
        "fps":               round(1000.0 / max(latency_ms, 1.0), 2),
        "memory_pct":        mem.percent,
        "memory_used_mb":    mem.used / 1_048_576,
        "memory_total_mb":   mem.total / 1_048_576,
        "cpu_pct":           psutil.cpu_percent(interval=None),
        "annotated_frame":   annotated,
        "yolo_active":       True,
        "mediapipe_active":  True,
        "detection_meta":    {"boxes": boxes},
    }


# ---------------------------------------------------------------------------
# Simulation engine
# ---------------------------------------------------------------------------

def _compute_engagement(posture: str, occupancy: int, max_capacity: int) -> float:
    global _sim_engagement
    bonus   = {"Good": 12.0, "Slouched": -8.0, "Absent": -20.0}.get(posture, 0.0)
    ratio   = occupancy / max(max_capacity, 1)
    pressure = 8.0 if 0.3 <= ratio <= 0.9 else -5.0
    target  = 70.0 + bonus + pressure + random.gauss(0, 3)
    target  = max(0.0, min(100.0, target))
    _sim_engagement = 0.15 * target + 0.85 * _sim_engagement
    return round(_sim_engagement, 2)


def simulate_frame(max_capacity: int) -> Dict[str, Any]:
    """Math-based simulation with realistic stochastic transitions."""
    global _sim_occupancy, _sim_occ_drift, _sim_posture
    global _sim_posture_timer, _frame_counter

    _frame_counter += 1

    # Drift-diffusion occupancy
    _sim_occ_drift += random.gauss(0, 0.05)
    _sim_occ_drift  = max(-0.5, min(0.5, _sim_occ_drift))
    if random.random() < 0.025:
        _sim_occ_drift += random.choice([-2.0, 2.0])
    _sim_occupancy = max(0, min(max_capacity + 2,
                                _sim_occupancy + _sim_occ_drift + random.gauss(0, 0.4)))
    occupancy = int(round(_sim_occupancy))

    # Markov posture transition
    _sim_posture_timer += 1
    if _sim_posture_timer >= 60:
        _sim_posture_timer = 0
        table  = POSTURE_TRANSITIONS[_sim_posture]
        states = list(table.keys())
        probs  = list(table.values())
        _sim_posture = random.choices(states, weights=probs, k=1)[0]

    # Realistic posture vectors
    state = _sim_posture
    if state == "Good":
        angle, fhd, sym = random.gauss(5, 2.5), random.gauss(0.08, 0.02), random.gauss(0.95, 0.03)
        score = round(max(60.0, min(100.0, random.gauss(88, 5))), 1)
    elif state == "Slouched":
        angle, fhd, sym = random.gauss(18, 4), random.gauss(0.35, 0.08), random.gauss(0.75, 0.08)
        score = round(max(20.0, min(60.0, random.gauss(40, 8))), 1)
    else:
        angle, fhd, sym = random.gauss(35, 8), random.gauss(0.60, 0.10), random.gauss(0.5, 0.15)
        score = round(max(0.0, min(30.0, random.gauss(15, 5))), 1)

    engagement = _compute_engagement(state, occupancy, max_capacity)
    latency_ms = float(np.random.gamma(4.0, 5.0)) + random.uniform(2, 8)

    mem = psutil.virtual_memory()
    return {
        "occupancy":         occupancy,
        "posture_state":     state,
        "posture_score":     score,
        "posture_vector": {
            "shoulder_ear_angle_deg":             round(max(0.0, angle), 2),
            "forward_head_distance_normalized":   round(max(0.0, min(1.0, fhd)), 4),
            "symmetry_score":                     round(max(0.0, min(1.0, sym)), 4),
        },
        "engagement_score":      engagement,
        "inference_latency_ms":  round(latency_ms, 2),
        "fps":                   round(1000.0 / max(latency_ms, 1.0), 2),
        "memory_pct":            mem.percent,
        "memory_used_mb":        mem.used / 1_048_576,
        "memory_total_mb":       mem.total / 1_048_576,
        "cpu_pct":               psutil.cpu_percent(interval=None),
        "yolo_active":           False,
        "mediapipe_active":      False,
        "detection_meta":        None,
    }


def get_uptime_seconds() -> float:
    return (datetime.now(timezone.utc) - _session_start).total_seconds()
