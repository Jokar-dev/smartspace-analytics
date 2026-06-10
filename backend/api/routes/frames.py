"""Frame inference endpoint — POST /api/frames/process"""

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from backend.database.connection import get_db
from backend.database import crud
from backend.schemas.schemas import FrameRequest, FrameResponse, PostureVector, TelemetryMetrics
from backend.services import inference
from backend.services.alert_engine import evaluate_and_persist
from backend.utils.auth import get_current_user
from backend.database.models import User
import psutil

router = APIRouter()


@router.post("/process", response_model=FrameResponse)
async def process_frame(
    payload: FrameRequest,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    session = await crud.get_session(db, payload.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    # Run inference
    if payload.mode == "camera":
        result = inference.process_camera_frame(payload.camera_index, payload.max_capacity)
        if result is None:
            result = inference.simulate_frame(payload.max_capacity)
    else:
        result = inference.simulate_frame(payload.max_capacity)

    now           = datetime.now(timezone.utc)
    occupancy     = result["occupancy"]
    posture_state = result["posture_state"]
    posture_score = result["posture_score"]
    engagement    = result["engagement_score"]
    overcapacity  = occupancy > payload.max_capacity

    # Persist frame record
    frame_count = await crud.get_frame_count(db, payload.session_id)
    frame_seq   = frame_count + 1

    mem = psutil.virtual_memory()
    frame_record = await crud.create_frame_record(
        db,
        session_id=payload.session_id,
        frame_seq=frame_seq,
        captured_at=now,
        occupancy=occupancy,
        max_capacity=payload.max_capacity,
        overcapacity=overcapacity,
        posture_state=posture_state,
        posture_score=posture_score,
        shoulder_ear_angle=result["posture_vector"].get("shoulder_ear_angle_deg"),
        forward_head_dist=result["posture_vector"].get("forward_head_distance_normalized"),
        symmetry_score=result["posture_vector"].get("symmetry_score"),
        engagement_score=engagement,
        inference_latency_ms=result["inference_latency_ms"],
        fps=result["fps"],
        cpu_pct=result["cpu_pct"],
        memory_pct=result["memory_pct"],
        yolo_active=result["yolo_active"],
        mediapipe_active=result["mediapipe_active"],
        detection_meta=result.get("detection_meta"),
    )

    # Persist time-series history
    await crud.record_occupancy(db, payload.session_id, occupancy, payload.max_capacity, now)
    await crud.record_posture(db, payload.session_id, posture_state, posture_score, now)
    await crud.record_engagement(db, payload.session_id, engagement, now)
    await crud.increment_session_frames(db, payload.session_id)

    # Run alert rules
    alert_payload = {
        "occupancy": occupancy,
        "max_capacity": payload.max_capacity,
        "posture_state": posture_state,
        "posture_score": posture_score,
        "engagement_score": engagement,
        "inference_latency_ms": result["inference_latency_ms"],
    }
    await evaluate_and_persist(db, payload.session_id, alert_payload)

    pv = result["posture_vector"]
    return FrameResponse(
        id=frame_record.id,
        session_id=payload.session_id,
        frame_seq=frame_seq,
        captured_at=now,
        occupancy=occupancy,
        max_capacity=payload.max_capacity,
        overcapacity=overcapacity,
        posture_state=posture_state,
        posture_score=posture_score,
        posture_vector=PostureVector(
            shoulder_ear_angle_deg=pv.get("shoulder_ear_angle_deg", 0.0),
            forward_head_distance_normalized=pv.get("forward_head_distance_normalized", 0.0),
            symmetry_score=pv.get("symmetry_score", 1.0),
        ),
        engagement_score=engagement,
        telemetry=TelemetryMetrics(
            inference_latency_ms=result["inference_latency_ms"],
            fps=result["fps"],
            memory_used_mb=result["memory_used_mb"],
            memory_total_mb=result["memory_total_mb"],
            memory_pct=result["memory_pct"],
            cpu_pct=result["cpu_pct"],
            uptime_seconds=inference.get_uptime_seconds(),
        ),
        yolo_active=result["yolo_active"],
        mediapipe_active=result["mediapipe_active"],
    )
