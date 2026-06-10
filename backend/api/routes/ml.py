"""ML Pipeline API — experiment management and model training."""

from typing import List, Optional
from fastapi import APIRouter, Depends, BackgroundTasks
from sqlalchemy.ext.asyncio import AsyncSession

from backend.database.connection import get_db
from backend.database import crud
from backend.schemas.schemas import ExperimentCreate, ExperimentResponse, TrainingResult
from backend.utils.auth import get_current_user
from backend.database.models import User
from backend.ml.pipeline import trainer

router = APIRouter()


@router.post("/experiments", response_model=ExperimentResponse, status_code=201)
async def create_experiment(
    payload: ExperimentCreate,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    exp = await crud.create_experiment(
        db,
        name=payload.name,
        model_type=payload.model_type,
        version=payload.version,
        status="pending",
        hyperparams=payload.hyperparams,
        notes=payload.notes,
        created_by=current_user.id,
    )
    background_tasks.add_task(trainer.run_training, str(exp.id), payload.model_type, payload.hyperparams or {})
    return exp


@router.get("/experiments", response_model=List[ExperimentResponse])
async def list_experiments(
    model_type: Optional[str] = None,
    skip: int = 0, limit: int = 50,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    exps = await crud.list_experiments(db, model_type, skip, limit)
    return list(exps)


@router.get("/experiments/{exp_id}", response_model=ExperimentResponse)
async def get_experiment(
    exp_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    from sqlalchemy import select
    from backend.database.models import MLExperiment
    result = await db.execute(select(MLExperiment).where(MLExperiment.id == exp_id))
    exp = result.scalar_one_or_none()
    if not exp:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="Experiment not found")
    return exp


@router.get("/models/status")
async def get_model_status(current_user: User = Depends(get_current_user)):
    return {
        "posture_classifier":    trainer.model_status("posture_classifier"),
        "engagement_predictor":  trainer.model_status("engagement_predictor"),
        "occupancy_forecaster":  trainer.model_status("occupancy_forecaster"),
        "anomaly_detector":      trainer.model_status("anomaly_detector"),
    }
