"""
scripts/run_training.py
=======================
CLI script to train any model in the ML pipeline without the API server.

Usage:
    python scripts/run_training.py --model posture_classifier
    python scripts/run_training.py --model engagement_predictor --n-estimators 200
    python scripts/run_training.py --model all
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.ml.pipeline.trainer import _TRAINER_MAP, WEIGHTS_DIR
from backend.utils.logging import get_logger

logger = get_logger("run_training")


def train_one(model_type: str, hyperparams: dict) -> None:
    trainer_fn = _TRAINER_MAP.get(model_type)
    if trainer_fn is None:
        logger.error(f"Unknown model type: '{model_type}'. "
                     f"Available: {list(_TRAINER_MAP.keys())}")
        sys.exit(1)

    logger.info(f"Training '{model_type}' with hyperparams: {hyperparams}")
    t0 = time.time()

    try:
        import pickle
        pipeline, metrics = trainer_fn(hyperparams)
        elapsed = round(time.time() - t0, 2)
        metrics["training_time_seconds"] = elapsed

        artifact_path = WEIGHTS_DIR / f"{model_type}_latest.pkl"
        with open(artifact_path, "wb") as f:
            pickle.dump(pipeline, f)

        metrics_path = WEIGHTS_DIR / f"{model_type}_latest_metrics.json"
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)

        logger.info(f"Training complete in {elapsed}s")
        logger.info(f"Metrics: {metrics}")
        logger.info(f"Artifact saved → {artifact_path}")
    except Exception as exc:
        logger.error(f"Training failed: {exc}")
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description="SmartSpace ML Training Runner")
    parser.add_argument(
        "--model",
        required=True,
        choices=[*list(_TRAINER_MAP.keys()), "all"],
        help="Model type to train, or 'all' to train every model.",
    )
    parser.add_argument("--n-estimators",  type=int,   default=100)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--max-depth",     type=int,   default=6)
    parser.add_argument("--alpha",         type=float, default=1.0)
    parser.add_argument("--contamination", type=float, default=0.05)
    args = parser.parse_args()

    hyperparams = {
        "n_estimators":  args.n_estimators,
        "learning_rate": args.learning_rate,
        "max_depth":     args.max_depth,
        "alpha":         args.alpha,
        "contamination": args.contamination,
    }

    if args.model == "all":
        for model_type in _TRAINER_MAP:
            train_one(model_type, hyperparams)
    else:
        train_one(args.model, hyperparams)

    logger.info("All requested models trained successfully.")


if __name__ == "__main__":
    main()
