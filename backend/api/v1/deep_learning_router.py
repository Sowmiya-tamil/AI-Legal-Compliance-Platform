"""
backend/api/v1/deep_learning_router.py
========================================
Day 3 — Deep Learning API endpoints.

Endpoints:
    POST /api/v1/dl/train      — Trigger MLP DL training (Admin)
    GET  /api/v1/dl/status     — DL pipeline readiness check
    POST /api/v1/dl/predict    — Classify text using the best DL model
    GET  /api/v1/dl/results    — Return DL training results and comparison

Author: Automated Legal Compliance Platform
Day: 3 — Deep Learning Enhancement
"""

import os
from typing import Optional

from fastapi import APIRouter, Depends, status
from pydantic import BaseModel, Field

from backend.authentication.rbac import require_admin, require_viewer
from backend.core.exceptions import MLModelError
from utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()


# ── Schemas ───────────────────────────────────────────────────────────────────

class DLTrainRequest(BaseModel):
    force_retrain: bool = Field(default=True, description="Force retraining even if artifacts exist")


class DLPredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=50000, description="Text to classify")


# ── POST /train ───────────────────────────────────────────────────────────────

@router.post(
    "/train",
    status_code=status.HTTP_200_OK,
    summary="Train Deep Learning models (Admin only)",
)
async def train_dl_models(
    body: DLTrainRequest,
    payload: dict = Depends(require_admin),
) -> dict:
    """
    Trigger the Deep Learning MLP training pipeline.
    Trains Shallow, Deep, and Wide architectures with 5-fold CV.
    """
    try:
        import json
        from backend.config.settings import settings
        from datasets.sample_data import load_or_generate_dataset
        from machine_learning.preprocessing.text_preprocessor import TextPreprocessor
        from deep_learning.training.dl_trainer import run_dl_training_pipeline
        from deep_learning.inference.dl_inference import reset_dl_engine

        logger.info("DL training triggered by user_id=%s", payload.get("uid"))

        df = load_or_generate_dataset(settings.DATASET_PATH)
        preprocessor = TextPreprocessor(test_size=0.2, random_state=42)
        X_train, X_test, _, _, y_train, y_test = preprocessor.fit_transform(df)
        label_classes = preprocessor.get_label_classes()

        # Load ML baseline if available
        baseline_results = None
        if os.path.exists("models/training_results.json"):
            with open("models/training_results.json") as f:
                baseline_results = json.load(f)

        results = run_dl_training_pipeline(
            X_train, y_train, X_test, y_test,
            label_classes=label_classes,
            baseline_results=baseline_results,
        )
        reset_dl_engine()

        return {
            "status": "success",
            "message": (
                f"DL training complete. Best architecture: {results['best_architecture']} "
                f"(F1={results['best_f1_score']:.4f})"
            ),
            "best_architecture": results["best_architecture"],
            "best_f1_score": results["best_f1_score"],
            "training_duration_seconds": results["training_duration_seconds"],
        }

    except Exception as exc:
        logger.error("DL training failed: %s", exc, exc_info=True)
        raise MLModelError(f"DL training failed: {exc}")


# ── GET /status ───────────────────────────────────────────────────────────────

@router.get(
    "/status",
    status_code=status.HTTP_200_OK,
    summary="DL pipeline readiness check",
)
async def dl_status(payload: dict = Depends(require_viewer)) -> dict:
    """Check whether Deep Learning models are trained and ready for inference."""
    from deep_learning.training.dl_trainer import load_dl_results
    results = load_dl_results()

    if not results:
        return {
            "status": "not_trained",
            "message": "No DL models found. POST to /dl/train to begin training.",
        }

    return {
        "status": "ready",
        "best_architecture": results.get("best_architecture"),
        "best_f1_score": results.get("best_f1_score"),
        "architectures_trained": list(results.get("dl_results", {}).keys()),
        "training_duration_seconds": results.get("training_duration_seconds"),
    }


# ── POST /predict ─────────────────────────────────────────────────────────────

@router.post(
    "/predict",
    status_code=status.HTTP_200_OK,
    summary="Classify text using the best DL model",
)
async def dl_predict(
    body: DLPredictRequest,
    payload: dict = Depends(require_viewer),
) -> dict:
    """Classify input text using the best trained DL MLP model."""
    try:
        from deep_learning.inference.dl_inference import get_dl_engine
        engine = get_dl_engine()

        if not engine.is_loaded:
            raise MLModelError("DL model not loaded. Run POST /dl/train first.")

        result = engine.predict(body.text)
        return {
            "status": "success",
            "text_length": len(body.text),
            **result,
        }

    except MLModelError:
        raise
    except Exception as exc:
        logger.error("DL inference failed: %s", exc, exc_info=True)
        raise MLModelError(f"DL inference error: {exc}")


# ── GET /results ──────────────────────────────────────────────────────────────

@router.get(
    "/results",
    status_code=status.HTTP_200_OK,
    summary="Retrieve DL training results and architecture comparison",
)
async def dl_results(payload: dict = Depends(require_viewer)) -> dict:
    """Return full DL training results including per-architecture metrics and ML comparison."""
    from deep_learning.training.dl_trainer import load_dl_results
    results = load_dl_results()

    if not results:
        return {
            "status": "not_trained",
            "message": "No DL results found.",
        }

    return {
        "status": "success",
        **results,
    }
