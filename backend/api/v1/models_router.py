"""
backend/api/v1/models_router.py
================================
Model Management API endpoints — training, comparison, and registry queries.

Endpoints:
    POST /api/v1/models/train      — Trigger ML model training (Admin)
    GET  /api/v1/models/           — List all registered models
    GET  /api/v1/models/best       — Get the best active model
    GET  /api/v1/models/compare    — Compare all model metrics
    GET  /api/v1/models/status     — Check pipeline training status

Author: Automated Legal Compliance Platform
Day: 1 — Machine Learning Foundation
"""

from fastapi import APIRouter, BackgroundTasks, Depends, status
from sqlalchemy.orm import Session

from backend.authentication.rbac import require_admin, require_analyst, require_viewer
from backend.core.exceptions import MLModelError
from database.crud.crud import list_models, register_model, set_active_model
from database.database import get_db
from database.schemas.schemas import TrainModelsRequest, TrainModelsResponse
from utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()


def _register_trained_models_in_db(db: Session, training_results: dict) -> None:
    """
    Register all trained models from the pipeline results into the DB model registry.

    Args:
        db:               Active database session.
        training_results: Results dict returned by run_training_pipeline().
    """
    eval_results = training_results.get("evaluation_results", {})
    model_paths = training_results.get("model_paths", {})
    best_model = training_results.get("best_model", "")

    for model_name, metrics in eval_results.items():
        file_path = model_paths.get(model_name)
        try:
            record = register_model(
                db=db,
                model_name=model_name,
                model_type="ML",
                version="1.0.0",
                file_path=file_path,
                vectorizer_path=None,
                accuracy=metrics.get("accuracy"),
                f1_score=metrics.get("f1_macro"),
                precision=metrics.get("precision_macro"),
                recall=metrics.get("recall_macro"),
                hyperparameters=None,
                training_samples=training_results.get("train_samples"),
            )
            db.commit()
        except Exception as exc:
            logger.warning("Could not register model %s: %s", model_name, exc)
            db.rollback()

    # Set the best model as active
    if best_model:
        try:
            set_active_model(db, best_model)
            db.commit()
        except Exception as exc:
            logger.warning("Could not set active model: %s", exc)
            db.rollback()

    logger.info("All trained models registered in the model registry.")


# ── POST /train ───────────────────────────────────────────────────────────────

@router.post(
    "/train",
    response_model=TrainModelsResponse,
    status_code=status.HTTP_200_OK,
    summary="Train all ML models (Admin only)",
    description=(
        "Triggers a full ML training pipeline: dataset generation, preprocessing, "
        "model training (LR + RF + SVM), evaluation, and best model selection. "
        "Requires ADMIN role. This operation may take 1–3 minutes."
    ),
)
async def train_models(
    body: TrainModelsRequest,
    payload: dict = Depends(require_admin),
    db: Session = Depends(get_db),
) -> TrainModelsResponse:
    """
    Run the full ML training pipeline synchronously and return results.

    Note: Async background training will be added in Day 7 (LLD phase).
    """
    try:
        from machine_learning.pipelines.ml_pipeline import run_training_pipeline
        logger.info(
            "Training pipeline triggered by user_id=%s (force_retrain=%s)",
            payload.get("uid"), body.force_retrain
        )

        results = run_training_pipeline(
            force_regenerate_dataset=False,
            force_retrain=body.force_retrain,
        )

        # Register in database
        _register_trained_models_in_db(db, results)

        return TrainModelsResponse(
            status="success",
            message=(
                f"Training complete. Best model: {results['best_model']} "
                f"(F1={results['best_f1_score']:.4f})"
            ),
            models_trained=results.get("models_trained", []),
            best_model=results["best_model"],
            best_f1_score=results["best_f1_score"],
            training_duration_seconds=results["training_duration_seconds"],
        )

    except Exception as exc:
        logger.error("Training pipeline failed: %s", exc, exc_info=True)
        raise MLModelError(f"Training pipeline failed: {exc}")


# ── GET / ─────────────────────────────────────────────────────────────────────

@router.get(
    "/",
    status_code=status.HTTP_200_OK,
    summary="List all registered models",
    description="Return all models in the registry with their metrics.",
)
async def list_all_models(
    model_type: str = "ML",
    payload: dict = Depends(require_viewer),
    db: Session = Depends(get_db),
) -> dict:
    """Return all registered models from the database model registry."""
    models = list_models(db, model_type=model_type)
    return {
        "models": [
            {
                "id": m.id,
                "model_name": m.model_name,
                "model_type": m.model_type,
                "version": m.version,
                "accuracy": m.accuracy,
                "f1_score": m.f1_score,
                "precision": m.precision,
                "recall": m.recall,
                "training_samples": m.training_samples,
                "is_active": m.is_active,
                "trained_at": m.trained_at.isoformat(),
            }
            for m in models
        ],
        "count": len(models),
    }


# ── GET /best ─────────────────────────────────────────────────────────────────

@router.get(
    "/best",
    status_code=status.HTTP_200_OK,
    summary="Get the best active model",
    description="Return the currently active (best-performing) ML model.",
)
async def get_best_model(
    payload: dict = Depends(require_viewer),
    db: Session = Depends(get_db),
) -> dict:
    """Return information about the currently deployed best model."""
    from database.crud.crud import get_active_model
    model = get_active_model(db, model_type="ML")
    if not model:
        return {
            "status": "no_model",
            "message": "No trained model found. Please run /train first.",
        }
    return {
        "model_name": model.model_name,
        "version": model.version,
        "accuracy": model.accuracy,
        "f1_score": model.f1_score,
        "precision": model.precision,
        "recall": model.recall,
        "training_samples": model.training_samples,
        "trained_at": model.trained_at.isoformat(),
        "is_active": model.is_active,
    }


# ── GET /compare ──────────────────────────────────────────────────────────────

@router.get(
    "/compare",
    status_code=status.HTTP_200_OK,
    summary="Compare all model metrics",
    description="Return a comparison table of all registered ML models by performance.",
)
async def compare_models(
    payload: dict = Depends(require_viewer),
    db: Session = Depends(get_db),
) -> dict:
    """
    Return a ranked comparison of all registered ML models.
    Falls back to in-memory pipeline state if DB has no entries.
    """
    models = list_models(db, model_type="ML")

    if models:
        rows = sorted(
            [
                {
                    "Model": m.model_name.replace("_", " ").title(),
                    "Accuracy": round(m.accuracy or 0, 4),
                    "F1 Score": round(m.f1_score or 0, 4),
                    "Precision": round(m.precision or 0, 4),
                    "Recall": round(m.recall or 0, 4),
                    "Is Active": m.is_active,
                    "Trained At": m.trained_at.isoformat(),
                }
                for m in models
            ],
            key=lambda x: x["F1 Score"],
            reverse=True,
        )
        return {"comparison": rows, "source": "database"}

    # Fallback to in-memory evaluation results
    from machine_learning.pipelines.ml_pipeline import get_pipeline_state
    state = get_pipeline_state()
    eval_results = state.get("evaluation_results")

    if not eval_results:
        return {"comparison": [], "source": "none", "message": "No trained models found."}

    rows = sorted(
        [
            {
                "Model": name.replace("_", " ").title(),
                "Accuracy": res.get("accuracy", 0),
                "F1 Score": res.get("f1_macro", 0),
                "Precision": res.get("precision_macro", 0),
                "Recall": res.get("recall_macro", 0),
                "Is Active": name == state.get("best_model_name"),
                "Trained At": "In-memory",
            }
            for name, res in eval_results.items()
        ],
        key=lambda x: x["F1 Score"],
        reverse=True,
    )
    return {"comparison": rows, "source": "memory"}


# ── GET /status ───────────────────────────────────────────────────────────────

@router.get(
    "/status",
    status_code=status.HTTP_200_OK,
    summary="Check ML pipeline status",
    description="Check whether the ML pipeline is trained and ready for inference.",
)
async def get_pipeline_status(
    payload: dict = Depends(require_viewer),
) -> dict:
    """Return the current ML pipeline readiness status."""
    from machine_learning.pipelines.ml_pipeline import get_pipeline_state, is_pipeline_ready
    is_ready = is_pipeline_ready()
    state = get_pipeline_state()

    return {
        "is_ready": is_ready,
        "best_model": state.get("best_model_name", "N/A"),
        "available_models": state.get("available_models", []),
        "label_classes": state.get("label_classes", []),
        "message": (
            "Pipeline is ready for inference."
            if is_ready
            else "No trained model loaded. Please run POST /train to initialize."
        ),
    }
