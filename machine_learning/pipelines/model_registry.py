"""
machine_learning/pipelines/model_registry.py
=============================================
Manages model versioning, registry, and metadata tracking.

Saves training runs, parameters, duration, and metrics to both:
  1. Local JSON registry (models/model_registry.json)
  2. Database (model_registry table)

Author: Automated Legal Compliance Platform
Day: 2 — Ensemble Learning & Optimization
"""

import os
import json
from datetime import datetime, timezone
from typing import Dict, List, Any, Optional
from sqlalchemy.orm import Session

from database.crud import crud
from database.models.models import ModelRegistry
from utils.logger import get_logger

logger = get_logger(__name__)

REGISTRY_JSON_FILE = "models/model_registry.json"


def _load_local_registry() -> List[Dict[str, Any]]:
    """Load the local model registry from the JSON file."""
    if not os.path.exists(REGISTRY_JSON_FILE):
        return []
    try:
        with open(REGISTRY_JSON_FILE, "r") as f:
            return json.load(f)
    except Exception as e:
        logger.error("Failed to load local model registry JSON: %s", e)
        return []


def _save_local_registry(registry: List[Dict[str, Any]]) -> None:
    """Save the local model registry to the JSON file."""
    try:
        os.makedirs(os.path.dirname(REGISTRY_JSON_FILE), exist_ok=True)
        with open(REGISTRY_JSON_FILE, "w") as f:
            json.dump(registry, f, indent=4, default=str)
    except Exception as e:
        logger.error("Failed to save local model registry JSON: %s", e)


def register_new_model_run(
    db: Session,
    model_name: str,
    algorithm: str,
    training_time_seconds: float,
    accuracy: float,
    precision: float,
    recall: float,
    f1_score: float,
    hyperparameters: Dict[str, Any],
    file_path: str,
    vectorizer_path: Optional[str] = None,
    training_samples: int = 0,
) -> ModelRegistry:
    """
    Register a newly trained model run in both database and local JSON registry.
    Automatically increments version number (1.0.X).

    Args:
        db: Database session.
        model_name: Base identifier (e.g. 'xgboost').
        algorithm: Human readable algorithm name.
        training_time_seconds: Training duration.
        accuracy: Classification accuracy.
        precision: Macro precision.
        recall: Macro recall.
        f1_score: Macro F1-score.
        hyperparameters: Dictionary of hyperparameters.
        file_path: Path to serialized model .pkl file.
        vectorizer_path: Path to the TF-IDF vectorizer (if separate).
        training_samples: Total training sample count.

    Returns:
        ModelRegistry: The database record.
    """
    # 1. Determine version number by counting existing models of same name
    existing_models = crud.list_models(db)
    same_name_count = sum(1 for m in existing_models if m.model_name == model_name)
    version = f"1.0.{same_name_count + 1}"

    # 2. Add to database registry
    db_record = crud.register_model(
        db=db,
        model_name=model_name,
        model_type="ML",
        version=version,
        file_path=file_path,
        vectorizer_path=vectorizer_path,
        accuracy=accuracy,
        f1_score=f1_score,
        precision=precision,
        recall=recall,
        hyperparameters=hyperparameters,
        training_samples=training_samples,
    )

    # 3. Add to local JSON registry
    run_entry = {
        "model_name": model_name,
        "algorithm": algorithm,
        "version": version,
        "training_time_seconds": round(training_time_seconds, 2),
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1_score, 4),
        "hyperparameters": hyperparameters,
        "file_path": file_path,
        "vectorizer_path": vectorizer_path,
        "training_samples": training_samples,
        "training_date": datetime.now(timezone.utc).isoformat(),
        "is_active": False,
    }

    local_reg = _load_local_registry()
    local_reg.append(run_entry)
    _save_local_registry(local_reg)

    logger.info("Successfully registered model run: %s v%s in local JSON & DB", model_name, version)
    return db_record


def get_local_registry_history() -> List[Dict[str, Any]]:
    """Get complete list of runs registered in the local JSON file."""
    return _load_local_registry()


def clean_local_registry() -> None:
    """Clear all runs in the local JSON registry file."""
    _save_local_registry([])
