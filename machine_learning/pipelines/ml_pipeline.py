"""
machine_learning/pipelines/ml_pipeline.py
==========================================
End-to-end Machine Learning pipeline orchestrator.

Orchestrates the complete ML workflow:
  1. Dataset loading / generation
  2. Text preprocessing & EDA
  3. TF-IDF feature extraction
  4. Multi-model training
  5. Evaluation & comparison
  6. Best model selection
  7. Model persistence & registry

This is the single entry point for all ML training operations.
Called from FastAPI endpoints, Streamlit UI, and CLI.

Author: Automated Legal Compliance Platform
Day: 1 — Machine Learning Foundation
"""

import os
import time
from typing import Dict, List, Optional, Tuple
from sqlalchemy.orm import Session

import numpy as np
import pandas as pd

from datasets.sample_data import (
    get_dataset_statistics,
    load_or_generate_dataset,
)
from machine_learning.classifiers.pii_classifier import (
    ALL_MODELS,
    MODEL_LOGISTIC,
    MODEL_RANDOM_FOREST,
    MODEL_SVM,
    PIIClassifier,
)
from machine_learning.evaluation.evaluator import ModelEvaluator
from machine_learning.preprocessing.text_preprocessor import TextPreprocessor
from utils.helpers import ensure_directory, write_json
from utils.logger import get_logger

from machine_learning.evaluation.feature_importance import export_feature_importance_report
from machine_learning.pipelines.optimizer import optimize_hyperparameters
from machine_learning.pipelines.model_registry import register_new_model_run
from database.database import get_db_context

logger = get_logger(__name__)


# ── Configuration ─────────────────────────────────────────────────────────────

def _get_config() -> Dict:
    """Load pipeline configuration from application settings."""
    try:
        from backend.config.settings import settings
        return {
            "dataset_path": settings.DATASET_PATH,
            "models_dir": settings.MODELS_DIR,
            "best_model_path": settings.BEST_MODEL_PATH,
            "max_features": settings.TFIDF_MAX_FEATURES,
            "test_size": settings.TEST_SIZE,
            "random_state": settings.RANDOM_STATE,
        }
    except Exception:
        base = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        return {
            "dataset_path": os.path.join(base, "datasets", "pii_dataset.csv"),
            "models_dir": os.path.join(base, "models"),
            "best_model_path": os.path.join(base, "models", "best_pii_classifier.pkl"),
            "max_features": 10000,
            "test_size": 0.2,
            "random_state": 42,
        }


# ── Pipeline State (module-level singleton) ───────────────────────────────────

_pipeline_state: Dict = {
    "classifier": None,
    "preprocessor": None,
    "evaluation_results": None,
    "best_model_name": None,
    "label_classes": None,
    "is_trained": False,
}


# ── Main Pipeline Functions ───────────────────────────────────────────────────

def run_training_pipeline(
    force_regenerate_dataset: bool = False,
    force_retrain: bool = False,
    optimize: bool = True,
    use_random_search: bool = False,
    db: Optional[Session] = None,
) -> Dict:
    """
    Execute the complete ML training pipeline end-to-end.

    Steps:
        1. Load or generate the PII dataset
        2. Preprocess text and split data
        3. Train all models (LR, RF, SVM, GB, XGB, LightGBM) with hyperparameter optimization
        4. Evaluate all models on the test set
        5. Select the best model and register it in the DB + local registry
        6. Export feature importance rankings and plots
        7. Return comprehensive results

    Args:
        force_regenerate_dataset: Regenerate the synthetic dataset.
        force_retrain:            Retrain even if saved models exist.
        optimize:                 If True, runs hyperparameter optimization.
        use_random_search:        If True, uses RandomizedSearchCV instead of GridSearchCV.
        db:                       Optional active database session.

    Returns:
        Dict: Complete pipeline results including metrics, best model info,
              and serializable evaluation data.
    """
    start_time = time.time()
    cfg = _get_config()

    logger.info("=" * 60)
    logger.info("  ML Training Pipeline — Starting (Day 2)")
    logger.info("=" * 60)

    # ── Context manager for database session if not provided ─────────────────
    db_ctx = None
    if db is None:
        db_ctx = get_db_context()
        active_db = db_ctx.__enter__()
    else:
        active_db = db

    try:
        # ── Step 1: Load Dataset ─────────────────────────────────────────────
        logger.info("[1/5] Loading dataset...")
        df = load_or_generate_dataset(
            cfg["dataset_path"], force_regenerate=force_regenerate_dataset
        )
        dataset_stats = get_dataset_statistics(df)
        logger.info(
            "Dataset: %d samples, %d classes",
            dataset_stats["total_samples"], dataset_stats["num_classes"]
        )

        # ── Step 2: Preprocess ───────────────────────────────────────────────
        logger.info("[2/5] Preprocessing text...")
        preprocessor = TextPreprocessor(
            remove_stopwords=True,
            preserve_pii_chars=True,
            test_size=cfg["test_size"],
            random_state=cfg["random_state"],
        )

        X_train, X_test, y_train_str, y_test_str, y_train_enc, y_test_enc = (
            preprocessor.fit_transform(df)
        )
        label_classes = preprocessor.get_label_classes()

        logger.info(
            "Split: train=%d | test=%d | classes=%d",
            len(X_train), len(X_test), len(label_classes)
        )

        # ── Step 3: Train and Optimize Models ────────────────────────────────
        logger.info("[3/5] Training and optimizing models: %s", ALL_MODELS)
        ensure_directory(cfg["models_dir"])

        classifier = PIIClassifier(
            max_features=cfg["max_features"],
            random_state=cfg["random_state"],
            models_dir=cfg["models_dir"],
        )
        classifier._label_classes = label_classes
        evaluator = ModelEvaluator(label_classes=label_classes)

        pipelines = {}
        best_params_dict = {}

        for model_name in ALL_MODELS:
            logger.info("Training model: %s...", model_name)
            model_train_start = time.time()
            pipeline = classifier._build_pipeline(model_name)

            if optimize:
                # 5-Fold Cross Validation optimization
                pipeline, best_params, best_score, cv_accuracy = optimize_hyperparameters(
                    model_name=model_name,
                    pipeline=pipeline,
                    X_train=X_train,
                    y_train=y_train_enc,
                    use_random_search=use_random_search,
                    random_state=cfg["random_state"],
                )
                best_params_dict[model_name] = best_params
            else:
                pipeline.fit(X_train, y_train_enc)
                best_params = {}
                best_params_dict[model_name] = {}

            # Store and persist model
            classifier._pipelines[model_name] = pipeline
            pipelines[model_name] = pipeline
            model_path = classifier.save_model(model_name)

            # Evaluate on test set
            metrics = evaluator.evaluate(pipeline, X_test, y_test_enc, model_name)

            # Register model run in DB and local registry
            try:
                register_new_model_run(
                    db=active_db,
                    model_name=model_name,
                    algorithm=model_name.replace("_", " ").title(),
                    training_time_seconds=time.time() - model_train_start,
                    accuracy=metrics["accuracy"],
                    precision=metrics["precision_macro"],
                    recall=metrics["recall_macro"],
                    f1_score=metrics["f1_macro"],
                    hyperparameters=best_params,
                    file_path=model_path,
                    vectorizer_path=None,
                    training_samples=int(len(X_train)),
                )
                active_db.commit()
            except Exception as db_exc:
                logger.warning("Could not register model %s in DB: %s", model_name, db_exc)
                active_db.rollback()

            # Export feature importance report
            try:
                export_feature_importance_report(
                    pipeline=pipeline,
                    model_name=model_name,
                    top_n=20
                )
            except Exception as fe_exc:
                logger.warning("Failed to export feature importance for %s: %s", model_name, fe_exc)

        # Set vectorizer in classifier
        if MODEL_LOGISTIC in classifier._pipelines:
            classifier._vectorizer = classifier._pipelines[MODEL_LOGISTIC].named_steps["tfidf"]

        # ── Step 4: Evaluate & Compare ───────────────────────────────────────
        logger.info("[4/5] Evaluating all models...")
        eval_results = evaluator.evaluate_all(pipelines, X_test, y_test_enc)

        # Print comparison summary
        comparison_table = evaluator.generate_comparison_table(eval_results)
        logger.info("Model Comparison:")
        for row in comparison_table:
            logger.info(
                "  %-25s Acc=%-8s F1=%-8s ROC-AUC=%s",
                row["Model"], row["Accuracy"], row["F1 (Macro)"], row["ROC-AUC"]
            )

        # ── Step 5: Select & Save Best Model ─────────────────────────────────
        logger.info("[5/5] Selecting best model...")
        best_model_name, best_f1 = evaluator.select_best_model(eval_results, metric="f1_macro")

        # Save best model to dedicated file
        best_model_path = cfg["best_model_path"]
        classifier.save_best_model(best_model_name, best_model_path)

        # Mark best model as active in DB
        try:
            from database.crud.crud import set_active_model
            set_active_model(active_db, best_model_name)
            active_db.commit()
        except Exception as db_exc:
            logger.warning("Could not set active model in DB: %s", db_exc)
            active_db.rollback()

        # ── Update Global State ───────────────────────────────────────────────
        _pipeline_state.update({
            "classifier": classifier,
            "preprocessor": preprocessor,
            "evaluation_results": eval_results,
            "best_model_name": best_model_name,
            "label_classes": label_classes,
            "is_trained": True,
        })

        # ── Save Results JSON ─────────────────────────────────────────────────
        results_path = os.path.join(cfg["models_dir"], "training_results.json")
        total_duration = time.time() - start_time
        model_paths = {name: os.path.join(cfg["models_dir"], f"{name}.pkl") for name in ALL_MODELS}

        results = {
            "status": "success",
            "best_model": best_model_name,
            "best_f1_score": round(best_f1, 4),
            "training_duration_seconds": round(total_duration, 2),
            "models_trained": ALL_MODELS,
            "model_paths": model_paths,
            "best_model_path": best_model_path,
            "dataset_stats": dataset_stats,
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "label_classes": label_classes,
            "evaluation_results": {
                name: {k: v for k, v in res.items() if k != "confusion_matrix"}
                for name, res in eval_results.items()
            },
            "comparison_table": comparison_table,
        }

        write_json(results_path, results)
        logger.info("Training results saved: %s", results_path)

        logger.info("=" * 60)
        logger.info("  Pipeline Complete | Best: %s | F1=%.4f | Time=%.1fs",
                    best_model_name, best_f1, total_duration)
        logger.info("=" * 60)

        return results

    finally:
        if db_ctx is not None:
            db_ctx.__exit__(None, None, None)


def load_trained_pipeline() -> bool:
    """
    Load the best trained model from disk into the pipeline state.

    Returns:
        bool: True if models were successfully loaded, False otherwise.
    """
    cfg = _get_config()
    best_model_path = cfg["best_model_path"]

    if not os.path.exists(best_model_path):
        logger.warning("No trained model found at: %s", best_model_path)
        return False

    try:
        classifier = PIIClassifier(
            models_dir=cfg["models_dir"],
            random_state=cfg["random_state"],
        )
        classifier.load_best_model(best_model_path)
        label_classes = classifier.get_label_classes()

        preprocessor = TextPreprocessor(
            random_state=cfg["random_state"],
            test_size=cfg["test_size"],
        )

        _pipeline_state.update({
            "classifier": classifier,
            "preprocessor": preprocessor,
            "label_classes": label_classes,
            "is_trained": True,
        })
        logger.info("Trained pipeline loaded from: %s", best_model_path)
        return True

    except Exception as exc:
        logger.error("Failed to load trained pipeline: %s", exc)
        return False


def predict_text(
    text: str,
    model_name: Optional[str] = None,
) -> Dict:
    """
    Predict the PII class for a single text string.

    If no model is loaded, attempts to load the best model from disk.

    Args:
        text:       Input text string.
        model_name: Specific model to use (optional).

    Returns:
        Dict: Prediction result with label, confidence, and probabilities.

    Raises:
        RuntimeError: If no trained model is available.
    """
    if not _pipeline_state["is_trained"]:
        if not load_trained_pipeline():
            raise RuntimeError(
                "No trained model available. Run the training pipeline first."
            )

    preprocessor: TextPreprocessor = _pipeline_state["preprocessor"]
    classifier: PIIClassifier = _pipeline_state["classifier"]

    # Preprocess the text
    clean_text = preprocessor.process_text(text)

    # Predict
    result = classifier.predict(clean_text, model_name=model_name)
    return result


def predict_sentences(
    text: str,
    model_name: Optional[str] = None,
) -> List[Dict]:
    """
    Split text into sentences and predict PII for each sentence.

    Useful for document-level scanning where each sentence may contain
    different PII types.

    Args:
        text:       Full document text.
        model_name: Specific model to use.

    Returns:
        List[Dict]: Per-sentence prediction results.
    """
    # Simple sentence splitting (advanced NER added in Day 5)
    sentences = [s.strip() for s in text.replace("\n", ". ").split(".") if len(s.strip()) > 10]

    if not sentences:
        return [predict_text(text, model_name)]

    if not _pipeline_state["is_trained"]:
        if not load_trained_pipeline():
            raise RuntimeError("No trained model available.")

    preprocessor: TextPreprocessor = _pipeline_state["preprocessor"]
    classifier: PIIClassifier = _pipeline_state["classifier"]

    cleaned = [preprocessor.process_text(s) for s in sentences]

    # Filter empty sentences after preprocessing
    valid = [(s, c) for s, c in zip(sentences, cleaned) if c.strip()]
    if not valid:
        return []

    original_sentences, clean_sentences = zip(*valid)
    batch_results = classifier.predict_batch(list(clean_sentences), model_name)

    output = []
    for original, result in zip(original_sentences, batch_results):
        result["original_text"] = original
        output.append(result)

    return output


def is_pipeline_ready() -> bool:
    """Check if the ML pipeline is trained and ready for inference."""
    return bool(_pipeline_state["is_trained"])


def get_pipeline_state() -> Dict:
    """Return a serializable snapshot of the current pipeline state."""
    state = {
        "is_trained": _pipeline_state["is_trained"],
        "label_classes": _pipeline_state.get("label_classes", []),
        "best_model_name": _pipeline_state.get("best_model_name", "N/A"),
        "available_models": (
            _pipeline_state["classifier"].get_available_models()
            if _pipeline_state["classifier"]
            else []
        ),
        "evaluation_results": _pipeline_state.get("evaluation_results"),
    }
    return state


# ── CLI Entry Point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    results = run_training_pipeline(force_regenerate_dataset=True, force_retrain=True)
    print(f"\nTraining complete!")
    print(f"Best model: {results['best_model']} (F1={results['best_f1_score']:.4f})")
    print(f"Duration  : {results['training_duration_seconds']:.1f}s")
