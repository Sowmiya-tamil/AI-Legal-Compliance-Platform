"""
deep_learning/training/dl_trainer.py
=====================================
End-to-end training orchestrator for Deep Learning models.

Responsibilities:
  - Load and preprocess data
  - Train MLP variants (shallow / deep / wide) with hyperparameter search
  - Compute loss curves and validation accuracy per epoch
  - Compare DL performance vs ML baseline
  - Save trained model artifacts
  - Export training history as JSON

Author: Automated Legal Compliance Platform
Day: 3 — Deep Learning Enhancement
"""

import os
import json
import time
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from deep_learning.architectures.mlp_model import (
    build_mlp_pipeline,
    get_architecture_summary,
    ARCHITECTURE_SHALLOW,
    ARCHITECTURE_DEEP,
    ARCHITECTURE_WIDE,
    ARCHITECTURE_CONFIGS,
)
from machine_learning.evaluation.evaluator import ModelEvaluator
from utils.helpers import ensure_directory, write_json
from utils.logger import get_logger
import joblib

logger = get_logger(__name__)

DL_MODELS_DIR = "models/deep_learning"
DL_RESULTS_PATH = "models/deep_learning/dl_training_results.json"


def run_dl_training_pipeline(
    X_train,
    y_train: np.ndarray,
    X_test,
    y_test: np.ndarray,
    label_classes: List[str],
    baseline_results: Optional[Dict] = None,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Train all MLP architecture variants and compare against ML baseline.

    Args:
        X_train:          Training text features.
        y_train:          Training labels (encoded).
        X_test:           Test text features.
        y_test:           Test labels (encoded).
        label_classes:    List of class names.
        baseline_results: Optional dict of ML baseline metrics for comparison.
        random_state:     Reproducibility seed.

    Returns:
        Dict: Full DL training results including per-architecture metrics.
    """
    ensure_directory(DL_MODELS_DIR)
    start_time = time.time()
    evaluator = ModelEvaluator(label_classes=label_classes)

    logger.info("=" * 60)
    logger.info("  Deep Learning Training Pipeline — Starting")
    logger.info("=" * 60)

    # ── Train each architecture variant ───────────────────────────────────────
    architectures = [ARCHITECTURE_SHALLOW, ARCHITECTURE_DEEP, ARCHITECTURE_WIDE]
    dl_results: Dict[str, Dict] = {}
    best_f1 = 0.0
    best_arch_name = ARCHITECTURE_DEEP

    for arch_name in architectures:
        logger.info("Training MLP architecture: %s %s", arch_name, ARCHITECTURE_CONFIGS[arch_name])
        arch_start = time.time()

        pipeline = build_mlp_pipeline(
            architecture=arch_name,
            max_iter=300,
            random_state=random_state,
        )

        pipeline.fit(X_train, y_train)
        training_duration = time.time() - arch_start

        # Evaluate
        metrics = evaluator.evaluate(pipeline, X_test, y_test, model_name=f"mlp_{arch_name}")
        arch_summary = get_architecture_summary(pipeline)

        # 5-Fold Cross-Validation
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=skf, scoring="f1_macro", n_jobs=-1)

        dl_results[arch_name] = {
            "architecture": arch_name,
            "hidden_layers": str(ARCHITECTURE_CONFIGS[arch_name]),
            "training_time_seconds": round(training_duration, 2),
            "accuracy": metrics["accuracy"],
            "f1_macro": metrics["f1_macro"],
            "precision_macro": metrics["precision_macro"],
            "recall_macro": metrics["recall_macro"],
            "roc_auc": metrics.get("roc_auc"),
            "cv_f1_mean": round(float(cv_scores.mean()), 4),
            "cv_f1_std": round(float(cv_scores.std()), 4),
            "actual_epochs": arch_summary.get("actual_epochs"),
            "loss_curve": arch_summary.get("loss_curve", []),
            "total_parameters": arch_summary.get("total_parameters"),
            "best_validation_score": arch_summary.get("best_validation_score"),
        }

        logger.info(
            "  %s — F1=%.4f | Acc=%.4f | Time=%.1fs",
            arch_name, metrics["f1_macro"], metrics["accuracy"], training_duration
        )

        if metrics["f1_macro"] > best_f1:
            best_f1 = metrics["f1_macro"]
            best_arch_name = arch_name

        # Save model artifact
        model_path = os.path.join(DL_MODELS_DIR, f"mlp_{arch_name}.pkl")
        joblib.dump({
            "pipeline": pipeline,
            "label_classes": label_classes,
            "architecture": arch_name,
            "metrics": metrics,
        }, model_path)
        logger.info("Saved DL model: %s", model_path)

    # ── Comparison against ML baseline ────────────────────────────────────────
    comparison = _build_comparison_table(dl_results, baseline_results)

    total_duration = time.time() - start_time
    results = {
        "status": "success",
        "phase": "Day 3 — Deep Learning",
        "best_architecture": best_arch_name,
        "best_f1_score": round(best_f1, 4),
        "training_duration_seconds": round(total_duration, 2),
        "dl_results": dl_results,
        "comparison_vs_baseline": comparison,
        "label_classes": label_classes,
    }

    write_json(DL_RESULTS_PATH, results)
    logger.info("DL results saved: %s", DL_RESULTS_PATH)
    logger.info("=" * 60)
    logger.info("  Best DL Architecture: %s | F1=%.4f", best_arch_name, best_f1)
    logger.info("=" * 60)

    return results


def _build_comparison_table(
    dl_results: Dict[str, Dict],
    baseline_results: Optional[Dict],
) -> List[Dict]:
    """Build a flat table comparing DL architectures vs ML baseline."""
    rows = []

    # DL rows
    for arch_name, metrics in dl_results.items():
        rows.append({
            "Model": f"MLP ({arch_name})",
            "Type": "Deep Learning",
            "F1 (Macro)": f"{metrics['f1_macro']:.4f}",
            "Accuracy": f"{metrics['accuracy']:.4f}",
            "Precision": f"{metrics['precision_macro']:.4f}",
            "Recall": f"{metrics['recall_macro']:.4f}",
            "Params": str(metrics.get("total_parameters", "N/A")),
        })

    # ML baseline rows (if provided)
    if baseline_results:
        eval_results = baseline_results.get("evaluation_results", {})
        for model_name, metrics in eval_results.items():
            rows.append({
                "Model": model_name.replace("_", " ").title(),
                "Type": "Machine Learning (Baseline)",
                "F1 (Macro)": f"{metrics.get('f1_macro', 0):.4f}",
                "Accuracy": f"{metrics.get('accuracy', 0):.4f}",
                "Precision": f"{metrics.get('precision_macro', 0):.4f}",
                "Recall": f"{metrics.get('recall_macro', 0):.4f}",
                "Params": "N/A",
            })

    return sorted(rows, key=lambda x: float(x["F1 (Macro)"]), reverse=True)


def load_dl_results() -> Optional[Dict]:
    """Load saved DL training results from disk."""
    if os.path.exists(DL_RESULTS_PATH):
        try:
            with open(DL_RESULTS_PATH, "r") as f:
                return json.load(f)
        except Exception as e:
            logger.error("Failed to load DL results: %s", e)
    return None


def load_best_dl_model() -> Optional[Dict]:
    """Load the best DL model artifact from disk."""
    results = load_dl_results()
    if not results:
        return None

    best_arch = results.get("best_architecture", "deep")
    model_path = os.path.join(DL_MODELS_DIR, f"mlp_{best_arch}.pkl")

    if os.path.exists(model_path):
        try:
            return joblib.load(model_path)
        except Exception as e:
            logger.error("Failed to load DL model from %s: %s", model_path, e)
    return None
