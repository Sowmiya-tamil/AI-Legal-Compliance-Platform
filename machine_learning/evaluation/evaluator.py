"""
machine_learning/evaluation/evaluator.py
=========================================
Comprehensive model evaluation for multi-class PII classification.

Metrics computed:
  - Accuracy, Precision (macro/weighted), Recall (macro/weighted)
  - F1 Score (macro/weighted)
  - Confusion Matrix
  - Classification Report (per-class)
  - ROC-AUC (one-vs-rest, macro)
  - Cross-validation scores

All results are returned as serializable dictionaries suitable for
API responses, database storage, and Streamlit visualization.

Author: Automated Legal Compliance Platform
Day: 1 — Machine Learning Foundation
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from utils.logger import get_logger

logger = get_logger(__name__)


class ModelEvaluator:
    """
    Comprehensive model evaluator for multi-class text classification.

    Computes all standard ML classification metrics and returns
    serializable results for API responses and Streamlit dashboards.

    Example:
        >>> evaluator = ModelEvaluator(label_classes=classes)
        >>> results = evaluator.evaluate(pipeline, X_test, y_test_encoded)
    """

    def __init__(self, label_classes: List[str]) -> None:
        """
        Initialize the evaluator.

        Args:
            label_classes: Ordered list of class name strings.
                           Must match the encoding used during training.
        """
        self.label_classes = label_classes
        self.num_classes = len(label_classes)

    def evaluate(
        self,
        pipeline: Pipeline,
        X_test,
        y_test: np.ndarray,
        model_name: str = "model",
    ) -> Dict:
        """
        Compute all evaluation metrics for a trained pipeline on the test set.

        Args:
            pipeline:   Fitted sklearn Pipeline (TF-IDF + classifier).
            X_test:     Test text data (Series or list of strings).
            y_test:     Integer-encoded true labels.
            model_name: Display name of the model being evaluated.

        Returns:
            Dict: Complete evaluation results with the following keys:
                  model_name, accuracy, precision_macro, precision_weighted,
                  recall_macro, recall_weighted, f1_macro, f1_weighted,
                  roc_auc, confusion_matrix, classification_report,
                  per_class_metrics.
        """
        logger.info("Evaluating model: %s on %d test samples...", model_name, len(y_test))

        y_pred = pipeline.predict(X_test)
        y_proba = None

        try:
            y_proba = pipeline.predict_proba(X_test)
        except Exception:
            logger.debug("predict_proba not available for %s; skipping ROC-AUC.", model_name)

        # ── Core Metrics ─────────────────────────────────────────────────────
        accuracy = float(accuracy_score(y_test, y_pred))

        precision_macro = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
        precision_weighted = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))

        recall_macro = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
        recall_weighted = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))

        f1_macro = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
        f1_weighted = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

        # ── ROC-AUC (OvR) ────────────────────────────────────────────────────
        roc_auc = None
        if y_proba is not None:
            try:
                roc_auc = float(
                    roc_auc_score(y_test, y_proba, multi_class="ovr", average="macro")
                )
            except Exception as exc:
                logger.warning("ROC-AUC computation failed: %s", exc)

        # ── Confusion Matrix ──────────────────────────────────────────────────
        cm = confusion_matrix(y_test, y_pred)
        cm_list = cm.tolist()

        # ── Classification Report ─────────────────────────────────────────────
        cls_report_dict = classification_report(
            y_test, y_pred,
            target_names=self.label_classes,
            output_dict=True,
            zero_division=0,
        )

        # ── Per-Class Metrics ────────────────────────────────────────────────
        per_class = {}
        for i, cls_name in enumerate(self.label_classes):
            if cls_name in cls_report_dict:
                per_class[cls_name] = {
                    "precision": round(cls_report_dict[cls_name].get("precision", 0.0), 4),
                    "recall": round(cls_report_dict[cls_name].get("recall", 0.0), 4),
                    "f1_score": round(cls_report_dict[cls_name].get("f1-score", 0.0), 4),
                    "support": int(cls_report_dict[cls_name].get("support", 0)),
                }

        results = {
            "model_name": model_name,
            "test_samples": int(len(y_test)),
            "accuracy": round(accuracy, 4),
            "precision_macro": round(precision_macro, 4),
            "precision_weighted": round(precision_weighted, 4),
            "recall_macro": round(recall_macro, 4),
            "recall_weighted": round(recall_weighted, 4),
            "f1_macro": round(f1_macro, 4),
            "f1_weighted": round(f1_weighted, 4),
            "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
            "confusion_matrix": cm_list,
            "classification_report": cls_report_dict,
            "per_class_metrics": per_class,
        }

        logger.info(
            "Evaluation complete: %s | Acc=%.4f | F1(macro)=%.4f | ROC-AUC=%s",
            model_name, accuracy, f1_macro,
            f"{roc_auc:.4f}" if roc_auc else "N/A"
        )
        return results

    def evaluate_all(
        self,
        pipelines: Dict[str, Pipeline],
        X_test,
        y_test: np.ndarray,
    ) -> Dict[str, Dict]:
        """
        Evaluate all provided model pipelines on the same test set.

        Args:
            pipelines: Dict of {model_name: fitted_pipeline}.
            X_test:    Test text data.
            y_test:    Integer-encoded true labels.

        Returns:
            Dict[str, Dict]: Evaluation results keyed by model name.
        """
        all_results = {}
        for model_name, pipeline in pipelines.items():
            all_results[model_name] = self.evaluate(pipeline, X_test, y_test, model_name)
        return all_results

    def select_best_model(
        self,
        evaluation_results: Dict[str, Dict],
        metric: str = "f1_macro",
    ) -> Tuple[str, float]:
        """
        Select the best model based on a specified evaluation metric.

        Args:
            evaluation_results: Dict of evaluation results from evaluate_all().
            metric:             Metric name to optimize (default: 'f1_macro').

        Returns:
            Tuple[str, float]: (best_model_name, best_score).

        Raises:
            ValueError: If no results or metric is invalid.
        """
        if not evaluation_results:
            raise ValueError("No evaluation results provided.")

        scores = {}
        for model_name, results in evaluation_results.items():
            score = results.get(metric)
            if score is None:
                logger.warning("Metric '%s' not found for model '%s'.", metric, model_name)
                score = 0.0
            scores[model_name] = float(score)

        best_model = max(scores, key=scores.get)
        best_score = scores[best_model]

        logger.info(
            "Best model by %s: %s (score=%.4f)",
            metric, best_model, best_score
        )
        return best_model, best_score

    def cross_validate(
        self,
        pipeline: Pipeline,
        X,
        y: np.ndarray,
        cv: int = 5,
        scoring: str = "f1_macro",
    ) -> Dict:
        """
        Perform stratified k-fold cross-validation on the given pipeline.

        Args:
            pipeline: Sklearn Pipeline to evaluate.
            X:        Full text dataset.
            y:        Full integer-encoded labels.
            cv:       Number of cross-validation folds.
            scoring:  Scoring metric string.

        Returns:
            Dict: {scores, mean, std, cv_folds, scoring}.
        """
        logger.info("Running %d-fold cross-validation (metric=%s)...", cv, scoring)

        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
        scores = cross_val_score(
            pipeline, X, y, cv=skf, scoring=scoring, n_jobs=-1
        )

        result = {
            "cv_folds": cv,
            "scoring": scoring,
            "scores": [round(float(s), 4) for s in scores],
            "mean": round(float(scores.mean()), 4),
            "std": round(float(scores.std()), 4),
        }

        logger.info(
            "Cross-validation: mean=%.4f ± %.4f",
            result["mean"], result["std"]
        )
        return result

    def generate_comparison_table(
        self, evaluation_results: Dict[str, Dict]
    ) -> List[Dict]:
        """
        Build a flat comparison table suitable for Streamlit DataFrames.

        Args:
            evaluation_results: Dict of evaluation results from evaluate_all().

        Returns:
            List[Dict]: List of metric rows, one per model.
        """
        rows = []
        for model_name, results in evaluation_results.items():
            rows.append({
                "Model": model_name.replace("_", " ").title(),
                "Accuracy": f"{results.get('accuracy', 0):.4f}",
                "F1 (Macro)": f"{results.get('f1_macro', 0):.4f}",
                "F1 (Weighted)": f"{results.get('f1_weighted', 0):.4f}",
                "Precision": f"{results.get('precision_macro', 0):.4f}",
                "Recall": f"{results.get('recall_macro', 0):.4f}",
                "ROC-AUC": f"{results.get('roc_auc', 0) or 0:.4f}",
                "Test Samples": results.get("test_samples", 0),
            })
        return sorted(rows, key=lambda x: x["F1 (Macro)"], reverse=True)

    def compute_error_analysis(
        self,
        pipeline: Pipeline,
        X_test,
        y_test: np.ndarray,
        top_n: int = 10,
    ) -> List[Dict]:
        """
        Identify and return the top misclassified examples.

        Args:
            pipeline: Fitted model pipeline.
            X_test:   Test text data.
            y_test:   True integer-encoded labels.
            top_n:    Number of error samples to return.

        Returns:
            List[Dict]: Misclassified samples with true and predicted labels.
        """
        X_test_list = list(X_test) if hasattr(X_test, "__iter__") else X_test
        y_pred = pipeline.predict(X_test)

        errors = []
        for i, (text, true_label, pred_label) in enumerate(
            zip(X_test_list, y_test, y_pred)
        ):
            if true_label != pred_label:
                errors.append({
                    "index": i,
                    "text": str(text)[:200],
                    "true_label": self.label_classes[int(true_label)] if self.label_classes else str(true_label),
                    "predicted_label": self.label_classes[int(pred_label)] if self.label_classes else str(pred_label),
                })

        logger.info(
            "Error analysis: %d misclassifications found (total test=%d, error_rate=%.2f%%)",
            len(errors), len(y_test),
            len(errors) / len(y_test) * 100 if len(y_test) > 0 else 0
        )
        return errors[:top_n]
