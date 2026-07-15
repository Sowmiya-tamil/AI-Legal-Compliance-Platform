"""
machine_learning/pipelines/optimizer.py
========================================
Hyperparameter optimization using GridSearchCV and RandomizedSearchCV.

Provides 5-Fold Cross Validation optimization for:
  - Logistic Regression
  - Random Forest
  - SVM (LinearSVC wrapped in CalibratedClassifierCV)
  - Gradient Boosting
  - XGBoost
  - LightGBM

Author: Automated Legal Compliance Platform
Day: 2 — Ensemble Learning & Optimization
"""

from typing import Dict, Any, Tuple
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import Pipeline
import numpy as np

from machine_learning.classifiers.pii_classifier import (
    MODEL_LOGISTIC,
    MODEL_RANDOM_FOREST,
    MODEL_SVM,
    MODEL_GB,
    MODEL_XGB,
    MODEL_LGBM,
    MODEL_MLP,
)
from utils.logger import get_logger

logger = get_logger(__name__)

# Define hyperparameter search spaces for pipelines (prefixed with classifier__)
PARAM_GRIDS: Dict[str, Dict[str, Any]] = {
    MODEL_LOGISTIC: {
        "classifier__C": [1.0, 5.0, 10.0],
    },
    MODEL_RANDOM_FOREST: {
        "classifier__n_estimators": [50, 100],
        "classifier__max_depth": [15, 30],
    },
    MODEL_SVM: {
        # Note: SVM is CalibratedClassifierCV wrapping LinearSVC.
        # To tune the base LinearSVC parameters, we target base_estimator (or estimator in newer scikit-learn).
        # CalibratedClassifierCV properties depend on sklearn version. In newer versions, it is 'estimator__C'.
        # Let's support both 'estimator__C' and 'base_estimator__C' to be safe.
        "classifier__estimator__C": [0.1, 1.0, 10.0],
    },
    MODEL_GB: {
        "classifier__n_estimators": [50, 100],
        "classifier__learning_rate": [0.05, 0.1],
    },
    MODEL_XGB: {
        "classifier__n_estimators": [50, 100],
        "classifier__learning_rate": [0.05, 0.1],
        "classifier__max_depth": [3, 5],
    },
    MODEL_LGBM: {
        "classifier__n_estimators": [50, 100],
        "classifier__learning_rate": [0.05, 0.1],
        "classifier__max_depth": [3, 5],
    },
    MODEL_MLP: {
        "classifier__hidden_layer_sizes": [(64, 32), (128, 64)],
        "classifier__alpha": [0.0001, 0.001],
    },
}

# Add fallback for compatibility with older scikit-learn versions where base_estimator is used
# instead of estimator in CalibratedClassifierCV.
PARAM_GRIDS_FALLBACK = {
    **PARAM_GRIDS,
    MODEL_SVM: {
        "classifier__base_estimator__C": [0.1, 1.0, 10.0],
    }
}


def optimize_hyperparameters(
    model_name: str,
    pipeline: Pipeline,
    X_train: np.ndarray,
    y_train: np.ndarray,
    use_random_search: bool = False,
    n_iter: int = 4,
    cv: int = 5,
    random_state: int = 42,
) -> Tuple[Pipeline, Dict[str, Any], float, float]:
    """
    Run hyperparameter optimization on a model pipeline using 5-Fold Cross Validation.

    Args:
        model_name: Name of the model (key in PARAM_GRIDS).
        pipeline: Untrained sklearn Pipeline.
        X_train: Training text feature array (strings).
        y_train: Training labels.
        use_random_search: If True, uses RandomizedSearchCV instead of GridSearchCV.
        n_iter: Number of iterations for RandomizedSearchCV.
        cv: Cross validation folds (default: 5).
        random_state: Random state for reproducibility.

    Returns:
        Tuple: (best_pipeline, best_params, best_score, cv_accuracy)
    """
    logger.info("Running hyperparameter optimization for %s...", model_name)

    # Detect if we should use fallback for SVM
    param_grid = PARAM_GRIDS.get(model_name, {})
    if model_name == MODEL_SVM:
        # Check if CalibratedClassifierCV has base_estimator or estimator attribute
        classifier = pipeline.named_steps["classifier"]
        if hasattr(classifier, "base_estimator") and not hasattr(classifier, "estimator"):
            param_grid = PARAM_GRIDS_FALLBACK[MODEL_SVM]
            logger.info("Using legacy SVM parameter grid (base_estimator).")

    if not param_grid:
        logger.warning("No param grid defined for %s. Fitting with defaults.", model_name)
        pipeline.fit(X_train, y_train)
        return pipeline, {}, 1.0, 1.0

    if use_random_search:
        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=param_grid,
            n_iter=n_iter,
            cv=cv,
            scoring="f1_macro",
            n_jobs=-1,
            random_state=random_state,
        )
    else:
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            cv=cv,
            scoring="f1_macro",
            n_jobs=-1,
        )

    search.fit(X_train, y_train)

    best_pipeline = search.best_estimator_
    best_params = search.best_params_
    best_score = search.best_score_

    # Get mean test score for the best index
    cv_accuracy = best_score
    logger.info(
        "Optimization complete for %s. Best F1-Macro: %.4f. Best Params: %s",
        model_name, best_score, best_params
    )

    return best_pipeline, best_params, best_score, cv_accuracy
