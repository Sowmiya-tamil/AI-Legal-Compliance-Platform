"""
machine_learning/evaluation/feature_importance.py
===================================================
Calculates, ranks, visualizes, and exports feature importances for all models.

Supports:
  - Tree-based models (Random Forest, Gradient Boosting, XGBoost, LightGBM)
    via model.feature_importances_
  - Linear models (Logistic Regression, Calibrated LinearSVC)
    via average absolute coefficients (coef_)

Outputs:
  - CSV report containing feature ranking and score (reports/feature_importance_<model>.csv)
  - Plotly HTML plot (reports/feature_importance_<model>.html)
  - Matplotlib PNG plot (reports/feature_importance_<model>.png)

Author: Automated Legal Compliance Platform
Day: 2 — Ensemble Learning & Optimization
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from typing import List, Tuple, Dict, Any
from sklearn.pipeline import Pipeline

from utils.logger import get_logger

logger = get_logger(__name__)


def extract_feature_importances(
    pipeline: Pipeline,
    model_name: str,
    top_n: int = 50,
) -> List[Dict[str, Any]]:
    """
    Extract features and their importance scores or coefficient weights.

    Args:
        pipeline: Fitted sklearn Pipeline.
        model_name: Name of the model.
        top_n: Number of top features to return.

    Returns:
        List[Dict[str, Any]]: List of dicts with 'rank', 'feature', 'importance'.
    """
    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["classifier"]
    feature_names = vectorizer.get_feature_names_out()

    importances = None

    # Case 1: Tree-based models with feature_importances_
    if hasattr(classifier, "feature_importances_"):
        importances = classifier.feature_importances_

    # Case 2: Logistic Regression (direct coef_)
    elif hasattr(classifier, "coef_"):
        # Take mean of absolute coefficients across all classes
        importances = np.mean(np.abs(classifier.coef_), axis=0)

    # Case 3: Calibrated SVM (LinearSVC)
    elif hasattr(classifier, "calibrated_classifiers_") and len(classifier.calibrated_classifiers_) > 0:
        try:
            coefs = []
            for cal_clf in classifier.calibrated_classifiers_:
                # LinearSVC is in the estimator attribute
                est = cal_clf.estimator
                if hasattr(est, "coef_"):
                    # For sparse coef_, convert to array
                    c = est.coef_.toarray() if hasattr(est.coef_, "toarray") else est.coef_
                    coefs.append(np.abs(c))
            if coefs:
                # Shape is (n_calibrators, n_classes, n_features)
                mean_abs_coef = np.mean(coefs, axis=0)  # (n_classes, n_features)
                importances = np.mean(mean_abs_coef, axis=0)  # (n_features,)
        except Exception as e:
            logger.warning("Failed to extract SVM coefficients: %s", e)

    # Fallback if no importances or coef_ found
    if importances is None:
        logger.warning("Model %s does not support feature importance/coefficients extraction.", model_name)
        return []

    # Ensure importances match feature_names length
    if len(importances) != len(feature_names):
        logger.warning("Importance vector length mismatch for %s. Padding/truncating.", model_name)
        if len(importances) < len(feature_names):
            importances = np.pad(importances, (0, len(feature_names) - len(importances)))
        else:
            importances = importances[:len(feature_names)]

    sorted_idx = np.argsort(importances)[::-1]
    
    results = []
    for rank, idx in enumerate(sorted_idx[:top_n], 1):
        results.append({
            "rank": rank,
            "feature": str(feature_names[idx]),
            "importance": float(importances[idx]),
        })

    return results


def export_feature_importance_report(
    pipeline: Pipeline,
    model_name: str,
    reports_dir: str = "reports",
    top_n: int = 20,
) -> Dict[str, str]:
    """
    Generate plots and tables for feature importances and save them to the reports directory.

    Args:
        pipeline: Fitted sklearn Pipeline.
        model_name: Name of the model.
        reports_dir: Output directory path.
        top_n: Number of top features to include in visualization.

    Returns:
        Dict[str, str]: Dict mapping file types to their saved file paths.
    """
    os.makedirs(reports_dir, exist_ok=True)
    
    importance_data = extract_feature_importances(pipeline, model_name, top_n=100)
    if not importance_data:
        return {}

    df = pd.DataFrame(importance_data)
    df_top = df.head(top_n).copy()

    # File paths
    csv_path = os.path.join(reports_dir, f"feature_importance_{model_name}.csv")
    png_path = os.path.join(reports_dir, f"feature_importance_{model_name}.png")
    html_path = os.path.join(reports_dir, f"feature_importance_{model_name}.html")

    # 1. Save CSV
    df.to_csv(csv_path, index=False)

    # 2. Save Matplotlib PNG
    try:
        plt.figure(figsize=(10, 6))
        sns.barplot(
            data=df_top,
            x="importance",
            y="feature",
            palette="viridis",
            hue="feature",
            legend=False
        )
        plt.title(f"Top {top_n} Features - {model_name.replace('_', ' ').title()}")
        plt.xlabel("Importance Score")
        plt.ylabel("Feature Token")
        plt.tight_layout()
        plt.savefig(png_path, dpi=300)
        plt.close()
    except Exception as e:
        logger.error("Failed to generate matplotlib feature importance plot: %s", e)

    # 3. Save Plotly HTML
    try:
        fig = px.bar(
            df_top,
            x="importance",
            y="feature",
            orientation="h",
            title=f"Top {top_n} Features - {model_name.replace('_', ' ').title()}",
            labels={"importance": "Importance Score", "feature": "Feature Token"},
            color="importance",
            color_continuous_scale="Viridis",
        )
        fig.update_layout(yaxis={"categoryorder": "total ascending"})
        fig.write_html(html_path)
    except Exception as e:
        logger.error("Failed to generate plotly feature importance plot: %s", e)

    logger.info("Exported feature importance reports for %s successfully.", model_name)
    return {
        "csv": csv_path,
        "png": png_path,
        "html": html_path,
    }
