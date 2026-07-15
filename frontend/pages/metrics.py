"""
frontend/pages/metrics.py
=========================
Detailed performance metrics, confusion matrix, and feature importances.

Displays:
  - Confusion Matrix Heatmap (Plotly)
  - Detailed Per-Class Classification Report Table
  - Feature Importance Rankings Chart & Table

Author: Automated Legal Compliance Platform
Day: 2 — Ensemble Learning & Optimization
"""

import os
import sys
import json
import pandas as pd
import numpy as np
import plotly.express as px
import streamlit as st
from sklearn.metrics import confusion_matrix

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from frontend.components.ui_components import (
    render_divider,
    render_empty_state,
    render_page_header,
    spacer,
)
from machine_learning.pipelines.ml_pipeline import get_pipeline_state, _get_config, load_trained_pipeline
from machine_learning.evaluation.feature_importance import extract_feature_importances

_CHART_TEMPLATE = "plotly_dark"


def render_metrics_page() -> None:
    """Render the detailed model performance metrics page."""
    render_page_header(
        title="Performance Metrics",
        subtitle="In-depth analysis, confusion matrices, and feature importances",
        icon="📈",
    )

    # 1. Load pipeline state
    state = get_pipeline_state()
    if not state.get("is_trained"):
        load_trained_pipeline()
        state = get_pipeline_state()

    classifier = state.get("classifier")
    preprocessor = state.get("preprocessor")
    label_classes = state.get("label_classes", [])

    if not classifier or not preprocessor or not label_classes:
        render_empty_state(
            title="Pipeline Uninitialized",
            description="Run the training pipeline under the 'Train Models' page first.",
            icon="🤖",
        )
        return

    # Select model for analysis
    available_models = classifier.get_available_models()
    selected_model = st.selectbox("Select Model for Analysis", available_models)

    render_divider()

    # Layout: CM Heatmap & Metrics Table
    col_left, col_right = st.columns(2)

    try:
        # Load dataset for test evaluation
        cfg = _get_config()
        df = pd.read_csv(cfg["dataset_path"])
        _, X_test, _, _, _, y_test = preprocessor.fit_transform(df)
        
        # Predict
        pipeline = classifier._pipelines[selected_model]
        y_pred = pipeline.predict(X_test)

        with col_left:
            st.subheader("Confusion Matrix")
            cm = confusion_matrix(y_test, y_pred)
            
            fig_cm = px.imshow(
                cm,
                x=label_classes,
                y=label_classes,
                labels=dict(x="Predicted Label", y="True Label", color="Samples"),
                color_continuous_scale="Blues",
                text_auto=True,
                template=_CHART_TEMPLATE,
            )
            fig_cm.update_layout(height=420, margin=dict(l=20, r=20, t=30, b=20))
            st.plotly_chart(fig_cm, use_container_width=True)

        with col_right:
            st.subheader("Classification Report")
            # Calculate classification metrics per class
            from sklearn.metrics import classification_report
            report_dict = classification_report(
                y_test, y_pred, target_names=label_classes, output_dict=True, zero_division=0
            )
            
            # Form df from class report
            df_report = pd.DataFrame(report_dict).transpose().reset_index()
            df_report.rename(columns={"index": "Category"}, inplace=True)
            df_report = df_report[df_report["Category"].isin(label_classes)].copy()
            
            # Format columns
            for col in ["precision", "recall", "f1-score"]:
                df_report[col] = df_report[col].map(lambda x: f"{x:.4f}")
            df_report["support"] = df_report["support"].astype(int)
            
            st.dataframe(
                df_report[["Category", "precision", "recall", "f1-score", "support"]],
                use_container_width=True,
                hide_index=True,
                height=380
            )

    except Exception as e:
        st.error(f"Failed to evaluate metrics dynamically: {e}")

    # ── Feature Importance Section ───────────────────────────────────────────
    spacer(1)
    st.subheader("Feature Importance Analysis")

    try:
        # Check if CSV exists in reports, otherwise calculate dynamically
        csv_path = f"reports/feature_importance_{selected_model}.csv"
        if os.path.exists(csv_path):
            df_feat = pd.read_csv(csv_path)
        else:
            # Fallback dynamic calculation
            feat_data = extract_feature_importances(pipeline, selected_model, top_n=50)
            df_feat = pd.DataFrame(feat_data)

        if df_feat.empty:
            st.info("Feature importance is not supported or could not be extracted for this model.")
        else:
            col_chart, col_tbl = st.columns([3, 2])
            
            with col_chart:
                df_top = df_feat.head(15)
                fig_feat = px.bar(
                    df_top,
                    x="importance",
                    y="feature",
                    orientation="h",
                    color="importance",
                    color_continuous_scale="Viridis",
                    template=_CHART_TEMPLATE,
                    labels={"importance": "Importance Score", "feature": "Feature Token"},
                )
                fig_feat.update_layout(yaxis={"categoryorder": "total ascending"}, height=380)
                st.plotly_chart(fig_feat, use_container_width=True)

            with col_tbl:
                st.dataframe(
                    df_feat.head(20)[["rank", "feature", "importance"]],
                    use_container_width=True,
                    hide_index=True,
                    height=380
                )

    except Exception as e:
        st.info(f"Feature importance analysis unavailable: {e}")
