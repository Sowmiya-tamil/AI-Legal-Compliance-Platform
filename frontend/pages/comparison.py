"""
frontend/pages/comparison.py
============================
Model comparison dashboard.

Displays side-by-side Plotly comparison charts:
  - Accuracy comparison
  - F1 (Macro) comparison
  - Precision / Recall comparisons
  - Training duration comparison
  - ROC-AUC Curve analysis

Author: Automated Legal Compliance Platform
Day: 2 — Ensemble Learning & Optimization
"""

import os
import sys
import json
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from frontend.components.ui_components import (
    render_divider,
    render_empty_state,
    render_page_header,
    spacer,
)
from machine_learning.pipelines.ml_pipeline import get_pipeline_state, _get_config, load_trained_pipeline
from machine_learning.preprocessing.text_preprocessor import TextPreprocessor

_CHART_TEMPLATE = "plotly_dark"


def render_comparison_page() -> None:
    """Render the model performance comparison dashboard."""
    render_page_header(
        title="Model Comparison",
        subtitle="Compare metrics and training logs across all models",
        icon="📊",
    )

    # Load results
    results = _load_training_results()
    if not results:
        render_empty_state(
            title="No Models Trained Yet",
            description="Run the training pipeline under the 'Train Models' page first.",
            icon="🤖",
        )
        return

    comp_data = results.get("comparison_table", [])
    if not comp_data:
        st.warning("No comparison data available in training results.")
        return

    df_comp = pd.DataFrame(comp_data)
    
    # Cast metrics to float
    for col in ["Accuracy", "F1 (Macro)", "F1 (Weighted)", "Precision", "Recall", "ROC-AUC"]:
        if col in df_comp.columns:
            df_comp[col] = df_comp[col].astype(float)

    # ── Metric Comparison Charts ──────────────────────────────────────────────
    st.subheader("Performance Metric Comparisons")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # F1 Macro comparison
        fig_f1 = px.bar(
            df_comp,
            x="Model",
            y="F1 (Macro)",
            color="F1 (Macro)",
            color_continuous_scale="Viridis",
            title="Macro F1-Score by Model",
            template=_CHART_TEMPLATE,
        )
        fig_f1.update_layout(height=300)
        st.plotly_chart(fig_f1, use_container_width=True)

    with col2:
        # Accuracy comparison
        fig_acc = px.bar(
            df_comp,
            x="Model",
            y="Accuracy",
            color="Accuracy",
            color_continuous_scale="Cividis",
            title="Accuracy by Model",
            template=_CHART_TEMPLATE,
        )
        fig_acc.update_layout(height=300)
        st.plotly_chart(fig_acc, use_container_width=True)

    # Precision & Recall Grouped Bar Chart
    spacer(1)
    st.subheader("Precision vs Recall Balance")
    
    fig_pr_rec = go.Figure()
    fig_pr_rec.update_layout(template=_CHART_TEMPLATE)
    fig_pr_rec.add_trace(go.Bar(
        x=df_comp["Model"],
        y=df_comp["Precision"],
        name="Precision (Macro)",
        marker_color="#3ECFCF"
    ))
    fig_pr_rec.add_trace(go.Bar(
        x=df_comp["Model"],
        y=df_comp["Recall"],
        name="Recall (Macro)",
        marker_color="#6C63FF"
    ))
    fig_pr_rec.update_layout(barmode="group", height=320, title="Precision vs Recall")
    st.plotly_chart(fig_pr_rec, use_container_width=True)

    # ── Training Time Comparison ──────────────────────────────────────────────
    spacer(1)
    st.subheader("Training Speed Comparison")
    
    # Extract training times from local registry
    reg_history = _load_local_registry_history()
    if reg_history:
        # Get latest run for each model name
        latest_times = {}
        for run in reg_history:
            name = run.get("model_name", "")
            time_val = run.get("training_time_seconds", 0.0)
            # Reformat to match comparison table names
            formatted_name = name.replace("_", " ").title()
            latest_times[formatted_name] = time_val

        df_time = pd.DataFrame(list(latest_times.items()), columns=["Model", "Training Time (s)"])
        
        fig_time = px.bar(
            df_time,
            x="Model",
            y="Training Time (s)",
            color="Training Time (s)",
            color_continuous_scale="Reds",
            title="Model Training Compute Time (Seconds)",
            template=_CHART_TEMPLATE,
        )
        fig_time.update_layout(height=300)
        st.plotly_chart(fig_time, use_container_width=True)

    # ── ROC-AUC Curves ────────────────────────────────────────────────────────
    spacer(1)
    st.subheader("ROC Curve (One-vs-Rest)")
    _plot_multiclass_roc_curve()


def _load_training_results() -> dict:
    """Load results from disk JSON."""
    path = "models/training_results.json"
    if os.path.exists(path):
        try:
            with open(path, "r") as f:
                return json.load(f)
        except Exception:
            return None
    return None


def _load_local_registry_history() -> list:
    """Load registry history JSON."""
    path = "models/model_registry.json"
    if os.path.exists(path):
        try:
            with open(path, "r") as f:
                return json.load(f)
        except Exception:
            return []
    return []


def _plot_multiclass_roc_curve() -> None:
    """Plot multiclass ROC curve for the active model on holdout subset."""
    state = get_pipeline_state()
    if not state.get("is_trained"):
        load_trained_pipeline()
        state = get_pipeline_state()

    classifier = state.get("classifier")
    preprocessor = state.get("preprocessor")
    label_classes = state.get("label_classes", [])

    if not classifier or not preprocessor or not label_classes:
        st.info("Ensure models are trained and pipeline is fully loaded in memory to plot ROC curves.")
        return

    try:
        # Load dataset
        cfg = _get_config()
        if not os.path.exists(cfg["dataset_path"]):
            st.info("Corpus dataset not found on disk.")
            return
            
        df = pd.read_csv(cfg["dataset_path"])
        
        # Preprocess and split
        _, X_test, _, _, _, y_test = preprocessor.fit_transform(df)
        
        active_model = classifier.get_available_models()[0]  # Get active classifier
        pipeline = classifier._pipelines[active_model]
        
        # Predict probabilities
        y_score = pipeline.predict_proba(X_test)
        
        # Binarize label classes
        y_test_bin = label_binarize(y_test, classes=np.arange(len(label_classes)))
        
        fig = go.Figure()
        fig.update_layout(template=_CHART_TEMPLATE)
        
        # Plot ROC for top classes to keep visualization clean
        for i, class_name in enumerate(label_classes[:5]):
            fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score[:, i])
            roc_auc = auc(fpr, tpr)
            fig.add_trace(go.Scatter(
                x=fpr, y=tpr,
                mode="lines",
                name=f"{class_name} (AUC = {roc_auc:.2f})",
                line=dict(width=2)
            ))
            
        # Diagonal reference line
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1],
            mode="lines",
            name="Random Guess",
            line=dict(dash="dash", color="grey")
        ))
        
        fig.update_layout(
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            height=450,
            margin=dict(l=20, r=20, t=30, b=20)
        )
        st.plotly_chart(fig, use_container_width=True)

    except Exception as e:
        st.info(f"Failed to generate dynamic ROC Curves: {e}")
