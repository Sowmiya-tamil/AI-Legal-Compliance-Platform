"""
frontend/pages/models_page.py
==============================
Model Comparison & Analytics page for the Legal Compliance Platform.

Displays:
  - Model training control panel
  - Side-by-side metric comparison table
  - Confusion matrix heatmap
  - ROC-AUC visualization
  - Per-class performance breakdown
  - Feature importance chart

Author: Automated Legal Compliance Platform
Day: 1 — Machine Learning Foundation
"""

import os
import sys

import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from frontend.components.ui_components import (
    render_divider,
    render_empty_state,
    render_info_banner,
    render_metric_card,
    render_page_header,
    render_section_header,
    render_warning_banner,
    spacer,
)

_CHART_TEMPLATE = "plotly_dark"


def render_models_page() -> None:
    """Render the Model Comparison & Analytics page."""

    render_page_header(
        title="Model Analytics",
        subtitle="Compare ML model performance and understand PII classification behavior.",
        icon="🤖",
    )

    # ── Training Control Panel ────────────────────────────────────────────────
    render_section_header("Training Control", "⚙️")

    col_train, col_status, _ = st.columns([1, 2, 3])
    with col_train:
        force_retrain = st.checkbox("Force Retrain", value=False)
        if st.button("🚀 Train Models", use_container_width=True):
            _train_models_from_ui(force_retrain)

    pipeline_state = _get_pipeline_state()
    is_ready = pipeline_state.get("is_trained", False)

    with col_status:
        if is_ready:
            st.success(
                f"✅ Pipeline Ready | Best: **{pipeline_state.get('best_model_name', 'N/A')}**"
            )
        else:
            render_warning_banner("Pipeline not trained. Click 'Train Models' to start.")

    if not is_ready:
        render_empty_state(
            title="No Models Trained Yet",
            description="Click 'Train Models' above to train Logistic Regression, Random Forest, and SVM.",
            icon="🤖",
        )
        return

    render_divider()

    # ── Model Metrics Summary ─────────────────────────────────────────────────
    render_section_header("Performance Summary", "📊")

    eval_results = pipeline_state.get("evaluation_results") or {}
    if not eval_results:
        render_info_banner("Evaluation results not available. Retrain models to refresh.")
        return

    # Summary metrics for best model
    best_name = pipeline_state.get("best_model_name", "")
    best = eval_results.get(best_name, {})

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_metric_card("Best Model", best_name.replace("_", " ").title(), "🏆", "#F39C12")
    with col2:
        render_metric_card("Accuracy", f"{best.get('accuracy', 0):.2%}", "🎯", "#2ECC71")
    with col3:
        render_metric_card("F1 Score", f"{best.get('f1_macro', 0):.4f}", "📈", "#6C63FF")
    with col4:
        render_metric_card("ROC-AUC", f"{best.get('roc_auc', 0) or 0:.4f}", "📉", "#3ECFCF")

    spacer(1)

    # ── Comparison Table ──────────────────────────────────────────────────────
    render_section_header("Model Comparison", "📋")

    try:
        from machine_learning.evaluation.evaluator import ModelEvaluator
        label_classes = pipeline_state.get("label_classes", [])
        evaluator = ModelEvaluator(label_classes=label_classes)
        comparison = evaluator.generate_comparison_table(eval_results)

        comp_df = pd.DataFrame(comparison)
        st.dataframe(
            comp_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Model": st.column_config.TextColumn("Model", width="medium"),
                "Accuracy": st.column_config.TextColumn("Accuracy", width="small"),
                "F1 (Macro)": st.column_config.TextColumn("F1 Macro ↑", width="small"),
                "F1 (Weighted)": st.column_config.TextColumn("F1 Weighted", width="small"),
                "Precision": st.column_config.TextColumn("Precision", width="small"),
                "Recall": st.column_config.TextColumn("Recall", width="small"),
                "ROC-AUC": st.column_config.TextColumn("ROC-AUC", width="small"),
            },
        )
    except Exception as exc:
        st.error(f"Could not render comparison table: {exc}")

    render_divider()

    # ── Bar Chart: All Models Side-by-Side ────────────────────────────────────
    render_section_header("Metric Comparison Chart", "📊")

    metric_names = ["accuracy", "f1_macro", "precision_macro", "recall_macro"]
    metric_labels = ["Accuracy", "F1 Macro", "Precision", "Recall"]
    model_names = list(eval_results.keys())

    fig_compare = go.Figure()
    colors = ["#6C63FF", "#3ECFCF", "#2ECC71"]
    for i, model_name in enumerate(model_names):
        metrics = eval_results[model_name]
        fig_compare.add_trace(
            go.Bar(
                name=model_name.replace("_", " ").title(),
                x=metric_labels,
                y=[round(metrics.get(m, 0), 4) for m in metric_names],
                marker_color=colors[i % len(colors)],
                text=[f"{metrics.get(m, 0):.4f}" for m in metric_names],
                textposition="outside",
            )
        )

    fig_compare.update_layout(
        template=_CHART_TEMPLATE,
        barmode="group",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        xaxis_title="Metric",
        yaxis_title="Score",
        yaxis_range=[0, 1.1],
        title_font_size=14,
        height=400,
        margin=dict(t=30, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_compare, use_container_width=True)

    render_divider()

    # ── Confusion Matrix ──────────────────────────────────────────────────────
    render_section_header("Confusion Matrix", "🔢")

    selected_model = st.selectbox(
        "Select model for confusion matrix",
        options=list(eval_results.keys()),
        format_func=lambda x: x.replace("_", " ").title(),
        key="cm_model_select",
    )

    cm_data = eval_results[selected_model].get("confusion_matrix")
    label_classes = pipeline_state.get("label_classes", [])

    if cm_data and label_classes:
        import numpy as np
        cm_array = __import__("numpy").array(cm_data)

        fig_cm = px.imshow(
            cm_array,
            x=label_classes,
            y=label_classes,
            template=_CHART_TEMPLATE,
            color_continuous_scale="Purples",
            labels=dict(x="Predicted", y="Actual", color="Count"),
            title=f"Confusion Matrix — {selected_model.replace('_', ' ').title()}",
            text_auto=True,
            aspect="auto",
        )
        fig_cm.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            title_font_size=14,
            height=500,
            xaxis_tickangle=-45,
            margin=dict(t=60, b=100),
        )
        st.plotly_chart(fig_cm, use_container_width=True)
    else:
        render_info_banner("Confusion matrix data not available.")

    render_divider()

    # ── Per-Class Performance ─────────────────────────────────────────────────
    render_section_header("Per-Class Performance", "🏷️")

    per_class = eval_results.get(selected_model, {}).get("per_class_metrics", {})
    if per_class:
        per_class_df = pd.DataFrame([
            {
                "PII Class": cls,
                "Precision": data.get("precision", 0),
                "Recall": data.get("recall", 0),
                "F1 Score": data.get("f1_score", 0),
                "Support": data.get("support", 0),
            }
            for cls, data in per_class.items()
            if cls not in ["accuracy", "macro avg", "weighted avg"]
        ])

        fig_per_class = go.Figure()
        for metric, color in [("Precision", "#6C63FF"), ("Recall", "#3ECFCF"), ("F1 Score", "#2ECC71")]:
            fig_per_class.add_trace(
                go.Bar(
                    name=metric,
                    x=per_class_df["PII Class"],
                    y=per_class_df[metric],
                    marker_color=color,
                )
            )

        fig_per_class.update_layout(
            template=_CHART_TEMPLATE,
            barmode="group",
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            xaxis_tickangle=-35,
            yaxis_range=[0, 1.1],
            height=420,
            margin=dict(t=30, b=100),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_per_class, use_container_width=True)

        # Table
        per_class_df["Precision"] = per_class_df["Precision"].map("{:.4f}".format)
        per_class_df["Recall"] = per_class_df["Recall"].map("{:.4f}".format)
        per_class_df["F1 Score"] = per_class_df["F1 Score"].map("{:.4f}".format)
        st.dataframe(per_class_df, use_container_width=True, hide_index=True)

    render_divider()

    # ── Feature Importance ────────────────────────────────────────────────────
    render_section_header("Feature Importance (Random Forest)", "🌲")

    try:
        classifier = pipeline_state.get("_classifier_obj")
        if classifier is None:
            from machine_learning.pipelines.ml_pipeline import _pipeline_state
            classifier = _pipeline_state.get("classifier")

        if classifier and classifier.is_model_available("random_forest"):
            top_features = classifier.get_feature_importance("random_forest", top_n=20)
            feat_df = pd.DataFrame(top_features, columns=["Feature", "Importance"])

            fig_feat = px.bar(
                feat_df.sort_values("Importance"),
                x="Importance", y="Feature",
                orientation="h",
                template=_CHART_TEMPLATE,
                color="Importance",
                color_continuous_scale="Purples",
                title="Top 20 Most Important TF-IDF Features",
            )
            fig_feat.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                height=500,
                margin=dict(t=50, b=30),
                showlegend=False,
                coloraxis_showscale=False,
            )
            st.plotly_chart(fig_feat, use_container_width=True)
        else:
            render_info_banner(
                "Feature importance is available after training. "
                "Train models to see the top TF-IDF features."
            )
    except Exception as exc:
        render_info_banner(f"Feature importance unavailable: {exc}")

    spacer(2)


# ── Helper Functions ──────────────────────────────────────────────────────────

def _get_pipeline_state() -> dict:
    """Return current pipeline state with evaluation results."""
    try:
        from machine_learning.pipelines.ml_pipeline import get_pipeline_state, _pipeline_state
        state = get_pipeline_state()
        # Include classifier object for feature importance
        state["_classifier_obj"] = _pipeline_state.get("classifier")
        return state
    except Exception:
        return {"is_trained": False}


def _train_models_from_ui(force_retrain: bool = False) -> None:
    """Trigger model training from the UI."""
    with st.spinner("🚀 Training ML models... Please wait (1–3 minutes)..."):
        try:
            from machine_learning.pipelines.ml_pipeline import run_training_pipeline
            results = run_training_pipeline(force_retrain=force_retrain)
            st.success(
                f"✅ Training complete! Best model: **{results['best_model']}** "
                f"| F1={results['best_f1_score']:.4f} "
                f"| Time={results['training_duration_seconds']:.1f}s"
            )
            st.rerun()
        except Exception as exc:
            st.error(f"Training failed: {exc}")
