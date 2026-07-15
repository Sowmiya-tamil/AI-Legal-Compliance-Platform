"""
frontend/pages/deep_learning_page.py
=====================================
Day 3 Deep Learning Dashboard Page.

Displays:
  - MLP architecture variants (Shallow / Deep / Wide)
  - Training loss curves
  - DL vs ML baseline comparison
  - DL inference demo panel

Author: Automated Legal Compliance Platform
Day: 3 — Deep Learning Enhancement
"""

import os
import sys
import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from frontend.components.ui_components import (
    render_divider,
    render_empty_state,
    render_metric_card,
    render_page_header,
    render_section_header,
    render_info_banner,
    render_warning_banner,
    spacer,
)

_CHART_TEMPLATE = "plotly_dark"
_DL_RESULTS_PATH = "models/deep_learning/dl_training_results.json"


def render_deep_learning_page() -> None:
    """Render the Deep Learning training and analysis dashboard."""
    render_page_header(
        title="Deep Learning Engine",
        subtitle="MLP Neural Network architectures for advanced PII classification",
        icon="🧠",
    )

    # ── Train DL Models Panel ─────────────────────────────────────────────────
    st.subheader("Train Deep Learning Models")
    is_admin = st.session_state.get("user_role") == "ADMIN"

    if is_admin:
        col_arch, col_opt = st.columns(2)
        with col_arch:
            architecture = st.selectbox(
                "Architecture",
                ["all", "shallow", "deep", "wide"],
                help="Train all variants or a specific MLP architecture."
            )
        with col_opt:
            cv_folds = st.number_input("Cross-Validation Folds", min_value=2, max_value=10, value=5)

        if st.button("🧠 Train Deep Learning Pipeline", type="primary", use_container_width=True):
            _run_dl_training(architecture, cv_folds)
    else:
        render_warning_banner("🔒 ADMIN role required to trigger DL training.")

    render_divider()

    # ── Results Dashboard ─────────────────────────────────────────────────────
    results = _load_dl_results()

    if not results:
        render_empty_state(
            title="No DL Results Found",
            description="Train the Deep Learning pipeline to see architecture comparisons.",
            icon="🧠",
        )
        return

    dl_data = results.get("dl_results", {})
    best_arch = results.get("best_architecture", "deep")
    best_f1 = results.get("best_f1_score", 0.0)

    # Summary cards
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_metric_card("Best Architecture", best_arch.title(), "🏆", "#6C63FF")
    with col2:
        render_metric_card("Best DL F1 Score", f"{best_f1:.4f}", "🎯", "#3ECFCF")
    with col3:
        render_metric_card("Architectures Tested", str(len(dl_data)), "🏗️", "#2ECC71")
    with col4:
        total_time = results.get("training_duration_seconds", 0)
        render_metric_card("Training Time", f"{total_time:.1f}s", "⏱️", "#F39C12")

    spacer(1)

    # ── Architecture Comparison Charts ────────────────────────────────────────
    render_section_header("Architecture Comparison", "📊")

    rows = []
    for arch, metrics in dl_data.items():
        rows.append({
            "Architecture": arch.title(),
            "F1 (Macro)": metrics["f1_macro"],
            "Accuracy": metrics["accuracy"],
            "CV F1 Mean": metrics["cv_f1_mean"],
            "Params": metrics.get("total_parameters", 0),
            "Training Time (s)": metrics["training_time_seconds"],
        })
    df = pd.DataFrame(rows)

    col_left, col_right = st.columns(2)
    with col_left:
        fig_f1 = px.bar(
            df, x="Architecture", y="F1 (Macro)",
            color="F1 (Macro)", color_continuous_scale="Viridis",
            title="MLP Architecture F1 Scores", template=_CHART_TEMPLATE,
        )
        st.plotly_chart(fig_f1, use_container_width=True)

    with col_right:
        fig_acc = px.bar(
            df, x="Architecture", y="Accuracy",
            color="Accuracy", color_continuous_scale="Cividis",
            title="MLP Architecture Accuracy", template=_CHART_TEMPLATE,
        )
        st.plotly_chart(fig_acc, use_container_width=True)

    # ── Loss Curves ───────────────────────────────────────────────────────────
    spacer(1)
    render_section_header("Training Loss Curves", "📉")

    fig_loss = go.Figure()
    fig_loss.update_layout(template=_CHART_TEMPLATE)
    colors = ["#6C63FF", "#3ECFCF", "#E74C3C"]
    for i, (arch, metrics) in enumerate(dl_data.items()):
        loss_curve = metrics.get("loss_curve", [])
        if loss_curve:
            fig_loss.add_trace(go.Scatter(
                x=list(range(1, len(loss_curve) + 1)),
                y=loss_curve,
                mode="lines",
                name=arch.title(),
                line=dict(color=colors[i % len(colors)], width=2),
            ))
    fig_loss.update_layout(
        xaxis_title="Epoch", yaxis_title="Training Loss",
        height=350, margin=dict(l=20, r=20, t=30, b=20)
    )
    st.plotly_chart(fig_loss, use_container_width=True)

    # ── DL vs ML Comparison Table ─────────────────────────────────────────────
    spacer(1)
    render_section_header("Deep Learning vs ML Baseline", "⚡")

    comparison = results.get("comparison_vs_baseline", [])
    if comparison:
        df_cmp = pd.DataFrame(comparison)
        # Color-code by Type
        st.dataframe(df_cmp, use_container_width=True, hide_index=True)
    else:
        st.info("No baseline comparison available. Retrain with ML baseline loaded.")

    # ── Live DL Inference Demo ────────────────────────────────────────────────
    spacer(1)
    render_section_header("Live Inference Demo", "🔍")

    text_input = st.text_area(
        "Test Input Text",
        placeholder="e.g. Please send to john.doe@company.com, DOB: 15/08/1991",
        height=100,
    )

    if st.button("🧠 Run DL Inference", type="secondary"):
        if not text_input.strip():
            st.warning("Enter some text to classify.")
        else:
            with st.spinner("Running MLP inference..."):
                try:
                    from deep_learning.inference.dl_inference import get_dl_engine
                    engine = get_dl_engine()
                    if not engine.is_loaded:
                        st.error("DL model not loaded. Train the DL pipeline first.")
                    else:
                        result = engine.predict(text_input)
                        col_res1, col_res2 = st.columns(2)
                        with col_res1:
                            render_metric_card("Predicted Class", result["predicted_class"], "🏷️", "#6C63FF")
                        with col_res2:
                            render_metric_card("Confidence", f"{result['confidence'] * 100:.1f}%", "📊", "#3ECFCF")

                        if result.get("class_probabilities"):
                            spacer(1)
                            prob_df = pd.DataFrame(
                                list(result["class_probabilities"].items()),
                                columns=["Class", "Probability"]
                            ).sort_values("Probability", ascending=False).head(5)
                            fig_prob = px.bar(
                                prob_df, x="Probability", y="Class", orientation="h",
                                color="Probability", color_continuous_scale="Viridis",
                                template=_CHART_TEMPLATE, title="Top Class Probabilities"
                            )
                            st.plotly_chart(fig_prob, use_container_width=True)

                except Exception as e:
                    st.error(f"Inference failed: {e}")


def _run_dl_training(architecture: str, cv_folds: int) -> None:
    """Trigger DL training pipeline from UI."""
    with st.spinner("Training Deep Learning models... (this may take a few minutes)"):
        try:
            from backend.config.settings import settings
            from datasets.sample_data import load_or_generate_dataset
            from machine_learning.preprocessing.text_preprocessor import TextPreprocessor
            from deep_learning.training.dl_trainer import run_dl_training_pipeline

            df = load_or_generate_dataset(settings.DATASET_PATH)
            preprocessor = TextPreprocessor(test_size=0.2, random_state=42)
            X_train, X_test, _, _, y_train, y_test = preprocessor.fit_transform(df)
            label_classes = preprocessor.get_label_classes()

            # Load baseline results for comparison
            baseline_results = None
            if os.path.exists("models/training_results.json"):
                with open("models/training_results.json") as f:
                    baseline_results = json.load(f)

            results = run_dl_training_pipeline(
                X_train, y_train, X_test, y_test,
                label_classes=label_classes,
                baseline_results=baseline_results,
            )

            from deep_learning.inference.dl_inference import reset_dl_engine
            reset_dl_engine()

            st.success(
                f"🎉 DL Training Complete!\n\n"
                f"Best Architecture: **{results['best_architecture']}** | "
                f"F1-Macro: **{results['best_f1_score']:.4f}**"
            )
            st.rerun()

        except Exception as e:
            st.error(f"DL Training failed: {e}")


def _load_dl_results() -> dict:
    if os.path.exists(_DL_RESULTS_PATH):
        try:
            with open(_DL_RESULTS_PATH) as f:
                return json.load(f)
        except Exception:
            return None
    return None
