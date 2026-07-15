"""
frontend/pages/train_page.py
============================
Interactive model training dashboard page.

Allows:
  - Triggering the full training pipeline
  - Toggling hyperparameter optimization
  - Specifying grid vs randomized search
  - Tracking progress and status reports

Author: Automated Legal Compliance Platform
Day: 2 — Ensemble Learning & Optimization
"""

import os
import sys
import time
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
from machine_learning.pipelines.ml_pipeline import run_training_pipeline, get_pipeline_state

def render_train_page() -> None:
    """Render the model training control panel."""
    render_page_header(
        title="Train Models",
        subtitle="Manage and trigger machine learning training runs",
        icon="🤖",
    )

    is_admin = st.session_state.get("user_role") == "ADMIN"
    state = get_pipeline_state()

    # Model status overview
    col1, col2, col3 = st.columns(3)
    with col1:
        render_metric_card(
            "Deployment Status",
            "Active" if state.get("is_trained") else "Not Deployed",
            "🚀",
            "#2ECC71" if state.get("is_trained") else "#F39C12",
        )
    with col2:
        render_metric_card(
            "Best Model Algorithm",
            str(state.get("best_model_name", "N/A")),
            "🎯",
            "#3ECFCF",
        )
    with col3:
        registered_count = len(state.get("available_models", []))
        render_metric_card(
            "Models in Registry",
            str(registered_count),
            "🗃️",
            "#6C63FF",
        )

    spacer(1)

    # Main control panel
    st.subheader("Training Pipeline Configuration")
    
    # Check if admin
    if not is_admin:
        render_warning_banner(
            "🔒 Access Denied: Model training is restricted to system administrators (ADMIN role)."
        )
        return

    # Form parameters
    col_opt, col_search = st.columns(2)
    with col_opt:
        optimize = st.toggle(
            "Apply Hyperparameter Optimization",
            value=True,
            help="Perform 5-Fold Cross Validation tuning on all models. Recommended for production.",
        )
    with col_search:
        use_random = st.toggle(
            "Use Randomized Search (Fast)",
            value=False,
            disabled=not optimize,
            help="If checked, uses RandomizedSearchCV instead of full GridSearchCV.",
        )

    force_regen = st.checkbox("Force regenerate synthetic dataset before training", value=False)

    st.markdown("<br>", unsafe_allow_html=True)

    if st.button("⚡ Start Training Pipeline", type="primary", use_container_width=True):
        progress_bar = st.progress(0, text="Initializing training...")
        
        try:
            # Step 1: Preprocessing & Data Prep
            progress_bar.progress(20, text="Step 1: Loading & preprocessing training corpus...")
            time.sleep(0.5)

            # Step 2: Running Pipeline
            progress_bar.progress(50, text="Step 2: Training and optimizing 6 classifiers (LR, RF, SVM, GB, XGB, LGB)...")
            start = time.time()
            
            results = run_training_pipeline(
                force_regenerate_dataset=force_regen,
                force_retrain=True,
                optimize=optimize,
                use_random_search=use_random,
            )
            duration = time.time() - start

            # Step 3: Registration & Saving
            progress_bar.progress(90, text="Step 3: Registering metrics and exporting importance charts...")
            time.sleep(0.5)

            progress_bar.progress(100, text="Completed!")
            st.success(
                f"🎉 Pipeline run completed successfully in {duration:.2f} seconds!\n\n"
                f"Best Deployed Model: **{results['best_model']}** (F1-Macro: {results['best_f1_score']:.4f})"
            )
            
            # Show comparisons
            st.dataframe(results.get("comparison_table", []), use_container_width=True)
            st.session_state.training_results = results
            
        except Exception as e:
            progress_bar.empty()
            st.error(f"Failed to execute training run: {e}")
