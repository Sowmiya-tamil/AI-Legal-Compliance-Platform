"""
frontend/pages/settings.py
==========================
Settings page to configure confidence thresholds and inspect server settings.

Displays:
  - Confidence threshold adjustments
  - Active model configuration updates
  - Server context and environment variables inspection

Author: Automated Legal Compliance Platform
Day: 2 — Ensemble Learning & Optimization
"""

import os
import sys
import streamlit as st

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from frontend.components.ui_components import (
    render_divider,
    render_page_header,
    render_section_header,
    spacer,
)
from backend.config.settings import settings
from machine_learning.pipelines.ml_pipeline import get_pipeline_state

def render_settings_page() -> None:
    """Render the application configurations page."""
    render_page_header(
        title="Settings",
        subtitle="Manage confidence thresholds, active models, and server parameters",
        icon="⚙️",
    )

    # 1. Scanning Parameters
    st.subheader("Inference Settings")
    
    # Store settings in session state or display current configs
    threshold = st.slider(
        "Default Confidence Threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.05,
        help="Entities detected with confidence score lower than this will be ignored."
    )
    
    # Active Model Configuration
    state = get_pipeline_state()
    available_models = state.get("available_models", [])
    
    if available_models:
        st.markdown(f"**Current Active Inference Model:** `{state.get('best_model_name', 'N/A')}`")
        selected_active = st.selectbox(
            "Change Default Active Model", 
            available_models, 
            index=available_models.index(state.get('best_model_name')) if state.get('best_model_name') in available_models else 0
        )
        if st.button("Save Model Configuration", type="primary"):
            try:
                from database.database import get_db_context
                from database.crud.crud import set_active_model
                
                with get_db_context() as db:
                    set_active_model(db, selected_active)
                    db.commit()
                st.success(f"Active model successfully changed to: {selected_active}!")
                st.rerun()
            except Exception as e:
                st.error(f"Failed to change active model: {e}")
    else:
        st.info("No trained models registered. Go to 'Train Models' to trigger training.")

    render_divider()

    # 2. Server Parameters Inspection
    st.subheader("Server & Platform Context")
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"**Application Name:** `{settings.APP_NAME}`")
        st.markdown(f"**Application Version:** `{settings.APP_VERSION}`")
        st.markdown(f"**Database Source URL:** `{settings.DATABASE_URL.split('?')[0]}`")
    with col2:
        st.markdown(f"**Random State Seed:** `{settings.RANDOM_STATE}`")
        st.markdown(f"**Test Ratio Split:** `{settings.TEST_SIZE}`")
        st.markdown(f"**Vocabulary Limit:** `{settings.TFIDF_MAX_FEATURES}` features")
