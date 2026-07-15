"""
frontend/pages/dataset.py
=========================
Dataset management and Exploratory Data Analysis (EDA) page.

Displays:
  - Dataset overview stats
  - Custom dataset CSV uploading
  - Class distribution (bar + pie chart)
  - Text length analysis
  - Interactive samples preview

Author: Automated Legal Compliance Platform
Day: 2 — Ensemble Learning & Optimization
"""

import os
import sys
import pandas as pd
import plotly.express as px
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
    spacer,
)
from datasets.sample_data import load_or_generate_dataset, get_dataset_statistics
from backend.config.settings import settings

_CHART_TEMPLATE = "plotly_dark"


def render_dataset_page() -> None:
    """Render the dataset overview and EDA page."""
    render_page_header(
        title="Dataset Explorer",
        subtitle="Manage and analyze the PII training data corpus",
        icon="📂",
    )

    df = _load_dataset()

    if df is None:
        render_empty_state(
            title="Dataset Not Found",
            description="The PII training dataset does not exist. Trigger generation to proceed.",
            icon="📁",
        )
        if st.button("⚡ Generate Default Dataset", use_container_width=True):
            _generate_dataset_from_ui()
        return

    # Upload custom dataset option
    with st.expander("📤 Upload Custom Training Corpus (CSV)", expanded=False):
        uploaded = st.file_uploader(
            "Upload CSV with 'text' and 'label' columns",
            type=["csv"],
            help="The CSV must contain at least 'text' and 'label' columns.",
        )
        if uploaded:
            try:
                custom_df = pd.read_csv(uploaded)
                if "text" not in custom_df.columns or "label" not in custom_df.columns:
                    st.error("Error: CSV must contain 'text' and 'label' columns.")
                else:
                    custom_df.to_csv(settings.DATASET_PATH, index=False)
                    st.success(f"Successfully uploaded and active: {len(custom_df):,} rows.")
                    df = custom_df
                    st.rerun()
            except Exception as e:
                st.error(f"Failed to process CSV: {e}")

    render_divider()

    # Overview Stats
    render_section_header("Corpus Statistics", "📊")
    col1, col2, col3, col4 = st.columns(4)
    
    total_samples = len(df)
    unique_labels = df["label"].nunique()
    avg_len = int(df["text"].str.len().mean())
    missing = df.isnull().sum().sum()

    with col1:
        render_metric_card("Total Corpus Size", f"{total_samples:,}", "📦", "#6C63FF")
    with col2:
        render_metric_card("PII Categories", str(unique_labels), "🏷️", "#3ECFCF")
    with col3:
        render_metric_card("Average Text Length", f"{avg_len} chars", "📝", "#2ECC71")
    with col4:
        render_metric_card("Missing Values", str(missing), "🔍", "#E74C3C" if missing > 0 else "#2ECC71")

    spacer(1)

    # Visualizations
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Class Distribution")
        label_counts = df["label"].value_counts().reset_index()
        label_counts.columns = ["PII Class", "Samples"]
        
        fig_bar = px.bar(
            label_counts,
            x="Samples",
            y="PII Class",
            orientation="h",
            color="Samples",
            color_continuous_scale="Viridis",
            template=_CHART_TEMPLATE,
        )
        fig_bar.update_layout(yaxis={"categoryorder": "total ascending"}, height=350)
        st.plotly_chart(fig_bar, use_container_width=True)

    with col_right:
        st.subheader("PII Category Ratios")
        fig_pie = px.pie(
            label_counts,
            names="PII Class",
            values="Samples",
            color_discrete_sequence=px.colors.qualitative.Pastel,
            template=_CHART_TEMPLATE,
        )
        fig_pie.update_layout(height=350)
        st.plotly_chart(fig_pie, use_container_width=True)

    # Text length distribution
    st.subheader("Text Character Length Distribution")
    df["text_len"] = df["text"].str.len()
    fig_hist = px.histogram(
        df,
        x="text_len",
        nbins=50,
        labels={"text_len": "Character Length"},
        template=_CHART_TEMPLATE,
        color_discrete_sequence=["#6C63FF"],
    )
    fig_hist.update_layout(height=300)
    st.plotly_chart(fig_hist, use_container_width=True)

    # Data Preview
    st.subheader("Corpus Preview (Random Samples)")
    st.dataframe(df[["label", "text"]].sample(min(10, len(df))), use_container_width=True)


def _load_dataset() -> pd.DataFrame:
    """Safely load dataset."""
    if os.path.exists(settings.DATASET_PATH):
        try:
            return pd.read_csv(settings.DATASET_PATH)
        except Exception:
            return None
    return None


def _generate_dataset_from_ui() -> None:
    """Generate default training corpus."""
    with st.spinner("Generating synthetic training corpus..."):
        try:
            load_or_generate_dataset(settings.DATASET_PATH, force_regenerate=True)
            st.success("Default dataset generated successfully!")
            st.rerun()
        except Exception as e:
            st.error(f"Failed to generate dataset: {e}")
