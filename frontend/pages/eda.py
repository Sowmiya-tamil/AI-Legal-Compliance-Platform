"""
frontend/pages/eda.py
======================
Exploratory Data Analysis (EDA) page for the Legal Compliance Platform.

Displays:
  - Dataset summary statistics
  - Class distribution (bar + pie charts)
  - Text length analysis (histogram)
  - Missing value heatmap
  - Sample data preview table
  - Word frequency analysis

Author: Automated Legal Compliance Platform
Day: 1 — Machine Learning Foundation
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


# ── Color Palette ─────────────────────────────────────────────────────────────

_LABEL_COLORS = {
    "EMAIL": "#3ECFCF", "PHONE": "#6C63FF", "AADHAAR": "#E74C3C",
    "PAN": "#E67E22", "PASSPORT": "#9B59B6", "CREDIT_CARD": "#C0392B",
    "ADDRESS": "#2ECC71", "PERSON_NAME": "#3498DB", "ORGANIZATION": "#1ABC9C",
    "DOB": "#F39C12", "NON_SENSITIVE": "#95A5A6",
}

_CHART_TEMPLATE = "plotly_dark"


def render_eda_page() -> None:
    """Render the full EDA page with interactive visualizations."""

    render_page_header(
        title="Exploratory Data Analysis",
        subtitle="Analyze the PII dataset used for training the compliance detection models.",
        icon="📊",
    )

    # ── Load Dataset ──────────────────────────────────────────────────────────
    df = _load_dataset()

    if df is None:
        render_empty_state(
            title="Dataset Not Found",
            description="The PII dataset has not been generated yet. Generate it to begin EDA.",
            icon="📂",
        )
        if st.button("⚡ Generate Dataset", use_container_width=False):
            _generate_dataset_from_ui()
        return

    # ── Upload Custom Dataset (optional) ──────────────────────────────────────
    with st.expander("📤 Upload Custom Dataset (CSV)", expanded=False):
        uploaded = st.file_uploader(
            "Upload a CSV with 'text' and 'label' columns",
            type=["csv"],
            help="Must contain 'text' and 'label' columns.",
        )
        if uploaded:
            try:
                df = pd.read_csv(uploaded)
                if "text" not in df.columns or "label" not in df.columns:
                    st.error("CSV must contain 'text' and 'label' columns.")
                else:
                    st.success(f"Custom dataset loaded: {len(df):,} rows.")
            except Exception as exc:
                st.error(f"Failed to parse CSV: {exc}")

    render_divider()

    # ── Dataset Summary ───────────────────────────────────────────────────────
    render_section_header("Dataset Summary", "📋")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_metric_card("Total Samples", f"{len(df):,}", "📦", "#6C63FF")
    with col2:
        render_metric_card("PII Classes", str(df["label"].nunique()), "🏷️", "#3ECFCF")
    with col3:
        avg_words = df["text"].str.split().str.len().mean()
        render_metric_card("Avg Words/Sample", f"{avg_words:.1f}", "📝", "#2ECC71")
    with col4:
        duplicates = df.duplicated(subset=["text"]).sum()
        render_metric_card("Duplicates", str(duplicates), "🔁",
                           "#E74C3C" if duplicates > 0 else "#2ECC71")

    spacer(1)

    # ── Missing Value Analysis ────────────────────────────────────────────────
    render_section_header("Missing Value Analysis", "🔍")
    missing = df.isnull().sum()
    total_missing = missing.sum()

    if total_missing == 0:
        render_info_banner("✅ No missing values detected in the dataset.")
    else:
        st.warning(f"⚠️ {total_missing} missing values found across columns.")
        st.dataframe(
            missing[missing > 0].rename("Missing Count").reset_index(),
            use_container_width=True,
        )

    render_divider()

    # ── Class Distribution ────────────────────────────────────────────────────
    render_section_header("Class Distribution", "📊")

    class_counts = df["label"].value_counts().reset_index()
    class_counts.columns = ["Label", "Count"]
    class_counts["Color"] = class_counts["Label"].map(
        lambda x: _LABEL_COLORS.get(x, "#6C63FF")
    )

    tab1, tab2 = st.tabs(["📊 Bar Chart", "🥧 Pie Chart"])

    with tab1:
        fig_bar = px.bar(
            class_counts,
            x="Label", y="Count",
            color="Label",
            color_discrete_map=_LABEL_COLORS,
            template=_CHART_TEMPLATE,
            title="PII Category Distribution",
            text="Count",
        )
        fig_bar.update_traces(textposition="outside", textfont_size=11)
        fig_bar.update_layout(
            showlegend=False,
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            xaxis_title="PII Category",
            yaxis_title="Sample Count",
            title_font_size=16,
            margin=dict(t=60, b=40),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with tab2:
        fig_pie = px.pie(
            class_counts,
            names="Label", values="Count",
            color="Label",
            color_discrete_map=_LABEL_COLORS,
            template=_CHART_TEMPLATE,
            title="Class Distribution (%)",
            hole=0.45,
        )
        fig_pie.update_traces(
            textposition="outside",
            textinfo="label+percent",
            pull=[0.03] * len(class_counts),
        )
        fig_pie.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            title_font_size=16,
            showlegend=True,
            margin=dict(t=60, b=40),
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    render_divider()

    # ── Text Length Analysis ──────────────────────────────────────────────────
    render_section_header("Text Length Analysis", "📏")

    df["char_count"] = df["text"].str.len()
    df["word_count"] = df["text"].str.split().str.len()

    col_hist, col_box = st.columns(2)

    with col_hist:
        fig_hist = px.histogram(
            df, x="char_count",
            nbins=50,
            template=_CHART_TEMPLATE,
            title="Character Length Distribution",
            color_discrete_sequence=["#6C63FF"],
            labels={"char_count": "Character Count", "count": "Frequency"},
        )
        fig_hist.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            title_font_size=14,
            showlegend=False,
            margin=dict(t=50, b=40),
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    with col_box:
        fig_box = px.box(
            df, x="label", y="word_count",
            color="label",
            color_discrete_map=_LABEL_COLORS,
            template=_CHART_TEMPLATE,
            title="Word Count by PII Class",
            labels={"word_count": "Word Count", "label": "PII Class"},
        )
        fig_box.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
            title_font_size=14,
            xaxis_tickangle=-45,
            margin=dict(t=50, b=80),
        )
        st.plotly_chart(fig_box, use_container_width=True)

    render_divider()

    # ── Descriptive Statistics Table ──────────────────────────────────────────
    render_section_header("Descriptive Statistics by Class", "📈")

    stats_df = df.groupby("label").agg(
        Samples=("text", "count"),
        Avg_Chars=("char_count", "mean"),
        Min_Chars=("char_count", "min"),
        Max_Chars=("char_count", "max"),
        Avg_Words=("word_count", "mean"),
    ).round(1).reset_index()
    stats_df.columns = ["PII Class", "Samples", "Avg Chars", "Min Chars", "Max Chars", "Avg Words"]
    st.dataframe(stats_df, use_container_width=True, hide_index=True)

    render_divider()

    # ── Sample Data Preview ────────────────────────────────────────────────────
    render_section_header("Sample Data Preview", "👁️")

    selected_label = st.selectbox(
        "Filter by PII Class",
        options=["All"] + sorted(df["label"].unique().tolist()),
        index=0,
    )

    preview_df = df if selected_label == "All" else df[df["label"] == selected_label]
    preview_df = preview_df[["text", "label"]].sample(
        min(10, len(preview_df)), random_state=42
    )

    st.dataframe(
        preview_df.reset_index(drop=True),
        use_container_width=True,
        hide_index=True,
        column_config={
            "text": st.column_config.TextColumn("Text Sample", width="large"),
            "label": st.column_config.TextColumn("PII Class", width="small"),
        },
    )

    spacer(2)


# ── Helper Functions ──────────────────────────────────────────────────────────

def _load_dataset() -> pd.DataFrame:
    """Load the PII dataset, generating it if not found."""
    try:
        from backend.config.settings import settings
        dataset_path = settings.DATASET_PATH
    except Exception:
        dataset_path = os.path.join(
            os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
            "datasets", "pii_dataset.csv"
        )

    try:
        from datasets.sample_data import load_or_generate_dataset
        return load_or_generate_dataset(dataset_path)
    except Exception as exc:
        st.error(f"Error loading dataset: {exc}")
        return None


def _generate_dataset_from_ui() -> None:
    """Generate the PII dataset from the UI with progress display."""
    with st.spinner("Generating PII dataset..."):
        try:
            from datasets.sample_data import generate_dataset, save_dataset
            from backend.config.settings import settings
            df = generate_dataset()
            save_dataset(df, settings.DATASET_PATH)
            st.success(f"Dataset generated: {len(df):,} samples.")
            st.rerun()
        except Exception as exc:
            st.error(f"Dataset generation failed: {exc}")
