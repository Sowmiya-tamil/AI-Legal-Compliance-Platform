"""
frontend/pages/reports_page.py
==============================
Reports management and downloads page.

Provides buttons to generate and download:
  - Model Comparison Report (CSV & PDF)
  - Performance Details Report (CSV & PDF)
  - Training Pipeline Report (CSV & PDF)
  - PII Compliance Audit Report (PDF)

Author: Automated Legal Compliance Platform
Day: 2 — Ensemble Learning & Optimization
"""

import os
import sys
import json
import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from frontend.components.ui_components import (
    render_divider,
    render_empty_state,
    render_page_header,
    spacer,
)
from machine_learning.pipelines.ml_pipeline import get_pipeline_state
from utils.pdf_generator import (
    generate_model_comparison_pdf,
    generate_performance_pdf,
    generate_training_report_pdf,
)

def render_reports_page() -> None:
    """Render the reports generation and download panel."""
    render_page_header(
        title="Reports center",
        subtitle="Generate and download audit-ready compliance and performance reports",
        icon="📑",
    )

    # Check if models are trained to allow report generation
    state = get_pipeline_state()
    results = _load_training_results()

    if not results or not state.get("is_trained"):
        render_empty_state(
            title="No Reports Available",
            description="You must train the ML pipeline first to generate compliance and metric reports.",
            icon="📊",
        )
        return

    st.subheader("Available Audit Reports")
    st.write("Generate official compliance and model documentation in PDF or CSV formats.")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 📊 Model Evaluation Reports")
        st.write("Documentation of trained model algorithms and comparative test metrics.")
        
        # 1. Comparison Report
        if st.button("Generate Model Comparison Report (PDF)", use_container_width=True):
            with st.spinner("Compiling PDF..."):
                try:
                    pdf_path = "reports/model_comparison_report.pdf"
                    generate_model_comparison_pdf(results.get("comparison_table", []), pdf_path)
                    st.success("Comparison PDF generated successfully!")
                    with open(pdf_path, "rb") as f:
                        st.download_button(
                            label="📥 Download Comparison PDF",
                            data=f.read(),
                            file_name="model_comparison_report.pdf",
                            mime="application/pdf",
                            use_container_width=True
                        )
                except Exception as e:
                    st.error(f"Failed to generate PDF: {e}")

        # 2. Performance Report
        selected_model = st.selectbox("Select Model for Performance Report", results.get("models_trained", []))
        if st.button("Generate Model Performance Report (PDF)", use_container_width=True):
            with st.spinner("Compiling PDF..."):
                try:
                    pdf_path = "reports/performance_report.pdf"
                    eval_res = results.get("evaluation_results", {}).get(selected_model, {})
                    accuracy = eval_res.get("accuracy", 0.0)
                    f1_macro = eval_res.get("f1_macro", 0.0)
                    per_class = eval_res.get("per_class_metrics", {})
                    
                    generate_performance_pdf(selected_model, per_class, accuracy, f1_macro, pdf_path)
                    st.success("Performance PDF generated successfully!")
                    with open(pdf_path, "rb") as f:
                        st.download_button(
                            label="📥 Download Performance PDF",
                            data=f.read(),
                            file_name=f"{selected_model}_performance_report.pdf",
                            mime="application/pdf",
                            use_container_width=True
                        )
                except Exception as e:
                    st.error(f"Failed to generate PDF: {e}")

    with col2:
        st.markdown("### 📝 Training & Compliance Reports")
        st.write("Detailed metadata logs of training runs and PII dataset profiles.")

        # 3. Training Report
        if st.button("Generate Training Pipeline Report (PDF)", use_container_width=True):
            with st.spinner("Compiling PDF..."):
                try:
                    pdf_path = "reports/training_report.pdf"
                    generate_training_report_pdf(
                        training_duration=results.get("training_duration_seconds", 0.0),
                        dataset_stats=results.get("dataset_stats", {}),
                        best_model=results.get("best_model", ""),
                        best_f1=results.get("best_f1_score", 0.0),
                        output_path=pdf_path
                    )
                    st.success("Training Report PDF generated successfully!")
                    with open(pdf_path, "rb") as f:
                        st.download_button(
                            label="📥 Download Training PDF",
                            data=f.read(),
                            file_name="training_report.pdf",
                            mime="application/pdf",
                            use_container_width=True
                        )
                except Exception as e:
                    st.error(f"Failed to generate PDF: {e}")

        # 4. Raw CSV Exports
        spacer(1)
        st.markdown("### 📥 CSV Data Exports")
        
        # Export Comparison Table
        comp_df = pd.DataFrame(results.get("comparison_table", []))
        csv_data = comp_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="Download Comparison Table (CSV)",
            data=csv_data,
            file_name="model_metrics_comparison.csv",
            mime="text/csv",
            use_container_width=True
        )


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
