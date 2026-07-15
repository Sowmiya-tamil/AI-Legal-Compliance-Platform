"""
frontend/pages/predict_page.py
==============================
Prediction module with CSV upload & batch prediction features.

Allows users to:
  - Scan singular text snippets
  - Upload batch text datasets (CSV)
  - Choose text column to scan
  - Perform inference & analyze compliance
  - Download annotated CSV scanning reports

Author: Automated Legal Compliance Platform
Day: 2 — Ensemble Learning & Optimization
"""

import os
import sys
import time
import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from frontend.components.ui_components import (
    render_divider,
    render_empty_state,
    render_page_header,
    render_section_header,
    render_metric_card,
    spacer,
)
from machine_learning.pipelines.ml_pipeline import get_pipeline_state, load_trained_pipeline
from services.pii_detection import scan_text, get_compliance_assessment

def render_predict_page() -> None:
    """Render the prediction & CSV batch scanner page."""
    render_page_header(
        title="Prediction Center",
        subtitle="Perform single-text or batch CSV scanning for PII entities",
        icon="🔍",
    )

    # Make sure pipeline is loaded
    state = get_pipeline_state()
    classifier = state.get("classifier")

    if classifier is None:
        load_trained_pipeline()
        state = get_pipeline_state()
        classifier = state.get("classifier")

    if classifier is None:
        try:
            from machine_learning.classifiers.pii_classifier import PIIClassifier
            from machine_learning.pipelines.ml_pipeline import _get_config
            cfg = _get_config()
            classifier = PIIClassifier(
                models_dir=cfg["models_dir"],
                random_state=cfg["random_state"],
            )
            # If the trained model exists, load it
            best_model_path = cfg["best_model_path"]
            if os.path.exists(best_model_path):
                classifier.load_best_model(best_model_path)
            
            # Load other models that exist on disk
            from machine_learning.classifiers.pii_classifier import ALL_MODELS
            for m_name in ALL_MODELS:
                m_path = os.path.join(cfg["models_dir"], f"{m_name}.pkl")
                if os.path.exists(m_path) and not classifier.is_model_available(m_name):
                    try:
                        classifier.load_model(m_path)
                    except Exception:
                        pass
            
            from machine_learning.preprocessing.text_preprocessor import TextPreprocessor
            preprocessor = TextPreprocessor(
                random_state=cfg["random_state"],
                test_size=cfg["test_size"],
            )
            
            state.update({
                "classifier": classifier,
                "preprocessor": preprocessor,
                "is_trained": True,
            })
        except Exception as exc:
            st.warning(f"⚠️ Failed to load trained models from disk: {exc}")

    if classifier is None:
        render_empty_state(
            title="Models Not Trained",
            description="ML pipeline is not ready. Train classifiers in the 'Train Models' page.",
            icon="🤖",
        )
        return

    available_models = classifier.get_available_models()
    if not available_models:
        render_empty_state(
            title="No Models Available",
            description="No models are currently loaded. Train classifiers in the 'Train Models' page.",
            icon="🤖",
        )
        return
    selected_model = st.selectbox("Inference Model", available_models)

    tab_single, tab_batch = st.tabs(["📄 Single Scan", "🗄️ Batch CSV Scanner"])

    with tab_single:
        _render_single_scan(selected_model)

    with tab_batch:
        _render_batch_scan(selected_model)


def _render_single_scan(model_name: str) -> None:
    """Render single text scan tab."""
    st.subheader("Analyze Text Snippet")
    text_input = st.text_area("Input Text", placeholder="Enter compliance document content here...", height=150)
    
    if st.button("🛡️ Scan Content", type="primary"):
        if not text_input.strip():
            st.warning("Please enter some text to scan.")
            return

        with st.spinner("Scanning for sensitive data..."):
            start_time = time.perf_counter()
            scan_res = scan_text(text_input, ml_model_name=model_name)
            comp_res = get_compliance_assessment(scan_res)
            duration = (time.perf_counter() - start_time) * 1000

        # Stats Cards
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            render_metric_card("Risk Score", f"{scan_res['risk_score'] * 100:.1f}%", "⚠️", "#E74C3C" if scan_res['risk_score'] > 0.4 else "#2ECC71")
        with col2:
            render_metric_card("Risk Level", scan_res["risk_level"], "🚦", "#E74C3C" if scan_res["risk_level"] in ["HIGH", "CRITICAL"] else "#2ECC71")
        with col3:
            render_metric_card("Compliance", f"{comp_res['overall_score'] * 100:.1f}%", "🛡️", "#2ECC71" if comp_res['overall_score'] > 0.8 else "#F39C12")
        with col4:
            render_metric_card("Entities Found", str(scan_res["total_entities_detected"]), "🔍", "#3ECFCF")

        spacer(1)

        col_left, col_right = st.columns(2)
        with col_left:
            st.subheader("GDPR & CCPA Status")
            st.markdown(f"**GDPR Compliance Verdict:** {'✅ COMPLIANT' if comp_res['gdpr_compliant'] else '❌ NON-COMPLIANT'}")
            st.markdown(f"**CCPA Compliance Verdict:** {'✅ COMPLIANT' if comp_res['ccpa_compliant'] else '❌ NON-COMPLIANT'}")
            st.markdown(f"**Processing Duration:** {duration:.1f}ms")

        with col_right:
            st.subheader("Remediation Roadmap")
            for rec in comp_res["recommendations"]:
                st.write(f"- {rec}")

        # Entities table
        if scan_res["total_entities_detected"] > 0:
            spacer(1)
            st.subheader("Detected PII Entities")
            df_ent = pd.DataFrame(scan_res["entities"])
            st.dataframe(
                df_ent[["entity_type", "entity_text", "confidence", "detection_method"]],
                use_container_width=True,
                hide_index=True
            )


def _render_batch_scan(model_name: str) -> None:
    """Render batch CSV scan tab."""
    st.subheader("Upload Batch Corpus File")
    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.write(f"Loaded CSV with {len(df):,} rows.")
            
            # Select column
            columns = list(df.columns)
            text_column = st.selectbox("Select Text Column to Scan", columns)
            
            if st.button("🚀 Process Batch Scan", type="primary"):
                progress_text = "Processing CSV batch scan..."
                progress_bar = st.progress(0, text=progress_text)
                
                results_list = []
                risk_scores = []
                risk_levels = []
                compliance_scores = []
                detected_entities_counts = []
                
                for idx, row in df.iterrows():
                    text_val = str(row[text_column])
                    if not text_val.strip() or len(text_val) < 3:
                        risk_scores.append(0.0)
                        risk_levels.append("LOW")
                        compliance_scores.append(1.0)
                        detected_entities_counts.append(0)
                        results_list.append("[]")
                        continue
                    
                    scan_res = scan_text(text_val, ml_model_name=model_name)
                    comp_res = get_compliance_assessment(scan_res)
                    
                    risk_scores.append(scan_res["risk_score"])
                    risk_levels.append(scan_res["risk_level"])
                    compliance_scores.append(comp_res["overall_score"])
                    detected_entities_counts.append(scan_res["total_entities_detected"])
                    
                    # Store serialized entities list
                    ent_summary = [f"{e['entity_type']}:{e['entity_text']}" for e in scan_res["entities"]]
                    results_list.append(", ".join(ent_summary))
                    
                    # Update progress
                    pct = int(((idx + 1) / len(df)) * 100)
                    progress_bar.progress(pct, text=f"Scanning row {idx+1}/{len(df)}...")

                progress_bar.progress(100, text="Scan complete!")
                
                # Update DataFrame
                df["risk_score"] = risk_scores
                df["risk_level"] = risk_levels
                df["compliance_score"] = compliance_scores
                df["pii_entities_detected"] = detected_entities_counts
                df["pii_details"] = results_list
                
                st.success("Batch scan complete!")
                
                # Visual summary
                spacer(1)
                st.subheader("Batch Scan Results Summary")
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    avg_risk = df["risk_score"].mean() * 100
                    render_metric_card("Average Risk", f"{avg_risk:.1f}%", "⚠️", "#E74C3C" if avg_risk > 40 else "#2ECC71")
                with col2:
                    avg_comp = df["compliance_score"].mean() * 100
                    render_metric_card("Average Compliance", f"{avg_comp:.1f}%", "🛡️", "#2ECC71" if avg_comp > 80 else "#F39C12")
                with col3:
                    total_detected = df["pii_entities_detected"].sum()
                    render_metric_card("Total Entities Detected", f"{total_detected:,}", "🔍", "#3ECFCF")
                
                # Preview output
                spacer(1)
                st.dataframe(df.head(20), use_container_width=True)
                
                # Download link
                csv_data = df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 Download Scanning Results as CSV",
                    data=csv_data,
                    file_name="pii_scan_results.csv",
                    mime="text/csv",
                    use_container_width=True
                )
                
        except Exception as e:
            st.error(f"Failed to process CSV file: {e}")
