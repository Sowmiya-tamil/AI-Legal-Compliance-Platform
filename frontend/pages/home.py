"""
frontend/pages/home.py
=======================
Dashboard / Home page for the Legal Compliance Platform.

Displays:
  - Platform overview and key metrics
  - ML pipeline status
  - System health indicators
  - Quick action launcher
  - Recent activity summary

Author: Automated Legal Compliance Platform
Day: 1 — Machine Learning Foundation
"""

import os
import sys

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


def render_home_page() -> None:
    """Render the main dashboard/home page."""

    render_page_header(
        title="Compliance Dashboard",
        subtitle="Automated Legal Compliance for Data Privacy Regulations (GDPR & CCPA)",
        icon="🛡️",
    )

    # ── Platform Status Row ────────────────────────────────────────────────────
    render_section_header("Platform Status", "🔍")

    col1, col2, col3, col4 = st.columns(4)

    pipeline_ready = _check_pipeline_status()
    db_ok = _check_db_status()

    with col1:
        render_metric_card(
            title="ML Pipeline",
            value="✓ Ready" if pipeline_ready else "⚡ Untrained",
            icon="🤖",
            color="#2ECC71" if pipeline_ready else "#F39C12",
        )
    with col2:
        render_metric_card(
            title="Database",
            value="✓ Connected" if db_ok else "✗ Error",
            icon="🗄️",
            color="#2ECC71" if db_ok else "#E74C3C",
        )
    with col3:
        total_scans = _get_total_scans()
        render_metric_card(
            title="Total Scans",
            value=f"{total_scans:,}",
            icon="📄",
            color="#6C63FF",
        )
    with col4:
        active_model = _get_active_model_name()
        render_metric_card(
            title="Active Model",
            value=active_model,
            icon="🎯",
            color="#3ECFCF",
        )

    spacer(1)

    # ── Pipeline Action ────────────────────────────────────────────────────────
    if not pipeline_ready:
        render_warning_banner(
            "ML Pipeline is not trained yet. Train models to enable PII detection."
        )
        st.markdown("<br>", unsafe_allow_html=True)
        col_btn, col_spacer = st.columns([1, 3])
        with col_btn:
            if st.button("🚀 Train ML Models", use_container_width=True):
                _train_models_from_ui()
    else:
        render_info_banner(
            "Pipeline is ready. Use the PII Scanner page to scan text or upload documents."
        )

    render_divider()

    # ── Key Statistics ─────────────────────────────────────────────────────────
    render_section_header("Compliance Statistics", "📊")

    stats = _get_compliance_stats()
    col1, col2, col3 = st.columns(3)

    with col1:
        render_metric_card(
            title="GDPR Violations",
            value=str(stats.get("gdpr_violations", 0)),
            icon="🇪🇺",
            color="#E74C3C",
        )
    with col2:
        render_metric_card(
            title="CCPA Violations",
            value=str(stats.get("ccpa_violations", 0)),
            icon="🇺🇸",
            color="#E67E22",
        )
    with col3:
        render_metric_card(
            title="PII Entities Found",
            value=str(stats.get("total_pii_entities", 0)),
            icon="🔎",
            color="#9B59B6",
        )

    spacer(1)
    render_divider()

    # ── Project Overview ───────────────────────────────────────────────────────
    render_section_header("Project Overview", "📋")

    col_info, col_stack = st.columns([3, 2])

    with col_info:
        st.markdown(
            """
            <div style="
                background: linear-gradient(135deg, rgba(108,99,255,0.06), rgba(62,207,207,0.03));
                border: 1px solid rgba(108,99,255,0.15);
                border-radius: 12px;
                padding: 1.5rem;
            ">
            <h4 style="color:#6C63FF; margin-top:0;">What This Platform Does</h4>
            <ul style="margin:0; padding-left:1.2rem; line-height:2;">
                <li>🔍 <b>Detects PII</b> — Email, Phone, Aadhaar, PAN, Passport, Credit Card,
                    Address, Name, Organization, Date of Birth</li>
                <li>📊 <b>Classifies Risk</b> — LOW / MEDIUM / HIGH / CRITICAL</li>
                <li>⚖️ <b>Evaluates Compliance</b> — GDPR Articles & CCPA Sections</li>
                <li>📋 <b>Generates Reports</b> — Audit-ready compliance reports</li>
                <li>🤖 <b>AI-Powered</b> — ML + Regex + NLP + RAG + Agentic AI</li>
            </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_stack:
        st.markdown(
            """
            <div style="
                background: linear-gradient(135deg, rgba(62,207,207,0.06), rgba(108,99,255,0.03));
                border: 1px solid rgba(62,207,207,0.2);
                border-radius: 12px;
                padding: 1.5rem;
            ">
            <h4 style="color:#3ECFCF; margin-top:0;">Tech Stack</h4>
            <div style="display:flex; flex-wrap:wrap; gap:0.4rem;">
            """ + "".join([
                f'<span style="background:rgba(108,99,255,0.15);border:1px solid rgba(108,99,255,0.3);'
                f'border-radius:20px;padding:0.2rem 0.7rem;font-size:0.75rem;font-weight:600;">{tech}</span>'
                for tech in [
                    "FastAPI", "Streamlit", "SQLite", "Scikit-learn",
                    "TF-IDF", "Pydantic", "JWT", "Plotly",
                ]
            ]) + """
            </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_divider()

    # ── Execution Roadmap ──────────────────────────────────────────────────────
    render_section_header("9-Day Execution Roadmap", "🗺️")

    phases = [
        ("Day 1", "ML Foundation", "Sklearn + TF-IDF + FastAPI + Streamlit", "✅", "#2ECC71"),
        ("Day 2", "Ensemble + Dashboard", "XGBoost + Optuna + Interactive Charts", "🔜", "#6C63FF"),
        ("Day 3", "Deep Learning", "Keras LSTM + API Hardening", "🔜", "#6C63FF"),
        ("Day 4", "Sequence Models", "GRU + Attention + CRF", "🔜", "#6C63FF"),
        ("Day 5", "NLP", "spaCy NER + BERT", "🔜", "#6C63FF"),
        ("Day 6", "Small LLMs", "Ollama Phi-3 + TinyLlama", "🔜", "#6C63FF"),
        ("Day 7", "Low-Level Design", "Patterns + Tests + Caching", "🔜", "#6C63FF"),
        ("Day 8", "RAG", "LangChain + FAISS + ChromaDB", "🔜", "#6C63FF"),
        ("Day 9", "Agentic AI", "ReAct + Tool-calling + Automation", "🔜", "#6C63FF"),
    ]

    cols = st.columns(3)
    for i, (day, title, desc, status, color) in enumerate(phases):
        with cols[i % 3]:
            st.markdown(
                f"""
                <div style="
                    background: rgba({108 if color == '#6C63FF' else 46},{99 if color == '#6C63FF' else 204},{255 if color == '#6C63FF' else 113},0.08);
                    border: 1px solid {color}44;
                    border-top: 3px solid {color};
                    border-radius: 10px;
                    padding: 1rem;
                    margin-bottom: 0.8rem;
                    transition: all 0.3s ease;
                ">
                    <div style="font-size:0.7rem; font-weight:700; color:{color}; text-transform:uppercase;">{day} {status}</div>
                    <p style="margin:0.3rem 0 0.2rem; font-weight:700; font-size:0.9rem;">{title}</p>
                    <p style="margin:0; font-size:0.75rem; opacity:0.65;">{desc}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    spacer(2)


# ── Helper Functions ──────────────────────────────────────────────────────────

def _check_pipeline_status() -> bool:
    """Check if the ML pipeline is trained and ready."""
    try:
        from machine_learning.pipelines.ml_pipeline import is_pipeline_ready, load_trained_pipeline
        if not is_pipeline_ready():
            load_trained_pipeline()
        return is_pipeline_ready()
    except Exception:
        return False


def _check_db_status() -> bool:
    """Check database connectivity."""
    try:
        from database.database import check_db_connection
        return check_db_connection()
    except Exception:
        return False


def _get_total_scans() -> int:
    """Return total number of scans from the database."""
    try:
        from database.database import get_db_context
        from database.models.models import ScanResult
        from sqlalchemy import func
        with get_db_context() as db:
            return db.query(func.count(ScanResult.id)).scalar() or 0
    except Exception:
        return 0


def _get_active_model_name() -> str:
    """Return the active model name from pipeline or DB."""
    try:
        from machine_learning.pipelines.ml_pipeline import get_pipeline_state
        state = get_pipeline_state()
        return state.get("best_model_name", "N/A") or "N/A"
    except Exception:
        return "N/A"


def _get_compliance_stats() -> dict:
    """Return aggregate compliance statistics from the database."""
    try:
        from database.database import get_db_context
        from database.models.models import ComplianceRecord, PiiEntity
        from sqlalchemy import func
        with get_db_context() as db:
            gdpr_violations = (
                db.query(func.count(ComplianceRecord.id))
                .filter(ComplianceRecord.gdpr_compliant == False)
                .scalar() or 0
            )
            ccpa_violations = (
                db.query(func.count(ComplianceRecord.id))
                .filter(ComplianceRecord.ccpa_compliant == False)
                .scalar() or 0
            )
            total_pii = db.query(func.count(PiiEntity.id)).scalar() or 0
            return {
                "gdpr_violations": gdpr_violations,
                "ccpa_violations": ccpa_violations,
                "total_pii_entities": total_pii,
            }
    except Exception:
        return {"gdpr_violations": 0, "ccpa_violations": 0, "total_pii_entities": 0}


def _train_models_from_ui() -> None:
    """Trigger ML model training from the UI with progress display."""
    with st.spinner("🚀 Training ML models... This may take 1–3 minutes."):
        try:
            from machine_learning.pipelines.ml_pipeline import run_training_pipeline
            results = run_training_pipeline(
                force_regenerate_dataset=False, force_retrain=True
            )
            st.success(
                f"✅ Training complete! Best model: **{results['best_model']}** "
                f"(F1={results['best_f1_score']:.4f}) in {results['training_duration_seconds']:.1f}s"
            )
            st.rerun()
        except Exception as exc:
            st.error(f"Training failed: {exc}")
