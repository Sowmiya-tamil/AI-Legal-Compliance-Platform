"""
frontend/pages/scan.py
=======================
PII Scanner page — text and file-based PII detection with full result display.

Features:
  - Text input scanning
  - File upload scanning (.txt)
  - Entity visualization with confidence scores
  - Risk level display
  - Compliance recommendations
  - Downloadable results

Author: Automated Legal Compliance Platform
Day: 1 — Machine Learning Foundation
"""

import json
import os
import sys
from typing import Dict, List, Optional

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
    render_pii_entity_chip,
    render_risk_badge,
    render_section_header,
    render_warning_banner,
    spacer,
)

_SAMPLE_TEXTS = [
    "Please contact John Smith at john.smith@gmail.com or +91-9876543210. "
    "His Aadhaar is 2345 6789 0123 and PAN is ABCDE1234F.",

    "The payment was charged to credit card 4532 1234 5678 9012. "
    "Customer address: 42, MG Road, Bangalore, Karnataka 560001.",

    "Passport number A1234567 was submitted along with date of birth 15/08/1985. "
    "Ms. Priya Mehta works at Tata Consultancy Services Limited.",

    "The quarterly financial report shows a 15% increase in revenue. "
    "The audit committee reviewed the internal controls and found them satisfactory.",
]


def render_scan_page() -> None:
    """Render the PII Scanner page."""

    render_page_header(
        title="PII Scanner",
        subtitle="Detect Personally Identifiable Information using ML + Regex pattern matching.",
        icon="🔍",
    )

    # ── Pipeline Check ────────────────────────────────────────────────────────
    pipeline_ready = _check_pipeline()
    if not pipeline_ready:
        render_warning_banner(
            "ML Pipeline not trained. Regex-only scanning is available. "
            "Go to Dashboard → Train ML Models for full AI-powered scanning."
        )

    # ── Input Tabs ────────────────────────────────────────────────────────────
    render_section_header("Input", "📝")
    input_tab, file_tab, sample_tab = st.tabs(["✏️ Enter Text", "📄 Upload File", "💡 Try Samples"])

    scan_result = None
    input_text = None

    # ── Text Input Tab ────────────────────────────────────────────────────────
    with input_tab:
        input_text_raw = st.text_area(
            "Paste text to scan for PII",
            height=180,
            placeholder=(
                "Example: Please contact John Smith at john@gmail.com "
                "or call +91-9876543210."
            ),
            key="scan_text_input",
        )
        col_btn, col_opt1, col_opt2, _ = st.columns([1, 1, 1, 3])
        with col_btn:
            scan_btn = st.button("🔍 Scan Text", use_container_width=True, key="btn_scan_text")
        with col_opt1:
            use_ml = st.toggle("Use ML", value=True, key="tog_ml")
        with col_opt2:
            use_regex = st.toggle("Use Regex", value=True, key="tog_regex")

        if scan_btn and input_text_raw:
            input_text = input_text_raw.strip()
            scan_result = _run_scan(input_text, use_ml=use_ml, use_regex=use_regex)

    # ── File Upload Tab ───────────────────────────────────────────────────────
    with file_tab:
        uploaded_file = st.file_uploader(
            "Upload a plain text file (.txt)",
            type=["txt"],
            key="scan_file_upload",
        )
        col_fbtn, _ = st.columns([1, 4])
        with col_fbtn:
            file_scan_btn = st.button(
                "🔍 Scan File", use_container_width=True, key="btn_scan_file"
            )

        if file_scan_btn and uploaded_file:
            try:
                content = uploaded_file.read().decode("utf-8", errors="replace").strip()
                input_text = content
                scan_result = _run_scan(content, use_ml=True, use_regex=True)
            except Exception as exc:
                st.error(f"File read error: {exc}")

    # ── Sample Text Tab ───────────────────────────────────────────────────────
    with sample_tab:
        render_info_banner(
            "These samples demonstrate various PII types for testing the scanner."
        )
        for i, sample in enumerate(_SAMPLE_TEXTS):
            col_text, col_btn = st.columns([5, 1])
            with col_text:
                st.markdown(
                    f"""<div style="
                        background: rgba(108,99,255,0.06);
                        border: 1px solid rgba(108,99,255,0.2);
                        border-radius: 8px; padding: 0.75rem 1rem;
                        font-size: 0.85rem; line-height: 1.6;
                    ">{sample}</div>""",
                    unsafe_allow_html=True,
                )
            with col_btn:
                spacer(1)
                if st.button("Scan", key=f"sample_btn_{i}", use_container_width=True):
                    input_text = sample
                    scan_result = _run_scan(sample, use_ml=True, use_regex=True)

    # ── Results Display ───────────────────────────────────────────────────────
    if scan_result:
        _render_scan_results(scan_result, input_text)


def _run_scan(text: str, use_ml: bool = True, use_regex: bool = True) -> Optional[Dict]:
    """
    Execute PII scan and return results.

    Args:
        text:      Input text.
        use_ml:    Use ML-based detection.
        use_regex: Use regex-based detection.

    Returns:
        Dict: Scan results, or None on failure.
    """
    if len(text.strip()) < 5:
        st.error("Text must be at least 5 characters long.")
        return None

    with st.spinner("🔍 Scanning for PII..."):
        try:
            from services.pii_detection import scan_text, get_compliance_assessment
            result = scan_text(text, use_regex=use_regex, use_ml=use_ml)
            result["compliance"] = get_compliance_assessment(result)
            return result
        except Exception as exc:
            st.error(f"Scan error: {exc}")
            return None


def _render_scan_results(result: Dict, input_text: str) -> None:
    """Render the complete scan result display."""

    render_divider()
    render_section_header("Scan Results", "📊")

    # ── Summary Metrics ───────────────────────────────────────────────────────
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        render_metric_card(
            "Entities Found",
            str(result["total_entities_detected"]),
            "🔎",
            "#6C63FF",
        )
    with col2:
        render_metric_card(
            "Categories",
            str(len(result["pii_categories_found"])),
            "🏷️",
            "#3ECFCF",
        )
    with col3:
        render_metric_card(
            "Risk Score",
            f"{result['risk_score']:.0%}",
            "⚠️",
            _risk_color(result["risk_level"]),
        )
    with col4:
        render_metric_card(
            "Processing Time",
            f"{result['processing_time_ms']:.1f}ms",
            "⚡",
            "#2ECC71",
        )

    spacer(1)
    render_risk_badge(result["risk_level"])
    spacer(1)

    # ── Category Breakdown Chart ──────────────────────────────────────────────
    if result["pii_categories_found"]:
        render_section_header("Detected PII Categories", "📈")

        categories = result["pii_categories_found"]

        _LABEL_COLORS = {
            "EMAIL": "#3ECFCF", "PHONE": "#6C63FF", "AADHAAR": "#E74C3C",
            "PAN": "#E67E22", "PASSPORT": "#9B59B6", "CREDIT_CARD": "#C0392B",
            "ADDRESS": "#2ECC71", "PERSON_NAME": "#3498DB", "ORGANIZATION": "#1ABC9C",
            "DOB": "#F39C12", "NON_SENSITIVE": "#95A5A6",
        }

        col_chart, col_entities = st.columns([2, 3])

        with col_chart:
            fig = go.Figure(
                go.Bar(
                    x=list(categories.values()),
                    y=list(categories.keys()),
                    orientation="h",
                    marker=dict(
                        color=[_LABEL_COLORS.get(k, "#6C63FF") for k in categories.keys()],
                        line=dict(color="rgba(0,0,0,0)", width=0),
                    ),
                    text=list(categories.values()),
                    textposition="outside",
                )
            )
            fig.update_layout(
                template="plotly_dark",
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                height=max(200, len(categories) * 50),
                margin=dict(l=10, r=40, t=20, b=20),
                xaxis_title="Count",
                showlegend=False,
            )
            st.plotly_chart(fig, use_container_width=True)

        with col_entities:
            # Entity chips
            st.markdown("**Detected Entity Types:**")
            st.markdown("<div style='display:flex; flex-wrap:wrap; gap:4px;'>", unsafe_allow_html=True)
            for pii_type, count in categories.items():
                render_pii_entity_chip(f"{pii_type} ({count})", 1.0)
            st.markdown("</div>", unsafe_allow_html=True)

    # ── Entity Details Table ──────────────────────────────────────────────────
    render_section_header("Entity Details", "🔬")

    if result["entities"]:
        entities_data = []
        for ent in result["entities"]:
            entities_data.append({
                "Entity Text": ent.get("entity_text", "")[:60],
                "PII Type": ent.get("entity_type", ""),
                "Confidence": f"{ent.get('confidence', 0):.0%}",
                "Method": ent.get("detection_method", "ML"),
                "Context": (ent.get("context_snippet") or "")[:80],
            })

        import pandas as pd
        st.dataframe(
            pd.DataFrame(entities_data),
            use_container_width=True,
            hide_index=True,
            column_config={
                "Entity Text": st.column_config.TextColumn(width="medium"),
                "PII Type": st.column_config.TextColumn(width="small"),
                "Confidence": st.column_config.TextColumn(width="small"),
                "Method": st.column_config.TextColumn(width="small"),
                "Context": st.column_config.TextColumn(width="large"),
            },
        )
    else:
        render_info_banner("No PII entities detected in the provided text.")

    render_divider()

    # ── Compliance Assessment ─────────────────────────────────────────────────
    if "compliance" in result:
        render_section_header("Compliance Assessment", "⚖️")
        comp = result["compliance"]

        col_gdpr, col_ccpa = st.columns(2)
        with col_gdpr:
            gdpr_ok = comp.get("gdpr_compliant", True)
            st.markdown(
                f"""<div style="
                    background: {'rgba(46,204,113,0.1)' if gdpr_ok else 'rgba(231,76,60,0.1)'};
                    border: 2px solid {'#2ECC71' if gdpr_ok else '#E74C3C'};
                    border-radius: 10px; padding: 1rem; text-align: center;
                ">
                    <div style="font-size:2rem;">{'✅' if gdpr_ok else '❌'}</div>
                    <p style="margin:0.5rem 0 0; font-weight:700; color:{'#2ECC71' if gdpr_ok else '#E74C3C'};">
                        GDPR {'Compliant' if gdpr_ok else 'Non-Compliant'}
                    </p>
                </div>""",
                unsafe_allow_html=True,
            )
        with col_ccpa:
            ccpa_ok = comp.get("ccpa_compliant", True)
            st.markdown(
                f"""<div style="
                    background: {'rgba(46,204,113,0.1)' if ccpa_ok else 'rgba(231,76,60,0.1)'};
                    border: 2px solid {'#2ECC71' if ccpa_ok else '#E74C3C'};
                    border-radius: 10px; padding: 1rem; text-align: center;
                ">
                    <div style="font-size:2rem;">{'✅' if ccpa_ok else '❌'}</div>
                    <p style="margin:0.5rem 0 0; font-weight:700; color:{'#2ECC71' if ccpa_ok else '#E74C3C'};">
                        CCPA {'Compliant' if ccpa_ok else 'Non-Compliant'}
                    </p>
                </div>""",
                unsafe_allow_html=True,
            )

        spacer(1)
        st.markdown("**📋 Recommendations:**")
        for rec in comp.get("recommendations", []):
            st.markdown(f"- {rec}")

    render_divider()

    # ── Download Results ──────────────────────────────────────────────────────
    render_section_header("Export Results", "💾")
    col_dl, _ = st.columns([1, 4])
    with col_dl:
        export_data = {
            "scan_result": {
                k: v for k, v in result.items()
                if k != "original_text"
            }
        }
        st.download_button(
            label="⬇️ Download JSON",
            data=json.dumps(export_data, indent=2, default=str),
            file_name="pii_scan_result.json",
            mime="application/json",
            use_container_width=True,
        )

    spacer(2)


def _check_pipeline() -> bool:
    """Check if the ML pipeline is ready."""
    try:
        from machine_learning.pipelines.ml_pipeline import is_pipeline_ready, load_trained_pipeline
        if not is_pipeline_ready():
            load_trained_pipeline()
        return is_pipeline_ready()
    except Exception:
        return False


def _risk_color(risk_level: str) -> str:
    """Return hex color for a risk level string."""
    return {
        "LOW": "#2ECC71",
        "MEDIUM": "#F39C12",
        "HIGH": "#E67E22",
        "CRITICAL": "#E74C3C",
    }.get(risk_level.upper(), "#6C63FF")
