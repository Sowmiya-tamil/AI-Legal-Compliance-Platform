"""
utils/pdf_generator.py
======================
Generates professional PDF compliance and model reports using fpdf2.

Supports:
  - Model Comparison Report
  - Model Performance Report
  - Training Pipeline Report
  - Scan / Prediction Compliance Report

Author: Automated Legal Compliance Platform
Day: 2 — Ensemble Learning & Optimization
"""

import os
from datetime import datetime, timezone
from typing import Dict, List, Any, Optional
from fpdf import FPDF

from utils.logger import get_logger

logger = get_logger(__name__)


class CompliancePDFReport(FPDF):
    """Custom FPDF class with header, footer, and styling."""

    def __init__(self, title_text: str):
        super().__init__()
        self.title_text = title_text
        self.set_auto_page_break(auto=True, margin=15)
        self.alias_nb_pages()

    def header(self):
        # Top banner background color (Primary dark blue)
        self.set_fill_color(13, 27, 42)
        self.rect(0, 0, 210, 35, "F")

        # Header Text
        self.set_text_color(255, 255, 255)
        self.set_font("helvetica", "B", 16)
        self.set_xy(15, 10)
        self.cell(0, 10, "AUTOMATED LEGAL COMPLIANCE PLATFORM", ln=True)

        self.set_font("helvetica", "", 10)
        self.set_xy(15, 20)
        self.cell(0, 5, self.title_text, ln=True)

        # Date stamp
        self.set_font("helvetica", "I", 8)
        self.set_xy(150, 15)
        self.cell(45, 5, f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}", align="R")

        self.set_text_color(0, 0, 0)
        self.ln(20)

    def footer(self):
        # Footer line
        self.set_draw_color(180, 180, 180)
        self.line(15, 280, 195, 280)

        # Position at 1.5 cm from bottom
        self.set_y(-15)
        self.set_font("helvetica", "I", 8)
        self.set_text_color(120, 120, 120)
        self.cell(0, 10, f"Page {self.page_no()}/{{nb}} | Confidential Compliance Report", align="C")

    def chapter_title(self, label: str):
        self.ln(4)
        self.set_font("helvetica", "B", 12)
        # Primary accent color (deep blue)
        self.set_text_color(27, 38, 59)
        self.cell(0, 8, label, ln=True)
        self.set_text_color(0, 0, 0)
        # Accent line below title
        self.set_draw_color(27, 38, 59)
        self.line(self.get_x(), self.get_y(), self.get_x() + 50, self.get_y())
        self.ln(3)

    def create_table(self, headers: List[str], data: List[List[str]], col_widths: List[int]):
        """Render a clean structured grid table."""
        self.set_font("helvetica", "B", 9)
        # Header Row Background (Accent)
        self.set_fill_color(65, 90, 119)
        self.set_text_color(255, 255, 255)

        for i, header in enumerate(headers):
            self.cell(col_widths[i], 7, header, border=1, align="C", fill=True)
        self.ln()

        self.set_font("helvetica", "", 9)
        self.set_text_color(0, 0, 0)

        fill = False
        for row in data:
            self.set_fill_color(244, 245, 247) # Alternating light grey row background
            for i, val in enumerate(row):
                self.cell(col_widths[i], 6, str(val), border=1, align="L", fill=fill)
            self.ln()
            fill = not fill
        self.ln(2)


def generate_model_comparison_pdf(
    comparison_table: List[Dict[str, Any]],
    output_path: str = "reports/model_comparison_report.pdf",
) -> str:
    """Generate model comparison report PDF."""
    pdf = CompliancePDFReport("Day 2 Model Suite Performance Comparison")
    pdf.add_page()
    pdf.chapter_title("Model Suite Overview")
    
    pdf.set_font("helvetica", "", 10)
    pdf.multi_cell(0, 5, (
        "This report outlines the comparative evaluation of all trained classifiers "
        "on the legal compliance classification task. The model suite consists of Day 1 "
        "baselines alongside Day 2 optimized ensemble classifiers (Random Forest, "
        "Gradient Boosting, XGBoost, and LightGBM). Metrics are computed on an independent "
        "stratified holdout test set."
    ))
    pdf.ln(5)

    headers = ["Model", "Accuracy", "F1 (Macro)", "Precision", "Recall", "ROC-AUC"]
    col_widths = [45, 27, 27, 27, 27, 27]
    
    data = []
    for row in comparison_table:
        data.append([
            row.get("Model", "N/A"),
            row.get("Accuracy", "0.0"),
            row.get("F1 (Macro)", "0.0"),
            row.get("Precision", "0.0"),
            row.get("Recall", "0.0"),
            row.get("ROC-AUC", "N/A") or "N/A",
        ])

    pdf.create_table(headers, data, col_widths)

    pdf.chapter_title("Key Performance Highlights")
    pdf.set_font("helvetica", "", 10)
    
    best_model = comparison_table[0] if comparison_table else {}
    pdf.multi_cell(0, 5, (
        f"The best performing model is {best_model.get('Model', 'N/A')} "
        f"with a Macro F1 score of {best_model.get('F1 (Macro)', 'N/A')} and an Accuracy "
        f"of {best_model.get('Accuracy', 'N/A')}.\n\n"
        "Optimized ensemble classifiers (XGBoost/LightGBM) typically present improved context sensitivity "
        "over simple baseline classifiers on rare PII categories."
    ))

    pdf.output(output_path)
    logger.info("Saved Model Comparison PDF: %s", output_path)
    return output_path


def generate_performance_pdf(
    model_name: str,
    per_class_metrics: Dict[str, Dict[str, Any]],
    accuracy: float,
    f1_macro: float,
    output_path: str = "reports/performance_report.pdf",
) -> str:
    """Generate model performance details PDF."""
    pdf = CompliancePDFReport(f"Performance Analysis - {model_name.replace('_', ' ').title()}")
    pdf.add_page()
    pdf.chapter_title("Global Performance Metrics")
    
    pdf.set_font("helvetica", "B", 10)
    pdf.cell(50, 6, "Overall Accuracy:", ln=False)
    pdf.set_font("helvetica", "", 10)
    pdf.cell(50, 6, f"{accuracy:.4f}", ln=True)

    pdf.set_font("helvetica", "B", 10)
    pdf.cell(50, 6, "Macro F1-Score:", ln=False)
    pdf.set_font("helvetica", "", 10)
    pdf.cell(50, 6, f"{f1_macro:.4f}", ln=True)
    pdf.ln(5)

    pdf.chapter_title("Per-Class Metric Breakdowns")
    headers = ["Class Category", "Precision", "Recall", "F1-Score", "Support"]
    col_widths = [55, 30, 30, 30, 35]

    data = []
    for cls_name, metrics in per_class_metrics.items():
        data.append([
            cls_name,
            f"{metrics.get('precision', 0.0):.4f}",
            f"{metrics.get('recall', 0.0):.4f}",
            f"{metrics.get('f1_score', 0.0):.4f}",
            str(metrics.get("support", 0)),
        ])

    pdf.create_table(headers, data, col_widths)
    pdf.output(output_path)
    logger.info("Saved Performance Details PDF: %s", output_path)
    return output_path


def generate_training_report_pdf(
    training_duration: float,
    dataset_stats: Dict[str, Any],
    best_model: str,
    best_f1: float,
    output_path: str = "reports/training_report.pdf",
) -> str:
    """Generate model training run details PDF."""
    pdf = CompliancePDFReport("Model Training Pipeline Log Report")
    pdf.add_page()
    
    pdf.chapter_title("Training Environment Summary")
    pdf.set_font("helvetica", "B", 10)
    pdf.cell(50, 6, "Active Deployment Model:", ln=False)
    pdf.set_font("helvetica", "", 10)
    pdf.cell(50, 6, f"{best_model}", ln=True)

    pdf.set_font("helvetica", "B", 10)
    pdf.cell(50, 6, "Best Training F1-Score:", ln=False)
    pdf.set_font("helvetica", "", 10)
    pdf.cell(50, 6, f"{best_f1:.4f}", ln=True)

    pdf.set_font("helvetica", "B", 10)
    pdf.cell(50, 6, "Total Duration (Seconds):", ln=False)
    pdf.set_font("helvetica", "", 10)
    pdf.cell(50, 6, f"{training_duration:.2f}s", ln=True)
    pdf.ln(5)

    pdf.chapter_title("Dataset Statistics")
    pdf.set_font("helvetica", "B", 10)
    pdf.cell(50, 6, "Total Samples:", ln=False)
    pdf.set_font("helvetica", "", 10)
    pdf.cell(50, 6, str(dataset_stats.get("total_samples", 0)), ln=True)

    pdf.set_font("helvetica", "B", 10)
    pdf.cell(50, 6, "Unique Classes:", ln=False)
    pdf.set_font("helvetica", "", 10)
    pdf.cell(50, 6, str(dataset_stats.get("num_classes", 0)), ln=True)
    pdf.ln(5)

    # Render class distribution
    pdf.chapter_title("Target Class Distribution")
    headers = ["Class Label", "Sample Count", "Percentage"]
    col_widths = [65, 55, 60]
    data = []
    
    total = dataset_stats.get("total_samples", 1)
    dist = dataset_stats.get("class_distribution", {})
    for label, count in dist.items():
        pct = (count / total) * 100
        data.append([label, str(count), f"{pct:.2f}%"])

    pdf.create_table(headers, data, col_widths)
    pdf.output(output_path)
    logger.info("Saved Training Report PDF: %s", output_path)
    return output_path


def generate_prediction_report_pdf(
    filename: str,
    text_length: int,
    pii_entities: List[Dict[str, Any]],
    risk_score: float,
    risk_level: str,
    gdpr_compliant: bool,
    ccpa_compliant: bool,
    recommendations: List[str],
    output_path: str = "reports/prediction_report.pdf",
) -> str:
    """Generate scanning prediction compliance evaluation PDF."""
    pdf = CompliancePDFReport("PII Audit Scan & Regulatory Compliance Report")
    pdf.add_page()
    
    pdf.chapter_title("Document Metadata")
    pdf.set_font("helvetica", "B", 10)
    pdf.cell(50, 6, "Target Identifier:", ln=False)
    pdf.set_font("helvetica", "", 10)
    pdf.cell(50, 6, filename, ln=True)

    pdf.set_font("helvetica", "B", 10)
    pdf.cell(50, 6, "Character Count:", ln=False)
    pdf.set_font("helvetica", "", 10)
    pdf.cell(50, 6, str(text_length), ln=True)

    pdf.set_font("helvetica", "B", 10)
    pdf.cell(50, 6, "Overall Risk Score:", ln=False)
    pdf.set_font("helvetica", "", 10)
    pdf.cell(50, 6, f"{risk_score * 100:.1f}%", ln=True)

    pdf.set_font("helvetica", "B", 10)
    pdf.cell(50, 6, "Risk Assessment Level:", ln=False)
    pdf.set_font("helvetica", "", 10)
    pdf.cell(50, 6, risk_level, ln=True)
    pdf.ln(5)

    pdf.chapter_title("Regulatory Compliance Verdict")
    pdf.set_font("helvetica", "B", 10)
    pdf.cell(50, 6, "GDPR Compliance Status:", ln=False)
    pdf.set_font("helvetica", "", 10)
    pdf.cell(50, 6, "NON-COMPLIANT" if not gdpr_compliant else "COMPLIANT", ln=True)

    pdf.set_font("helvetica", "B", 10)
    pdf.cell(50, 6, "CCPA Compliance Status:", ln=False)
    pdf.set_font("helvetica", "", 10)
    pdf.cell(50, 6, "NON-COMPLIANT" if not ccpa_compliant else "COMPLIANT", ln=True)
    pdf.ln(5)

    pdf.chapter_title("Detected Personally Identifiable Information")
    if not pii_entities:
        pdf.set_font("helvetica", "I", 10)
        pdf.cell(0, 6, "No sensitive PII entities were detected in this document.", ln=True)
        pdf.ln(5)
    else:
        headers = ["Entity Type", "Detected Text Fragment", "Confidence", "Method"]
        col_widths = [45, 75, 30, 30]
        data = []
        for ent in pii_entities:
            snippet = ent.get("entity_text", "")
            if len(snippet) > 35:
                snippet = snippet[:32] + "..."
            data.append([
                ent.get("entity_type", "N/A"),
                snippet,
                f"{ent.get('confidence', 0.0) * 100:.1f}%",
                ent.get("detection_method", "ML"),
            ])
        pdf.create_table(headers, data, col_widths)

    pdf.chapter_title("Remediation Recommendations")
    pdf.set_font("helvetica", "", 10)
    if not recommendations:
        pdf.cell(0, 6, "No remediation steps needed. Maintain current hygiene.", ln=True)
    else:
        for rec in recommendations:
            pdf.multi_cell(0, 5, f"- {rec}")
            pdf.ln(2)

    pdf.output(output_path)
    logger.info("Saved Prediction Report PDF: %s", output_path)
    return output_path
