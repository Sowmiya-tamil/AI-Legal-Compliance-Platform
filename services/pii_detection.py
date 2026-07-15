"""
services/pii_detection.py
==========================
PII Detection Service — business logic layer between API routes and the ML pipeline.

Responsibilities:
  - Orchestrate text scanning using the ML pipeline
  - Apply regex-based detection for high-confidence PII patterns
  - Compute risk scores and risk levels
  - Provide compliance-ready structured output
  - Persist scan results to the database

Author: Automated Legal Compliance Platform
Day: 1 — Machine Learning Foundation
"""

import re
import time
from typing import Dict, List, Optional, Tuple

from utils.logger import get_logger

logger = get_logger(__name__)


# ── PII Regex Patterns ────────────────────────────────────────────────────────
# High-confidence regex patterns applied alongside ML predictions.
# These catch well-structured PII that ML may occasionally miss.

_PII_PATTERNS: Dict[str, re.Pattern] = {
    "EMAIL": re.compile(
        r"\b[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}\b"
    ),
    "PHONE": re.compile(
        r"(\+91[\s\-]?)?[6-9]\d{9}\b|"
        r"\+1[\s\-]?\(?\d{3}\)?[\s\-]?\d{3}[\s\-]?\d{4}\b|"
        r"\b0\d{2,4}[\s\-]\d{6,8}\b"
    ),
    "AADHAAR": re.compile(
        r"\b[2-9]\d{3}[\s\-]?\d{4}[\s\-]?\d{4}\b"
    ),
    "PAN": re.compile(
        r"\b[A-Z]{3}[PCHFATBLJG][A-Z]\d{4}[A-Z]\b"
    ),
    "PASSPORT": re.compile(
        r"\b[A-Z]\d{7}\b"
    ),
    "CREDIT_CARD": re.compile(
        r"\b(?:4\d{3}|5[1-5]\d{2}|6011|3[47]\d{2})[\s\-]?\d{4}[\s\-]?\d{4}[\s\-]?\d{3,4}\b"
    ),
    "DOB": re.compile(
        r"\b(0?[1-9]|[12]\d|3[01])[\/\-\.](0?[1-9]|1[0-2])[\/\-\.](19|20)\d{2}\b|"
        r"\b(19|20)\d{2}-(0?[1-9]|1[0-2])-(0?[1-9]|[12]\d|3[01])\b"
    ),
}

# Risk weights for each PII category (higher = more sensitive)
_RISK_WEIGHTS: Dict[str, float] = {
    "AADHAAR": 1.0,
    "PAN": 0.95,
    "PASSPORT": 0.95,
    "CREDIT_CARD": 1.0,
    "DOB": 0.8,
    "EMAIL": 0.6,
    "PHONE": 0.65,
    "ADDRESS": 0.75,
    "PERSON_NAME": 0.5,
    "ORGANIZATION": 0.3,
    "NON_SENSITIVE": 0.0,
}

# Risk level thresholds
_RISK_THRESHOLDS = {
    "CRITICAL": 0.75,
    "HIGH": 0.50,
    "MEDIUM": 0.25,
    "LOW": 0.0,
}


def _compute_risk_score(detected_categories: Dict[str, int]) -> float:
    """
    Compute a composite risk score from the detected PII categories.

    Uses a weighted average of individual category risk weights,
    scaled by entity count. Capped at 1.0.

    Args:
        detected_categories: Dict of {category: count} for detected PII.

    Returns:
        float: Risk score in [0.0, 1.0].
    """
    if not detected_categories:
        return 0.0

    total_weight = 0.0
    total_entities = 0

    for category, count in detected_categories.items():
        weight = _RISK_WEIGHTS.get(category, 0.3)
        total_weight += weight * count
        total_entities += count

    if total_entities == 0:
        return 0.0

    # Average weight, scaled by log of total entity count
    import math
    base_score = total_weight / total_entities
    scale_factor = min(1.0, math.log1p(total_entities) / math.log1p(10))
    return min(1.0, base_score * (0.5 + 0.5 * scale_factor))


def _compute_risk_level(risk_score: float) -> str:
    """
    Map a numeric risk score to a categorical risk level.

    Args:
        risk_score: Float in [0.0, 1.0].

    Returns:
        str: 'CRITICAL' | 'HIGH' | 'MEDIUM' | 'LOW'
    """
    for level, threshold in _RISK_THRESHOLDS.items():
        if risk_score >= threshold:
            return level
    return "LOW"


def _apply_regex_detection(text: str) -> List[Dict]:
    """
    Apply regex patterns to find high-confidence PII in text.

    Each match is returned as an entity dict with start/end positions.

    Args:
        text: Raw input text.

    Returns:
        List[Dict]: Detected entities with text, type, positions, confidence.
    """
    entities = []
    for pii_type, pattern in _PII_PATTERNS.items():
        for match in pattern.finditer(text):
            start, end = match.start(), match.end()
            entity_text = match.group().strip()

            if len(entity_text) < 4:
                continue

            # Context snippet (50 chars on each side)
            context_start = max(0, start - 50)
            context_end = min(len(text), end + 50)
            context = text[context_start:context_end]

            entities.append({
                "entity_text": entity_text,
                "entity_type": pii_type,
                "confidence": 0.95,  # High confidence for regex matches
                "start_char": start,
                "end_char": end,
                "context_snippet": context,
                "detection_method": "REGEX",
            })

    return entities


def scan_text(
    text: str,
    use_regex: bool = True,
    use_ml: bool = True,
    ml_model_name: Optional[str] = None,
    confidence_threshold: float = 0.4,
) -> Dict:
    """
    Scan a text string for PII using regex and/or ML models.

    This is the core PII detection function used by all API endpoints
    and Streamlit pages.

    Args:
        text:                 Input text to scan.
        use_regex:            Apply regex-based detection.
        use_ml:               Apply ML-based sentence classification.
        ml_model_name:        Which ML model to use (None = best).
        confidence_threshold: Minimum confidence for ML-detected entities.

    Returns:
        Dict: Structured scan result with entities, categories, risk score.

    Raises:
        ValueError: If text is empty or too short.
    """
    if not text or len(text.strip()) < 5:
        raise ValueError("Text must be at least 5 characters long.")

    start_time = time.perf_counter()
    entities: List[Dict] = []

    # ── Regex Detection ───────────────────────────────────────────────────────
    if use_regex:
        regex_entities = _apply_regex_detection(text)
        entities.extend(regex_entities)
        logger.debug("Regex detection: %d entities found.", len(regex_entities))

    # ── ML Detection ─────────────────────────────────────────────────────────
    if use_ml:
        try:
            from machine_learning.pipelines.ml_pipeline import predict_sentences
            sentence_predictions = predict_sentences(text, model_name=ml_model_name)

            for pred in sentence_predictions:
                label = pred.get("label", "NON_SENSITIVE")
                confidence = pred.get("confidence", 0.0)
                original_text = pred.get("original_text", "")

                # Skip non-sensitive and low-confidence predictions
                if label == "NON_SENSITIVE" or confidence < confidence_threshold:
                    continue

                # Check if this sentence is already covered by regex
                already_detected = any(
                    ent.get("entity_type") == label and
                    ent.get("entity_text", "") in original_text
                    for ent in entities
                )

                if not already_detected:
                    entities.append({
                        "entity_text": original_text[:200],
                        "entity_type": label,
                        "confidence": confidence,
                        "start_char": None,
                        "end_char": None,
                        "context_snippet": original_text[:300],
                        "detection_method": "ML",
                    })

        except RuntimeError as exc:
            logger.warning("ML detection skipped (model not ready): %s", exc)
        except Exception as exc:
            logger.error("ML detection error: %s", exc, exc_info=True)

    # ── Deduplicate Entities ──────────────────────────────────────────────────
    entities = _deduplicate_entities(entities)

    # ── Aggregate Results ─────────────────────────────────────────────────────
    category_counts: Dict[str, int] = {}
    for ent in entities:
        pii_type = ent["entity_type"]
        category_counts[pii_type] = category_counts.get(pii_type, 0) + 1

    risk_score = _compute_risk_score(category_counts)
    risk_level = _compute_risk_level(risk_score)
    processing_time_ms = (time.perf_counter() - start_time) * 1000

    result = {
        "original_text": text,
        "total_entities_detected": len(entities),
        "pii_categories_found": category_counts,
        "entities": entities,
        "risk_score": round(risk_score, 4),
        "risk_level": risk_level,
        "model_used": ml_model_name or "best_pii_classifier",
        "processing_time_ms": round(processing_time_ms, 2),
    }

    logger.info(
        "Scan complete: %d entities | risk=%s (%.2f) | %.1fms",
        len(entities), risk_level, risk_score, processing_time_ms
    )
    return result


def _deduplicate_entities(entities: List[Dict]) -> List[Dict]:
    """
    Remove duplicate PII entities based on entity_text + entity_type.

    When duplicates exist, prefer REGEX detection over ML, and higher
    confidence over lower.

    Args:
        entities: List of detected entity dicts.

    Returns:
        List[Dict]: Deduplicated entity list.
    """
    seen: Dict[Tuple, Dict] = {}

    for entity in entities:
        key = (
            entity.get("entity_text", "").lower().strip(),
            entity.get("entity_type", ""),
        )
        existing = seen.get(key)
        if existing is None:
            seen[key] = entity
        else:
            # Prefer REGEX; then higher confidence
            if (entity.get("detection_method") == "REGEX" and
                    existing.get("detection_method") != "REGEX"):
                seen[key] = entity
            elif entity.get("confidence", 0) > existing.get("confidence", 0):
                seen[key] = entity

    return list(seen.values())


def get_compliance_assessment(scan_result: Dict) -> Dict:
    """
    Generate a GDPR/CCPA compliance assessment from scan results.

    Args:
        scan_result: Output from scan_text().

    Returns:
        Dict: Compliance status, violation types, and recommendations.
    """
    pii_categories = set(scan_result.get("pii_categories_found", {}).keys())
    risk_level = scan_result.get("risk_level", "LOW")
    risk_score = scan_result.get("risk_score", 0.0)

    # GDPR high-risk categories
    gdpr_sensitive = {"AADHAAR", "PAN", "PASSPORT", "CREDIT_CARD", "DOB"}
    gdpr_violations = pii_categories & gdpr_sensitive
    gdpr_compliant = len(gdpr_violations) == 0

    # CCPA regulated categories
    ccpa_regulated = {"EMAIL", "PHONE", "ADDRESS", "PERSON_NAME", "CREDIT_CARD", "DOB"}
    ccpa_violations = pii_categories & ccpa_regulated
    ccpa_compliant = len(ccpa_violations) == 0

    # Generate recommendations
    recommendations = []
    if not gdpr_compliant:
        recommendations.append(
            "Under GDPR Article 9, special category data detected. "
            "Explicit consent must be obtained before processing."
        )
        recommendations.append(
            "Conduct a Data Protection Impact Assessment (DPIA) as required by GDPR Article 35."
        )
    if not ccpa_compliant:
        recommendations.append(
            "Under CCPA § 1798.100, consumers have the right to know what personal "
            "information is being collected. Ensure your privacy notice is updated."
        )
    if "CREDIT_CARD" in pii_categories:
        recommendations.append(
            "Credit card data detected. Ensure PCI DSS compliance and encrypt data at rest."
        )
    if "AADHAAR" in pii_categories:
        recommendations.append(
            "Aadhaar data is regulated by the Aadhaar Act 2016. "
            "Obtain UIDAI authentication license before processing."
        )
    if not recommendations:
        recommendations.append(
            "No high-risk PII detected. Continue applying data minimization principles."
        )

    return {
        "gdpr_compliant": gdpr_compliant,
        "ccpa_compliant": ccpa_compliant,
        "risk_level": risk_level,
        "overall_score": round(1.0 - risk_score, 4),
        "violation_types": {
            "gdpr": list(gdpr_violations),
            "ccpa": list(ccpa_violations),
        },
        "recommendations": recommendations,
    }
