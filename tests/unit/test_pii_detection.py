"""
tests/unit/test_pii_detection.py
=================================
Unit tests for the PII detection service (services/pii_detection.py).

Tests cover:
  - Regex-based entity detection for all 7 regex-supported types
  - Risk score computation
  - Risk level mapping
  - Entity deduplication
  - Compliance assessment generation
  - Empty/short text rejection

Run with: pytest tests/unit/test_pii_detection.py -v

Author: Automated Legal Compliance Platform
Day: 1 — Machine Learning Foundation
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from services.pii_detection import (
    _apply_regex_detection,
    _compute_risk_level,
    _compute_risk_score,
    _deduplicate_entities,
    get_compliance_assessment,
    scan_text,
)


# ── Regex Detection Tests ─────────────────────────────────────────────────────

class TestRegexDetection:

    def test_detects_email(self) -> None:
        """Valid email addresses should be detected."""
        entities = _apply_regex_detection("Send docs to john.doe@gmail.com please.")
        types = [e["entity_type"] for e in entities]
        assert "EMAIL" in types

    def test_detects_phone_indian(self) -> None:
        """Indian mobile numbers should be detected."""
        entities = _apply_regex_detection("Call us at +91-9876543210 for support.")
        types = [e["entity_type"] for e in entities]
        assert "PHONE" in types

    def test_detects_aadhaar(self) -> None:
        """Aadhaar numbers (12 digits, spaced) should be detected."""
        entities = _apply_regex_detection(
            "Your Aadhaar number is 2345 6789 0123."
        )
        types = [e["entity_type"] for e in entities]
        assert "AADHAAR" in types

    def test_detects_pan(self) -> None:
        """PAN card numbers should be detected (format: AAAAP0000A)."""
        entities = _apply_regex_detection("PAN number ABCPE1234F submitted.")
        types = [e["entity_type"] for e in entities]
        assert "PAN" in types

    def test_detects_passport(self) -> None:
        """Indian passport numbers (1 letter + 7 digits) should be detected."""
        entities = _apply_regex_detection("Passport A1234567 issued.")
        types = [e["entity_type"] for e in entities]
        assert "PASSPORT" in types

    def test_detects_credit_card(self) -> None:
        """Visa card numbers should be detected."""
        entities = _apply_regex_detection(
            "Card 4532 1234 5678 9012 was used."
        )
        types = [e["entity_type"] for e in entities]
        assert "CREDIT_CARD" in types

    def test_detects_dob(self) -> None:
        """Date of birth in DD/MM/YYYY format should be detected."""
        entities = _apply_regex_detection("Born on 15/08/1990.")
        types = [e["entity_type"] for e in entities]
        assert "DOB" in types

    def test_entity_has_required_keys(self) -> None:
        """Each detected entity must have all required keys."""
        entities = _apply_regex_detection("Email: test@example.com")
        required_keys = {
            "entity_text", "entity_type", "confidence",
            "start_char", "end_char", "context_snippet", "detection_method"
        }
        for ent in entities:
            assert required_keys.issubset(set(ent.keys()))

    def test_no_false_positives_on_plain_text(self) -> None:
        """Non-PII text should produce zero regex detections."""
        text = "The quarterly report shows strong growth in all business units."
        entities = _apply_regex_detection(text)
        assert len(entities) == 0

    def test_detection_method_is_regex(self) -> None:
        """All regex-detected entities should have method='REGEX'."""
        entities = _apply_regex_detection("Contact john@example.com for info.")
        regex_entities = [e for e in entities if e["detection_method"] == "REGEX"]
        assert len(regex_entities) > 0

    def test_multiple_entities_same_text(self) -> None:
        """Multiple PII types in one text should all be found."""
        text = "Email: admin@co.com | Aadhaar: 2345 6789 0123 | PAN: ABCDE1234F"
        entities = _apply_regex_detection(text)
        types = {e["entity_type"] for e in entities}
        assert len(types) >= 2


# ── Risk Score Tests ──────────────────────────────────────────────────────────

class TestRiskScoring:

    def test_empty_categories_zero_score(self) -> None:
        """No detected entities should give a risk score of 0."""
        score = _compute_risk_score({})
        assert score == 0.0

    def test_high_risk_categories_increase_score(self) -> None:
        """High-risk categories (AADHAAR, CREDIT_CARD) should yield high scores."""
        score = _compute_risk_score({"AADHAAR": 3, "CREDIT_CARD": 2})
        assert score > 0.5

    def test_non_sensitive_gives_zero_weight(self) -> None:
        """NON_SENSITIVE category should contribute zero to the risk score."""
        score_ns = _compute_risk_score({"NON_SENSITIVE": 10})
        assert score_ns == 0.0

    def test_score_capped_at_one(self) -> None:
        """Risk score should never exceed 1.0."""
        score = _compute_risk_score({
            "AADHAAR": 50, "CREDIT_CARD": 50,
            "PAN": 50, "PASSPORT": 50
        })
        assert score <= 1.0

    def test_risk_level_mapping(self) -> None:
        """Risk levels should match expected thresholds."""
        assert _compute_risk_level(0.9) == "CRITICAL"
        assert _compute_risk_level(0.6) == "HIGH"
        assert _compute_risk_level(0.3) == "MEDIUM"
        assert _compute_risk_level(0.1) == "LOW"


# ── Deduplication Tests ───────────────────────────────────────────────────────

class TestDeduplication:

    def test_removes_exact_duplicates(self) -> None:
        """Exact same entity_text + entity_type duplicates should be merged."""
        entities = [
            {"entity_text": "john@example.com", "entity_type": "EMAIL",
             "confidence": 0.9, "detection_method": "REGEX"},
            {"entity_text": "john@example.com", "entity_type": "EMAIL",
             "confidence": 0.7, "detection_method": "ML"},
        ]
        result = _deduplicate_entities(entities)
        assert len(result) == 1

    def test_prefers_regex_over_ml(self) -> None:
        """When duplicate, REGEX detection should be preferred over ML."""
        entities = [
            {"entity_text": "test@example.com", "entity_type": "EMAIL",
             "confidence": 0.6, "detection_method": "ML"},
            {"entity_text": "test@example.com", "entity_type": "EMAIL",
             "confidence": 0.95, "detection_method": "REGEX"},
        ]
        result = _deduplicate_entities(entities)
        assert result[0]["detection_method"] == "REGEX"

    def test_different_types_not_deduplicated(self) -> None:
        """Same text but different types should not be merged."""
        entities = [
            {"entity_text": "12345678", "entity_type": "PHONE",
             "confidence": 0.8, "detection_method": "ML"},
            {"entity_text": "12345678", "entity_type": "DOB",
             "confidence": 0.7, "detection_method": "ML"},
        ]
        result = _deduplicate_entities(entities)
        assert len(result) == 2


# ── scan_text Integration Tests ───────────────────────────────────────────────

class TestScanText:

    def test_scan_returns_required_keys(self) -> None:
        """scan_text() should return a dict with all required result keys."""
        result = scan_text(
            "Send email to john@example.com for support.",
            use_ml=False, use_regex=True
        )
        required = {
            "original_text", "total_entities_detected", "pii_categories_found",
            "entities", "risk_score", "risk_level", "processing_time_ms"
        }
        assert required.issubset(set(result.keys()))

    def test_scan_detects_email_via_regex(self) -> None:
        """scan_text() with regex enabled should detect email addresses."""
        result = scan_text(
            "Reach out to contact@domain.com for more details.",
            use_ml=False, use_regex=True
        )
        assert result["total_entities_detected"] >= 1
        assert "EMAIL" in result["pii_categories_found"]

    def test_scan_rejects_short_text(self) -> None:
        """Text shorter than 5 characters should raise ValueError."""
        with pytest.raises(ValueError):
            scan_text("hi", use_ml=False, use_regex=True)

    def test_risk_score_in_range(self) -> None:
        """Risk score should always be between 0 and 1."""
        result = scan_text(
            "Aadhaar 2345 6789 0123 and PAN ABCDE1234F are present.",
            use_ml=False, use_regex=True
        )
        assert 0.0 <= result["risk_score"] <= 1.0

    def test_risk_level_is_valid_string(self) -> None:
        """Risk level should be one of the four known categories."""
        result = scan_text(
            "Contact us at help@example.com or +91-9876543210.",
            use_ml=False, use_regex=True
        )
        assert result["risk_level"] in {"LOW", "MEDIUM", "HIGH", "CRITICAL"}

    def test_processing_time_positive(self) -> None:
        """Processing time should be a positive float in milliseconds."""
        result = scan_text("Email: john@example.com", use_ml=False, use_regex=True)
        assert result["processing_time_ms"] > 0


# ── Compliance Assessment Tests ───────────────────────────────────────────────

class TestComplianceAssessment:

    def test_aadhaar_triggers_gdpr_violation(self) -> None:
        """Aadhaar detection should mark GDPR as non-compliant."""
        scan_result = {
            "pii_categories_found": {"AADHAAR": 1},
            "risk_level": "HIGH",
            "risk_score": 0.7,
        }
        assessment = get_compliance_assessment(scan_result)
        assert assessment["gdpr_compliant"] is False

    def test_email_triggers_ccpa_violation(self) -> None:
        """Email detection should mark CCPA as non-compliant."""
        scan_result = {
            "pii_categories_found": {"EMAIL": 2},
            "risk_level": "MEDIUM",
            "risk_score": 0.4,
        }
        assessment = get_compliance_assessment(scan_result)
        assert assessment["ccpa_compliant"] is False

    def test_clean_text_is_compliant(self) -> None:
        """Non-PII text should be both GDPR and CCPA compliant."""
        scan_result = {
            "pii_categories_found": {},
            "risk_level": "LOW",
            "risk_score": 0.0,
        }
        assessment = get_compliance_assessment(scan_result)
        assert assessment["gdpr_compliant"] is True
        assert assessment["ccpa_compliant"] is True

    def test_recommendations_not_empty(self) -> None:
        """Compliance assessment should always include at least one recommendation."""
        scan_result = {
            "pii_categories_found": {},
            "risk_level": "LOW",
            "risk_score": 0.0,
        }
        assessment = get_compliance_assessment(scan_result)
        assert len(assessment["recommendations"]) >= 1

    def test_overall_score_in_range(self) -> None:
        """Overall compliance score should be between 0 and 1."""
        scan_result = {
            "pii_categories_found": {"PAN": 1},
            "risk_level": "HIGH",
            "risk_score": 0.6,
        }
        assessment = get_compliance_assessment(scan_result)
        assert 0.0 <= assessment["overall_score"] <= 1.0
