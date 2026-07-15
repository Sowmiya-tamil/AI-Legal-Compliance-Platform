"""
backend/api/v1/scan.py
=======================
PII Scanning API endpoints — text scanning, file upload, result retrieval.

Endpoints:
    POST /api/v1/scan/text         — Scan raw text for PII
    POST /api/v1/scan/file         — Upload and scan a text file
    GET  /api/v1/scan/results      — List all scan results
    GET  /api/v1/scan/results/{id} — Get a specific scan result

Author: Automated Legal Compliance Platform
Day: 1 — Machine Learning Foundation
"""

import io
import time
from typing import List, Optional

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile, status
from sqlalchemy.orm import Session

from backend.authentication.rbac import (
    get_user_id_from_payload,
    require_analyst,
    require_viewer,
)
from backend.core.exceptions import ResourceNotFoundError, ValidationAppError
from database.crud.crud import (
    create_compliance_record,
    create_document,
    create_pii_entities,
    create_scan_result,
    get_scan_result_by_id,
    list_scan_results,
    log_audit_event,
    update_document_status,
)
from database.database import get_db
from database.schemas.schemas import ScanResultResponse, TextScanRequest
from services.pii_detection import get_compliance_assessment, scan_text
from utils.helpers import count_words, hash_text
from utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()


# ── POST /text ────────────────────────────────────────────────────────────────

@router.post(
    "/text",
    response_model=ScanResultResponse,
    status_code=status.HTTP_200_OK,
    summary="Scan text for PII",
    description=(
        "Scan a raw text string for Personally Identifiable Information (PII) "
        "using ML-based classification and regex pattern matching."
    ),
)
async def scan_text_endpoint(
    body: TextScanRequest,
    request: Request,
    payload: dict = Depends(require_analyst),
    db: Session = Depends(get_db),
) -> ScanResultResponse:
    """
    Scan a text string for PII entities.

    - Applies regex detection for structured PII (emails, phones, etc.)
    - Applies ML model for context-aware classification
    - Computes a composite risk score
    - Persists results to the database
    - Returns structured scan results with entity details
    """
    user_id = get_user_id_from_payload(payload)

    # Validate text
    text = body.text.strip()
    if len(text) < 10:
        raise ValidationAppError("Text must be at least 10 characters long.")

    # Create document record
    doc = create_document(
        db=db,
        user_id=user_id,
        filename="text_scan",
        content_text=text,
        file_type="text",
        word_count=count_words(text),
        content_hash=hash_text(text),
    )
    update_document_status(db, doc.id, "SCANNING")

    try:
        # Run PII detection
        scan_result = scan_text(text, use_regex=True, use_ml=True)

        # Persist scan result
        db_scan = create_scan_result(
            db=db,
            document_id=doc.id,
            model_name=scan_result.get("model_used", "best_pii_classifier"),
            total_entities_detected=scan_result["total_entities_detected"],
            pii_categories_found=scan_result["pii_categories_found"],
            risk_score=scan_result["risk_score"],
            processing_time_ms=scan_result["processing_time_ms"],
        )

        # Persist individual PII entities
        if scan_result["entities"]:
            create_pii_entities(
                db=db,
                scan_result_id=db_scan.id,
                entities=scan_result["entities"],
            )

        # Compute compliance assessment and persist
        compliance = get_compliance_assessment(scan_result)
        create_compliance_record(
            db=db,
            document_id=doc.id,
            gdpr_compliant=compliance["gdpr_compliant"],
            ccpa_compliant=compliance["ccpa_compliant"],
            risk_level=compliance["risk_level"],
            violation_types=compliance["violation_types"],
            recommendations={"items": compliance["recommendations"]},
            overall_score=compliance["overall_score"],
        )

        update_document_status(db, doc.id, "COMPLETED")

        # Audit log
        log_audit_event(
            db=db,
            action="scan.text",
            user_id=user_id,
            resource_type="scan_result",
            resource_id=db_scan.id,
            details={
                "total_entities": scan_result["total_entities_detected"],
                "risk_level": scan_result["risk_level"],
            },
            ip_address=request.client.host if request.client else None,
        )

        return ScanResultResponse(
            scan_id=db_scan.id,
            document_id=doc.id,
            original_text=text,
            total_entities_detected=scan_result["total_entities_detected"],
            pii_categories_found=scan_result["pii_categories_found"],
            entities=[
                {
                    "entity_text": e["entity_text"],
                    "entity_type": e["entity_type"],
                    "confidence": e["confidence"],
                    "start_char": e.get("start_char"),
                    "end_char": e.get("end_char"),
                    "context_snippet": e.get("context_snippet"),
                    "detection_method": e.get("detection_method", "ML"),
                }
                for e in scan_result["entities"]
            ],
            risk_score=scan_result["risk_score"],
            risk_level=scan_result["risk_level"],
            model_used=scan_result["model_used"],
            processing_time_ms=scan_result["processing_time_ms"],
        )

    except Exception as exc:
        update_document_status(db, doc.id, "ERROR")
        logger.error("Scan failed for document_id=%s: %s", doc.id, exc, exc_info=True)
        raise


# ── POST /file ────────────────────────────────────────────────────────────────

@router.post(
    "/file",
    response_model=ScanResultResponse,
    status_code=status.HTTP_200_OK,
    summary="Upload and scan a text file for PII",
    description="Upload a plain-text (.txt) file and scan it for PII entities.",
)
async def scan_file_endpoint(
    request: Request,
    file: UploadFile = File(..., description="Plain text file (.txt) to scan for PII."),
    payload: dict = Depends(require_analyst),
    db: Session = Depends(get_db),
) -> ScanResultResponse:
    """
    Accept a .txt file upload and scan it for PII.

    - Accepts .txt files up to 1 MB
    - Extracts text content and delegates to scan_text()
    """
    user_id = get_user_id_from_payload(payload)

    # Validate file type
    if not file.filename or not file.filename.lower().endswith(".txt"):
        raise ValidationAppError(
            "Only plain text (.txt) files are supported in Day 1. "
            "PDF/DOCX support will be added in later phases."
        )

    # Read file content
    contents = await file.read()
    if len(contents) > 1_048_576:  # 1 MB limit
        raise ValidationAppError("File size must not exceed 1 MB.")

    try:
        text = contents.decode("utf-8")
    except UnicodeDecodeError:
        try:
            text = contents.decode("latin-1")
        except Exception:
            raise ValidationAppError("Unable to decode file. Ensure it is a valid text file.")

    text = text.strip()
    if len(text) < 10:
        raise ValidationAppError("Uploaded file is empty or contains insufficient text.")

    file_size_kb = len(contents) / 1024.0

    # Reuse text scan logic
    doc = create_document(
        db=db,
        user_id=user_id,
        filename=file.filename,
        content_text=text,
        file_type="txt",
        file_size_kb=file_size_kb,
        word_count=count_words(text),
        content_hash=hash_text(text),
    )
    update_document_status(db, doc.id, "SCANNING")

    try:
        scan_result = scan_text(text, use_regex=True, use_ml=True)

        db_scan = create_scan_result(
            db=db,
            document_id=doc.id,
            model_name=scan_result.get("model_used", "best_pii_classifier"),
            total_entities_detected=scan_result["total_entities_detected"],
            pii_categories_found=scan_result["pii_categories_found"],
            risk_score=scan_result["risk_score"],
            processing_time_ms=scan_result["processing_time_ms"],
        )

        if scan_result["entities"]:
            create_pii_entities(
                db=db, scan_result_id=db_scan.id, entities=scan_result["entities"]
            )

        compliance = get_compliance_assessment(scan_result)
        create_compliance_record(
            db=db,
            document_id=doc.id,
            gdpr_compliant=compliance["gdpr_compliant"],
            ccpa_compliant=compliance["ccpa_compliant"],
            risk_level=compliance["risk_level"],
            violation_types=compliance["violation_types"],
            recommendations={"items": compliance["recommendations"]},
            overall_score=compliance["overall_score"],
        )

        update_document_status(db, doc.id, "COMPLETED")
        log_audit_event(
            db=db,
            action="scan.file",
            user_id=user_id,
            resource_type="scan_result",
            resource_id=db_scan.id,
            details={"filename": file.filename, "risk_level": scan_result["risk_level"]},
        )

        return ScanResultResponse(
            scan_id=db_scan.id,
            document_id=doc.id,
            original_text=text[:2000],  # Truncate long texts in response
            total_entities_detected=scan_result["total_entities_detected"],
            pii_categories_found=scan_result["pii_categories_found"],
            entities=[
                {
                    "entity_text": e["entity_text"],
                    "entity_type": e["entity_type"],
                    "confidence": e["confidence"],
                    "start_char": e.get("start_char"),
                    "end_char": e.get("end_char"),
                    "context_snippet": e.get("context_snippet"),
                    "detection_method": e.get("detection_method", "ML"),
                }
                for e in scan_result["entities"]
            ],
            risk_score=scan_result["risk_score"],
            risk_level=scan_result["risk_level"],
            model_used=scan_result["model_used"],
            processing_time_ms=scan_result["processing_time_ms"],
        )

    except Exception as exc:
        update_document_status(db, doc.id, "ERROR")
        raise


# ── GET /results ──────────────────────────────────────────────────────────────

@router.get(
    "/results",
    status_code=status.HTTP_200_OK,
    summary="List scan results",
    description="Return paginated scan results. Analysts can see all results.",
)
async def list_results(
    skip: int = 0,
    limit: int = 20,
    document_id: Optional[int] = None,
    payload: dict = Depends(require_viewer),
    db: Session = Depends(get_db),
) -> dict:
    """Return a paginated list of scan results."""
    results = list_scan_results(db, document_id=document_id, skip=skip, limit=limit)
    return {
        "items": [
            {
                "id": r.id,
                "document_id": r.document_id,
                "model_name": r.model_name,
                "total_entities_detected": r.total_entities_detected,
                "pii_categories_found": r.pii_categories_found,
                "risk_score": r.risk_score,
                "processing_time_ms": r.processing_time_ms,
                "created_at": r.created_at.isoformat(),
            }
            for r in results
        ],
        "skip": skip,
        "limit": limit,
        "count": len(results),
    }


# ── GET /results/{scan_id} ────────────────────────────────────────────────────

@router.get(
    "/results/{scan_id}",
    status_code=status.HTTP_200_OK,
    summary="Get a specific scan result",
    description="Return full details of a scan result by ID, including all detected entities.",
)
async def get_scan_result(
    scan_id: int,
    payload: dict = Depends(require_viewer),
    db: Session = Depends(get_db),
) -> dict:
    """Return a specific scan result with all linked PII entities."""
    result = get_scan_result_by_id(db, scan_id)
    if not result:
        raise ResourceNotFoundError("ScanResult", scan_id)

    return {
        "id": result.id,
        "document_id": result.document_id,
        "model_name": result.model_name,
        "total_entities_detected": result.total_entities_detected,
        "pii_categories_found": result.pii_categories_found,
        "risk_score": result.risk_score,
        "processing_time_ms": result.processing_time_ms,
        "created_at": result.created_at.isoformat(),
        "entities": [
            {
                "id": e.id,
                "entity_text": e.entity_text,
                "entity_type": e.entity_type,
                "confidence": e.confidence,
                "start_char": e.start_char,
                "end_char": e.end_char,
                "context_snippet": e.context_snippet,
                "detection_method": e.detection_method,
            }
            for e in result.pii_entities
        ],
    }
