"""
database/crud/crud.py
=====================
CRUD (Create, Read, Update, Delete) operations for all database models.
All database logic lives here — API routes and services never touch the ORM directly.

Author: Automated Legal Compliance Platform
Day: 1 — Machine Learning Foundation
"""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import func
from sqlalchemy.orm import Session

from database.models.models import (
    AuditLog,
    ComplianceRecord,
    Document,
    ModelRegistry,
    PiiEntity,
    ScanResult,
    User,
)
from utils.logger import get_logger

logger = get_logger(__name__)


# ── User CRUD ─────────────────────────────────────────────────────────────────

def create_user(
    db: Session,
    username: str,
    email: str,
    hashed_password: str,
    full_name: Optional[str] = None,
    role: str = "VIEWER",
) -> User:
    """
    Create and persist a new user record.

    Args:
        db:              Active database session.
        username:        Unique username.
        email:           Unique email address.
        hashed_password: Bcrypt-hashed password string.
        full_name:       Optional display name.
        role:            User role (ADMIN | ANALYST | VIEWER).

    Returns:
        User: The newly created user ORM instance.
    """
    user = User(
        username=username,
        email=email,
        hashed_password=hashed_password,
        full_name=full_name,
        role=role,
    )
    db.add(user)
    db.flush()
    logger.info("Created user: username=%s role=%s", username, role)
    return user


def get_user_by_id(db: Session, user_id: int) -> Optional[User]:
    """Retrieve a user by primary key."""
    return db.get(User, user_id)


def get_user_by_username(db: Session, username: str) -> Optional[User]:
    """Retrieve a user by username (case-sensitive)."""
    return db.query(User).filter(User.username == username).first()


def get_user_by_email(db: Session, email: str) -> Optional[User]:
    """Retrieve a user by email address (case-insensitive)."""
    return db.query(User).filter(func.lower(User.email) == email.lower()).first()


def update_user_last_login(db: Session, user_id: int) -> None:
    """Update the last_login timestamp for a user."""
    user = db.get(User, user_id)
    if user:
        user.last_login = datetime.now(timezone.utc)
        db.flush()


def list_users(db: Session, skip: int = 0, limit: int = 100) -> List[User]:
    """Return a paginated list of all users."""
    return db.query(User).offset(skip).limit(limit).all()


def deactivate_user(db: Session, user_id: int) -> Optional[User]:
    """Soft-delete a user by setting is_active=False."""
    user = db.get(User, user_id)
    if user:
        user.is_active = False
        db.flush()
    return user


# ── Document CRUD ─────────────────────────────────────────────────────────────

def create_document(
    db: Session,
    user_id: int,
    filename: str,
    content_text: Optional[str] = None,
    file_type: Optional[str] = None,
    file_size_kb: Optional[float] = None,
    content_hash: Optional[str] = None,
    word_count: Optional[int] = None,
) -> Document:
    """
    Create a new document record.

    Args:
        db:           Active database session.
        user_id:      ID of the owning user.
        filename:     Original filename.
        content_text: Extracted text content.
        file_type:    MIME type or extension (e.g., 'txt', 'pdf').
        file_size_kb: File size in kilobytes.
        content_hash: SHA-256 hash for deduplication.
        word_count:   Number of words in the document.

    Returns:
        Document: The newly created document ORM instance.
    """
    document = Document(
        user_id=user_id,
        filename=filename,
        content_text=content_text,
        file_type=file_type,
        file_size_kb=file_size_kb,
        content_hash=content_hash,
        word_count=word_count,
        status="PENDING",
    )
    db.add(document)
    db.flush()
    logger.info("Created document: id=%s filename=%s", document.id, filename)
    return document


def get_document_by_id(db: Session, document_id: int) -> Optional[Document]:
    """Retrieve a document by primary key."""
    return db.get(Document, document_id)


def update_document_status(db: Session, document_id: int, status: str) -> Optional[Document]:
    """Update the processing status of a document."""
    doc = db.get(Document, document_id)
    if doc:
        doc.status = status
        db.flush()
    return doc


def list_documents(
    db: Session, user_id: Optional[int] = None, skip: int = 0, limit: int = 50
) -> List[Document]:
    """Return paginated documents, optionally filtered by user."""
    query = db.query(Document)
    if user_id is not None:
        query = query.filter(Document.user_id == user_id)
    return query.order_by(Document.created_at.desc()).offset(skip).limit(limit).all()


def count_documents(db: Session, user_id: Optional[int] = None) -> int:
    """Return total document count, optionally filtered by user."""
    query = db.query(func.count(Document.id))
    if user_id is not None:
        query = query.filter(Document.user_id == user_id)
    return query.scalar() or 0


# ── ScanResult CRUD ───────────────────────────────────────────────────────────

def create_scan_result(
    db: Session,
    document_id: int,
    model_name: str,
    total_entities_detected: int,
    pii_categories_found: Dict[str, int],
    risk_score: float,
    processing_time_ms: float,
) -> ScanResult:
    """Create a new scan result record."""
    scan = ScanResult(
        document_id=document_id,
        model_name=model_name,
        total_entities_detected=total_entities_detected,
        pii_categories_found=pii_categories_found,
        risk_score=risk_score,
        processing_time_ms=processing_time_ms,
    )
    db.add(scan)
    db.flush()
    return scan


def get_scan_result_by_id(db: Session, scan_id: int) -> Optional[ScanResult]:
    """Retrieve a scan result by primary key."""
    return db.get(ScanResult, scan_id)


def list_scan_results(
    db: Session, document_id: Optional[int] = None, skip: int = 0, limit: int = 50
) -> List[ScanResult]:
    """Return paginated scan results, optionally filtered by document."""
    query = db.query(ScanResult)
    if document_id is not None:
        query = query.filter(ScanResult.document_id == document_id)
    return query.order_by(ScanResult.created_at.desc()).offset(skip).limit(limit).all()


# ── PiiEntity CRUD ────────────────────────────────────────────────────────────

def create_pii_entities(
    db: Session,
    scan_result_id: int,
    entities: List[Dict[str, Any]],
) -> List[PiiEntity]:
    """
    Bulk-create PII entity records for a scan result.

    Args:
        db:             Active database session.
        scan_result_id: Parent scan result ID.
        entities:       List of entity dicts with keys:
                        entity_text, entity_type, confidence,
                        start_char, end_char, context_snippet,
                        detection_method.

    Returns:
        List[PiiEntity]: Created entity ORM instances.
    """
    created: List[PiiEntity] = []
    for ent in entities:
        pii_ent = PiiEntity(
            scan_result_id=scan_result_id,
            entity_text=ent.get("entity_text", ""),
            entity_type=ent.get("entity_type", "UNKNOWN"),
            confidence=ent.get("confidence", 0.0),
            start_char=ent.get("start_char"),
            end_char=ent.get("end_char"),
            context_snippet=ent.get("context_snippet"),
            detection_method=ent.get("detection_method", "ML"),
        )
        db.add(pii_ent)
        created.append(pii_ent)
    db.flush()
    return created


# ── ModelRegistry CRUD ────────────────────────────────────────────────────────

def register_model(
    db: Session,
    model_name: str,
    model_type: str,
    version: str,
    file_path: Optional[str],
    vectorizer_path: Optional[str],
    accuracy: Optional[float],
    f1_score: Optional[float],
    precision: Optional[float],
    recall: Optional[float],
    hyperparameters: Optional[Dict[str, Any]],
    training_samples: Optional[int],
) -> ModelRegistry:
    """Register a newly trained model in the model registry."""
    model_record = ModelRegistry(
        model_name=model_name,
        model_type=model_type,
        version=version,
        file_path=file_path,
        vectorizer_path=vectorizer_path,
        accuracy=accuracy,
        f1_score=f1_score,
        precision=precision,
        recall=recall,
        hyperparameters=hyperparameters,
        training_samples=training_samples,
        is_active=False,
    )
    db.add(model_record)
    db.flush()
    logger.info(
        "Registered model: %s v%s | F1=%.4f",
        model_name, version, f1_score or 0.0
    )
    return model_record


def set_active_model(db: Session, model_name: str) -> Optional[ModelRegistry]:
    """
    Set the specified model as the active/deployed model.
    Deactivates all other models with the same name.

    Args:
        db:         Active database session.
        model_name: Name of the model to activate.

    Returns:
        ModelRegistry: The newly activated model record, or None if not found.
    """
    # Deactivate all models with this name
    db.query(ModelRegistry).filter(ModelRegistry.model_name == model_name).update(
        {ModelRegistry.is_active: False}
    )
    # Activate the best (highest F1) version
    model = (
        db.query(ModelRegistry)
        .filter(ModelRegistry.model_name == model_name)
        .order_by(ModelRegistry.f1_score.desc())
        .first()
    )
    if model:
        model.is_active = True
        db.flush()
    return model


def get_active_model(db: Session, model_type: str = "ML") -> Optional[ModelRegistry]:
    """Return the currently active model of the specified type."""
    return (
        db.query(ModelRegistry)
        .filter(ModelRegistry.is_active == True, ModelRegistry.model_type == model_type)
        .order_by(ModelRegistry.f1_score.desc())
        .first()
    )


def list_models(db: Session, model_type: Optional[str] = None) -> List[ModelRegistry]:
    """List all registered models, optionally filtered by type."""
    query = db.query(ModelRegistry)
    if model_type:
        query = query.filter(ModelRegistry.model_type == model_type)
    return query.order_by(ModelRegistry.trained_at.desc()).all()


# ── ComplianceRecord CRUD ─────────────────────────────────────────────────────

def create_compliance_record(
    db: Session,
    document_id: int,
    gdpr_compliant: Optional[bool],
    ccpa_compliant: Optional[bool],
    risk_level: str,
    violation_types: Optional[Dict],
    recommendations: Optional[Dict],
    overall_score: Optional[float],
) -> ComplianceRecord:
    """Create a compliance evaluation record for a document."""
    record = ComplianceRecord(
        document_id=document_id,
        gdpr_compliant=gdpr_compliant,
        ccpa_compliant=ccpa_compliant,
        risk_level=risk_level,
        violation_types=violation_types,
        recommendations=recommendations,
        overall_score=overall_score,
    )
    db.add(record)
    db.flush()
    return record


# ── AuditLog CRUD ─────────────────────────────────────────────────────────────

def log_audit_event(
    db: Session,
    action: str,
    user_id: Optional[int] = None,
    resource_type: Optional[str] = None,
    resource_id: Optional[int] = None,
    details: Optional[Dict] = None,
    ip_address: Optional[str] = None,
    user_agent: Optional[str] = None,
    status: str = "SUCCESS",
) -> AuditLog:
    """
    Append an immutable audit log entry.

    Args:
        db:            Active database session.
        action:        Action description (e.g., 'user.login', 'document.scan').
        user_id:       ID of the acting user (None for system events).
        resource_type: Type of resource affected (e.g., 'document').
        resource_id:   ID of the affected resource.
        details:       Additional context as a JSON-serializable dict.
        ip_address:    Client IP address.
        user_agent:    Client user-agent string.
        status:        SUCCESS | FAILURE | WARNING.

    Returns:
        AuditLog: The created audit log record.
    """
    log_entry = AuditLog(
        user_id=user_id,
        action=action,
        resource_type=resource_type,
        resource_id=resource_id,
        details=details,
        ip_address=ip_address,
        user_agent=user_agent,
        status=status,
    )
    db.add(log_entry)
    db.flush()
    return log_entry
