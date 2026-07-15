"""
database/models/models.py
=========================
SQLAlchemy ORM models for all Day 1 database tables.

Tables created:
  - users            — Authentication, roles, profile
  - documents        — Uploaded document metadata
  - scan_results     — PII detection results per scan
  - pii_entities     — Individual detected PII entity records
  - compliance_records — GDPR/CCPA compliance evaluation per document
  - model_registry   — Trained ML model versions and metrics
  - audit_logs       — Immutable system audit trail

Author: Automated Legal Compliance Platform
Day: 1 — Machine Learning Foundation
"""

from datetime import datetime, timezone
from typing import List, Optional

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from database.database import Base


def _utcnow() -> datetime:
    """Return the current UTC datetime (timezone-aware)."""
    return datetime.now(timezone.utc)


# ── User Model ────────────────────────────────────────────────────────────────

class User(Base):
    """
    Stores registered user accounts with hashed passwords and RBAC roles.

    Roles:
        ADMIN   — Full access: train models, manage users, view all reports.
        ANALYST — Can scan documents and view results.
        VIEWER  — Read-only access to reports and dashboards.
    """

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    username: Mapped[str] = mapped_column(
        String(50), unique=True, nullable=False, index=True
    )
    email: Mapped[str] = mapped_column(
        String(255), unique=True, nullable=False, index=True
    )
    full_name: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    hashed_password: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[str] = mapped_column(
        String(20), nullable=False, default="VIEWER"
    )  # ADMIN | ANALYST | VIEWER
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )
    last_login: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    # Relationships
    documents: Mapped[List["Document"]] = relationship(
        "Document", back_populates="owner", cascade="all, delete-orphan"
    )
    audit_logs: Mapped[List["AuditLog"]] = relationship(
        "AuditLog", back_populates="user"
    )

    def __repr__(self) -> str:
        return f"<User id={self.id} username={self.username!r} role={self.role!r}>"


# ── Document Model ────────────────────────────────────────────────────────────

class Document(Base):
    """
    Stores metadata about documents uploaded for PII scanning.

    The actual file content is not stored in the database;
    only metadata and the extracted text are persisted.
    """

    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    user_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    file_type: Mapped[Optional[str]] = mapped_column(String(20), nullable=True)
    file_size_kb: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    content_hash: Mapped[Optional[str]] = mapped_column(
        String(64), nullable=True, index=True
    )  # SHA-256 for deduplication
    content_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    word_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    status: Mapped[str] = mapped_column(
        String(20), nullable=False, default="PENDING"
    )  # PENDING | SCANNING | COMPLETED | ERROR
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )

    # Relationships
    owner: Mapped["User"] = relationship("User", back_populates="documents")
    scan_results: Mapped[List["ScanResult"]] = relationship(
        "ScanResult", back_populates="document", cascade="all, delete-orphan"
    )
    compliance_records: Mapped[List["ComplianceRecord"]] = relationship(
        "ComplianceRecord", back_populates="document", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return f"<Document id={self.id} filename={self.filename!r} status={self.status!r}>"


# ── ScanResult Model ──────────────────────────────────────────────────────────

class ScanResult(Base):
    """
    Stores the aggregate PII detection result for a single document scan.

    Each scan is associated with a Document and contains summary metrics.
    Individual entity detections are stored in PiiEntity.
    """

    __tablename__ = "scan_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    document_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True
    )
    model_name: Mapped[str] = mapped_column(
        String(100), nullable=False, default="best_pii_classifier"
    )
    total_entities_detected: Mapped[int] = mapped_column(Integer, default=0)
    pii_categories_found: Mapped[Optional[dict]] = mapped_column(
        JSON, nullable=True
    )  # {"EMAIL": 3, "PHONE": 1, ...}
    risk_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    # 0.0–1.0 composite risk score
    processing_time_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )

    # Relationships
    document: Mapped["Document"] = relationship(
        "Document", back_populates="scan_results"
    )
    pii_entities: Mapped[List["PiiEntity"]] = relationship(
        "PiiEntity", back_populates="scan_result", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return (
            f"<ScanResult id={self.id} document_id={self.document_id} "
            f"entities={self.total_entities_detected}>"
        )


# ── PiiEntity Model ───────────────────────────────────────────────────────────

class PiiEntity(Base):
    """
    Stores each individual PII entity detected within a document.

    Linked to ScanResult to group entities by scan run.
    """

    __tablename__ = "pii_entities"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    scan_result_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("scan_results.id", ondelete="CASCADE"), nullable=False, index=True
    )
    entity_text: Mapped[str] = mapped_column(Text, nullable=False)
    entity_type: Mapped[str] = mapped_column(
        String(50), nullable=False, index=True
    )  # EMAIL | PHONE | AADHAAR | ...
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    start_char: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    end_char: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    context_snippet: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    detection_method: Mapped[str] = mapped_column(
        String(50), nullable=False, default="ML"
    )  # ML | REGEX | NER (extended in Day 5)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )

    # Relationships
    scan_result: Mapped["ScanResult"] = relationship(
        "ScanResult", back_populates="pii_entities"
    )

    def __repr__(self) -> str:
        return (
            f"<PiiEntity id={self.id} type={self.entity_type!r} "
            f"confidence={self.confidence:.2f}>"
        )


# ── ComplianceRecord Model ────────────────────────────────────────────────────

class ComplianceRecord(Base):
    """
    Stores the GDPR/CCPA compliance evaluation for a document.

    Risk level interpretation:
        LOW    — Few/no PII entities, minimal regulatory exposure.
        MEDIUM — Some PII entities; review recommended.
        HIGH   — Significant PII; compliance action required.
        CRITICAL — Severe PII exposure; immediate remediation needed.
    """

    __tablename__ = "compliance_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    document_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True
    )
    gdpr_compliant: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)
    ccpa_compliant: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)
    risk_level: Mapped[str] = mapped_column(
        String(20), nullable=False, default="UNKNOWN"
    )  # LOW | MEDIUM | HIGH | CRITICAL | UNKNOWN
    violation_types: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    recommendations: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    overall_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    evaluated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )

    # Relationships
    document: Mapped["Document"] = relationship(
        "Document", back_populates="compliance_records"
    )

    def __repr__(self) -> str:
        return (
            f"<ComplianceRecord id={self.id} document_id={self.document_id} "
            f"risk={self.risk_level!r}>"
        )


# ── ModelRegistry Model ───────────────────────────────────────────────────────

class ModelRegistry(Base):
    """
    Tracks trained ML/DL model versions, hyperparameters, and evaluation metrics.

    Enables model versioning and rollback.
    The `is_active` flag marks the currently deployed model.
    """

    __tablename__ = "model_registry"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    model_name: Mapped[str] = mapped_column(
        String(100), nullable=False, index=True
    )  # logistic_regression | random_forest | svm | etc.
    model_type: Mapped[str] = mapped_column(
        String(50), nullable=False
    )  # ML | DL | NLP | SLM
    version: Mapped[str] = mapped_column(String(20), nullable=False, default="1.0.0")
    file_path: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    vectorizer_path: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    accuracy: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    f1_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    precision: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    recall: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    hyperparameters: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    training_samples: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    trained_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )

    def __repr__(self) -> str:
        return (
            f"<ModelRegistry id={self.id} name={self.model_name!r} "
            f"version={self.version!r} active={self.is_active}>"
        )


# ── AuditLog Model ────────────────────────────────────────────────────────────

class AuditLog(Base):
    """
    Immutable audit trail for all significant system events.

    Records user actions, API calls, model training, and compliance events.
    Rows should never be deleted or updated — append only.
    """

    __tablename__ = "audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    user_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True
    )
    action: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    resource_type: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    resource_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    details: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    ip_address: Mapped[Optional[str]] = mapped_column(String(45), nullable=True)
    user_agent: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    status: Mapped[str] = mapped_column(
        String(20), nullable=False, default="SUCCESS"
    )  # SUCCESS | FAILURE | WARNING
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False, index=True
    )

    # Relationships
    user: Mapped[Optional["User"]] = relationship("User", back_populates="audit_logs")

    def __repr__(self) -> str:
        return (
            f"<AuditLog id={self.id} action={self.action!r} "
            f"user_id={self.user_id} status={self.status!r}>"
        )
