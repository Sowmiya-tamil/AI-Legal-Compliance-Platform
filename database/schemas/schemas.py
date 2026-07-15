"""
database/schemas/schemas.py
============================
Pydantic v2 request/response schemas for all API endpoints.
Provides strong validation, serialization, and OpenAPI documentation.

Author: Automated Legal Compliance Platform
Day: 1 — Machine Learning Foundation
"""

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator


# ── Base Configuration ────────────────────────────────────────────────────────

class BaseSchema(BaseModel):
    """Base schema with ORM mode and strict configuration."""
    model_config = ConfigDict(
        from_attributes=True,
        str_strip_whitespace=True,
        protected_namespaces=(),  # Allow model_* field names without Pydantic warnings
    )


# ── Authentication Schemas ────────────────────────────────────────────────────

class UserRegisterRequest(BaseSchema):
    """Schema for new user registration."""
    username: str = Field(
        ..., min_length=3, max_length=50,
        description="Unique username (3–50 chars, alphanumeric + _ -)",
        example="john_doe"
    )
    email: EmailStr = Field(..., description="Valid email address.", example="john@example.com")
    full_name: Optional[str] = Field(None, max_length=120, example="John Doe")
    password: str = Field(
        ..., min_length=8,
        description="Password (min 8 chars, must contain uppercase, lowercase, digit)",
        example="SecurePass1"
    )
    role: str = Field(
        default="VIEWER",
        description="User role: ADMIN | ANALYST | VIEWER",
        example="ANALYST"
    )

    @field_validator("role")
    @classmethod
    def validate_role(cls, v: str) -> str:
        allowed = {"ADMIN", "ANALYST", "VIEWER"}
        v_upper = v.upper()
        if v_upper not in allowed:
            raise ValueError(f"Role must be one of {allowed}.")
        return v_upper


class UserLoginRequest(BaseSchema):
    """Schema for user login."""
    username: str = Field(..., example="john_doe")
    password: str = Field(..., example="SecurePass1")


class TokenResponse(BaseSchema):
    """JWT token response returned after successful login."""
    access_token: str = Field(..., description="JWT access token.")
    refresh_token: str = Field(..., description="JWT refresh token.")
    token_type: str = Field(default="bearer", description="Token type (always 'bearer').")
    expires_in: int = Field(..., description="Access token TTL in seconds.")


class TokenRefreshRequest(BaseSchema):
    """Request body for refreshing an access token."""
    refresh_token: str = Field(..., description="Valid refresh token.")


class UserResponse(BaseSchema):
    """Public user profile response (excludes sensitive fields)."""
    id: int
    username: str
    email: str
    full_name: Optional[str]
    role: str
    is_active: bool
    created_at: datetime
    last_login: Optional[datetime]


# ── Document Schemas ──────────────────────────────────────────────────────────

class DocumentUploadResponse(BaseSchema):
    """Response after a document is successfully uploaded."""
    id: int
    filename: str
    file_type: Optional[str]
    file_size_kb: Optional[float]
    word_count: Optional[int]
    status: str
    created_at: datetime


class DocumentResponse(BaseSchema):
    """Full document metadata response."""
    id: int
    user_id: int
    filename: str
    file_type: Optional[str]
    file_size_kb: Optional[float]
    word_count: Optional[int]
    status: str
    created_at: datetime
    updated_at: datetime


# ── Scan Schemas ──────────────────────────────────────────────────────────────

class TextScanRequest(BaseSchema):
    """Request body for scanning a raw text snippet."""
    text: str = Field(
        ...,
        min_length=10,
        max_length=100_000,
        description="The text to scan for PII entities.",
        example="Please contact John at john.doe@gmail.com or call +91-9876543210."
    )
    document_id: Optional[int] = Field(
        None,
        description="Optional document ID to associate the scan with."
    )


class PiiEntityResponse(BaseSchema):
    """Individual detected PII entity."""
    entity_text: str = Field(..., description="The detected PII text.")
    entity_type: str = Field(..., description="PII category (EMAIL, PHONE, etc.).")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Detection confidence score.")
    start_char: Optional[int] = Field(None, description="Start character index in original text.")
    end_char: Optional[int] = Field(None, description="End character index in original text.")
    context_snippet: Optional[str] = Field(None, description="Surrounding text context.")
    detection_method: str = Field(default="ML", description="ML | REGEX | NER")


class ScanResultResponse(BaseSchema):
    """Complete scan result for a text or document."""
    scan_id: Optional[int] = Field(None, description="Database ID of the scan result.")
    document_id: Optional[int] = None
    original_text: str = Field(..., description="The input text that was scanned.")
    total_entities_detected: int = Field(..., description="Total count of PII entities found.")
    pii_categories_found: Dict[str, int] = Field(
        ..., description="Count per PII category (e.g., {'EMAIL': 2, 'PHONE': 1})."
    )
    entities: List[PiiEntityResponse] = Field(..., description="List of all detected entities.")
    risk_score: float = Field(..., ge=0.0, le=1.0, description="Composite risk score (0–1).")
    risk_level: str = Field(..., description="LOW | MEDIUM | HIGH | CRITICAL")
    model_used: str = Field(..., description="Name of the model used for detection.")
    processing_time_ms: float = Field(..., description="Processing time in milliseconds.")


# ── Model Registry Schemas ────────────────────────────────────────────────────

class ModelMetricsResponse(BaseSchema):
    """Performance metrics for a single trained model."""
    model_name: str
    model_type: str
    version: str
    accuracy: Optional[float]
    f1_score: Optional[float]
    precision: Optional[float]
    recall: Optional[float]
    training_samples: Optional[int]
    is_active: bool
    trained_at: datetime


class ModelComparisonResponse(BaseSchema):
    """Comparison of all registered models."""
    models: List[ModelMetricsResponse]
    best_model: str = Field(..., description="Name of the best-performing model.")
    comparison_metric: str = Field(
        default="f1_score", description="Metric used to rank models."
    )


class TrainModelsRequest(BaseSchema):
    """Request to trigger model (re)training."""
    force_retrain: bool = Field(
        default=False,
        description="If True, retrain even if models already exist."
    )


class TrainModelsResponse(BaseSchema):
    """Response after model training is complete."""
    status: str
    message: str
    models_trained: List[str]
    best_model: str
    best_f1_score: float
    training_duration_seconds: float


# ── Compliance Schemas ────────────────────────────────────────────────────────

class ComplianceEvaluationResponse(BaseSchema):
    """GDPR/CCPA compliance evaluation for a document."""
    document_id: Optional[int]
    gdpr_compliant: Optional[bool]
    ccpa_compliant: Optional[bool]
    risk_level: str
    overall_score: Optional[float]
    violation_types: Optional[Dict[str, Any]]
    recommendations: Optional[List[str]]
    evaluated_at: datetime


# ── Generic Schemas ───────────────────────────────────────────────────────────

class HealthCheckResponse(BaseSchema):
    """API health check response."""
    status: str = Field(..., example="healthy")
    version: str = Field(..., example="1.0.0")
    database: str = Field(..., example="connected")
    timestamp: datetime


class ErrorResponse(BaseSchema):
    """Standardized API error response."""
    error: str = Field(..., description="Error type / code.")
    message: str = Field(..., description="Human-readable error description.")
    details: Optional[Any] = Field(None, description="Additional error context.")
    request_id: Optional[str] = Field(None, description="Correlation ID for tracing.")


class SuccessResponse(BaseSchema):
    """Generic success response."""
    status: str = Field(default="success")
    message: str
    data: Optional[Any] = None


class PaginatedResponse(BaseSchema):
    """Wrapper for paginated list responses."""
    items: List[Any]
    total: int
    page: int
    page_size: int
    total_pages: int
