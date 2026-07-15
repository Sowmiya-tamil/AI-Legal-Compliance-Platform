"""
backend/core/exceptions.py
============================
Custom exception classes and global FastAPI exception handlers.
Provides consistent, structured JSON error responses for all error scenarios.

Author: Automated Legal Compliance Platform
Day: 1 — Machine Learning Foundation
"""

from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from utils.helpers import generate_request_id, utc_now_str
from utils.logger import get_logger

logger = get_logger(__name__)


# ── Custom Exception Classes ──────────────────────────────────────────────────

class AppBaseException(Exception):
    """
    Base class for all application-specific exceptions.
    Carries an HTTP status code and a structured message.
    """

    def __init__(
        self,
        message: str,
        status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR,
        details: Optional[Any] = None,
    ) -> None:
        self.message = message
        self.status_code = status_code
        self.details = details
        super().__init__(self.message)


class AuthenticationError(AppBaseException):
    """Raised when authentication credentials are invalid or missing."""

    def __init__(self, message: str = "Authentication failed.", details: Optional[Any] = None) -> None:
        super().__init__(message, status_code=status.HTTP_401_UNAUTHORIZED, details=details)


class AuthorizationError(AppBaseException):
    """Raised when a user lacks permission to perform an action."""

    def __init__(self, message: str = "Permission denied.", details: Optional[Any] = None) -> None:
        super().__init__(message, status_code=status.HTTP_403_FORBIDDEN, details=details)


class ResourceNotFoundError(AppBaseException):
    """Raised when a requested resource does not exist."""

    def __init__(self, resource: str, resource_id: Any = None) -> None:
        msg = f"{resource} not found."
        if resource_id is not None:
            msg = f"{resource} with ID '{resource_id}' not found."
        super().__init__(msg, status_code=status.HTTP_404_NOT_FOUND)


class DuplicateResourceError(AppBaseException):
    """Raised when attempting to create a resource that already exists."""

    def __init__(self, message: str, details: Optional[Any] = None) -> None:
        super().__init__(message, status_code=status.HTTP_409_CONFLICT, details=details)


class ValidationAppError(AppBaseException):
    """Raised when business-logic validation fails (distinct from Pydantic errors)."""

    def __init__(self, message: str, details: Optional[Any] = None) -> None:
        super().__init__(message, status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, details=details)


class MLModelError(AppBaseException):
    """Raised when the ML model is unavailable or prediction fails."""

    def __init__(self, message: str = "ML model error.", details: Optional[Any] = None) -> None:
        super().__init__(message, status_code=status.HTTP_503_SERVICE_UNAVAILABLE, details=details)


class DatabaseError(AppBaseException):
    """Raised on unexpected database errors."""

    def __init__(self, message: str = "Database error occurred.", details: Optional[Any] = None) -> None:
        super().__init__(message, status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, details=details)


# ── Error Response Builder ────────────────────────────────────────────────────

def _build_error_response(
    error: str,
    message: str,
    status_code: int,
    details: Optional[Any] = None,
    request_id: Optional[str] = None,
) -> JSONResponse:
    """
    Build a standardized JSON error response.

    Args:
        error:      Short error type/code string.
        message:    Human-readable error description.
        status_code: HTTP status code.
        details:    Additional context (optional).
        request_id: Correlation ID for tracing.

    Returns:
        JSONResponse: Structured JSON error response.
    """
    body = {
        "error": error,
        "message": message,
        "timestamp": utc_now_str(),
        "request_id": request_id or generate_request_id(),
    }
    if details is not None:
        body["details"] = details
    return JSONResponse(status_code=status_code, content=body)


# ── Exception Handlers ────────────────────────────────────────────────────────

async def app_exception_handler(request: Request, exc: AppBaseException) -> JSONResponse:
    """Handle all custom AppBaseException subclasses."""
    logger.warning(
        "AppException [%d] %s — path=%s",
        exc.status_code, exc.message, request.url.path
    )
    return _build_error_response(
        error=type(exc).__name__,
        message=exc.message,
        status_code=exc.status_code,
        details=exc.details,
    )


async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    """Handle FastAPI's built-in HTTPException."""
    logger.warning(
        "HTTPException [%d] %s — path=%s",
        exc.status_code, exc.detail, request.url.path
    )
    return _build_error_response(
        error="HTTPException",
        message=str(exc.detail),
        status_code=exc.status_code,
    )


async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Handle Pydantic request validation errors with field-level detail."""
    errors = []
    for error in exc.errors():
        field = " → ".join(str(loc) for loc in error.get("loc", []))
        errors.append({"field": field, "message": error.get("msg", "Validation error")})

    logger.warning(
        "ValidationError on %s: %s", request.url.path, errors
    )
    return _build_error_response(
        error="ValidationError",
        message="Request validation failed. Please check the submitted data.",
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        details=errors,
    )


async def generic_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Catch-all handler for unhandled exceptions — prevents stack trace leakage."""
    request_id = generate_request_id()
    logger.exception(
        "Unhandled exception [%s] on %s: %s",
        request_id, request.url.path, exc
    )
    return _build_error_response(
        error="InternalServerError",
        message="An unexpected error occurred. Please try again or contact support.",
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        request_id=request_id,
    )


# ── Registration Helper ───────────────────────────────────────────────────────

def register_exception_handlers(app: FastAPI) -> None:
    """
    Register all custom exception handlers with the FastAPI application.

    Call this function once during application startup in the app factory.

    Args:
        app: The FastAPI application instance.
    """
    app.add_exception_handler(AppBaseException, app_exception_handler)
    app.add_exception_handler(HTTPException, http_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    app.add_exception_handler(Exception, generic_exception_handler)
    logger.info("Exception handlers registered.")
