"""
backend/authentication/rbac.py
================================
Role-Based Access Control (RBAC) — FastAPI dependencies for
protecting routes based on user roles.

Role Hierarchy:
    ADMIN   > ANALYST > VIEWER

Permissions:
    ADMIN   — All operations (train models, manage users, full access)
    ANALYST — Scan documents, view results, download reports
    VIEWER  — Read-only access (dashboards, reports, scan history)

Author: Automated Legal Compliance Platform
Day: 1 — Machine Learning Foundation
"""

from typing import Optional, Set

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from backend.authentication.jwt_handler import verify_access_token
from utils.logger import get_logger

logger = get_logger(__name__)

# ── Role Constants ────────────────────────────────────────────────────────────

ROLE_ADMIN: str = "ADMIN"
ROLE_ANALYST: str = "ANALYST"
ROLE_VIEWER: str = "VIEWER"

# Ordered hierarchy: higher index = higher privilege
_ROLE_HIERARCHY: dict = {ROLE_VIEWER: 0, ROLE_ANALYST: 1, ROLE_ADMIN: 2}

# ── Bearer Token Extractor ────────────────────────────────────────────────────

_bearer_scheme = HTTPBearer(auto_error=False)


def _extract_token(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer_scheme),
) -> Optional[str]:
    """Extract the raw JWT string from the Authorization header."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        return None
    return credentials.credentials


# ── Token Payload Dependency ──────────────────────────────────────────────────

def get_current_user_payload(
    token: Optional[str] = Depends(_extract_token),
) -> dict:
    """
    FastAPI dependency that validates the Bearer token and returns its payload.

    Raises HTTP 401 if the token is missing or invalid.

    Args:
        token: Raw JWT string from the Authorization header.

    Returns:
        dict: Decoded token payload containing sub, role, uid, etc.

    Raises:
        HTTPException: 401 Unauthorized if authentication fails.
    """
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Please provide a valid Bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    payload = verify_access_token(token)
    if payload is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return payload


# ── Role Enforcement Dependencies ─────────────────────────────────────────────

def _require_role(minimum_role: str):
    """
    Factory that returns a FastAPI dependency enforcing a minimum role level.

    Args:
        minimum_role: The lowest acceptable role (VIEWER | ANALYST | ADMIN).

    Returns:
        A callable FastAPI dependency that validates the caller's role.
    """
    def dependency(payload: dict = Depends(get_current_user_payload)) -> dict:
        user_role: str = payload.get("role", ROLE_VIEWER)
        user_level: int = _ROLE_HIERARCHY.get(user_role, -1)
        required_level: int = _ROLE_HIERARCHY.get(minimum_role, 0)

        if user_level < required_level:
            logger.warning(
                "Access denied: user role=%s, required=%s, user_id=%s",
                user_role, minimum_role, payload.get("uid"),
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    f"Insufficient permissions. "
                    f"Required role: {minimum_role}. Your role: {user_role}."
                ),
            )
        return payload

    return dependency


# Pre-built role dependencies for use in route decorators
require_viewer: callable = _require_role(ROLE_VIEWER)
require_analyst: callable = _require_role(ROLE_ANALYST)
require_admin: callable = _require_role(ROLE_ADMIN)


# ── Helper Functions ──────────────────────────────────────────────────────────

def get_user_id_from_payload(payload: dict) -> int:
    """
    Safely extract the user ID from a JWT payload dict.

    Args:
        payload: Decoded JWT payload.

    Returns:
        int: User database ID.

    Raises:
        HTTPException: 401 if the user ID is missing from the payload.
    """
    user_id = payload.get("uid")
    if user_id is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token: missing user ID claim.",
        )
    return int(user_id)


def get_username_from_payload(payload: dict) -> str:
    """
    Safely extract the username (subject) from a JWT payload.

    Args:
        payload: Decoded JWT payload.

    Returns:
        str: Username string.
    """
    return payload.get("sub", "unknown")


def has_role(payload: dict, required_role: str) -> bool:
    """
    Check if a user payload meets the required minimum role level.

    Args:
        payload:       Decoded JWT payload.
        required_role: Minimum role string (VIEWER | ANALYST | ADMIN).

    Returns:
        bool: True if the user's role meets or exceeds the required level.
    """
    user_role = payload.get("role", ROLE_VIEWER)
    user_level = _ROLE_HIERARCHY.get(user_role, -1)
    required_level = _ROLE_HIERARCHY.get(required_role, 0)
    return user_level >= required_level
