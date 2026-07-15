"""
backend/authentication/jwt_handler.py
======================================
JWT token creation, validation, and refresh logic.
Uses python-jose for signing/verification and passlib for password hashing.

Author: Automated Legal Compliance Platform
Day: 1 — Machine Learning Foundation
"""

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

from jose import JWTError, jwt
from passlib.context import CryptContext

from utils.logger import get_logger

logger = get_logger(__name__)

# ── Password Hashing Context ──────────────────────────────────────────────────

_pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")


def hash_password(plain_password: str) -> str:
    """
    Hash a plain-text password using bcrypt.

    Args:
        plain_password: The raw password string entered by the user.

    Returns:
        str: Bcrypt-hashed password string safe for database storage.
    """
    return _pwd_context.hash(plain_password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """
    Verify a plain-text password against a stored bcrypt hash.

    Args:
        plain_password:  Raw password to verify.
        hashed_password: Stored bcrypt hash from the database.

    Returns:
        bool: True if the password matches, False otherwise.
    """
    return _pwd_context.verify(plain_password, hashed_password)


# ── Token Factory ─────────────────────────────────────────────────────────────

def _get_jwt_settings() -> Dict[str, Any]:
    """Load JWT configuration from application settings."""
    try:
        from backend.config.settings import settings
        return {
            "secret_key": settings.SECRET_KEY,
            "algorithm": settings.ALGORITHM,
            "access_expire_minutes": settings.ACCESS_TOKEN_EXPIRE_MINUTES,
            "refresh_expire_days": settings.REFRESH_TOKEN_EXPIRE_DAYS,
        }
    except Exception:
        return {
            "secret_key": "fallback-secret-key",
            "algorithm": "HS256",
            "access_expire_minutes": 30,
            "refresh_expire_days": 7,
        }


def create_access_token(
    subject: str,
    role: str,
    user_id: int,
    extra_claims: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Create a signed JWT access token.

    Args:
        subject:      The token subject — typically the username.
        role:         The user's role (ADMIN | ANALYST | VIEWER).
        user_id:      The user's database primary key.
        extra_claims: Optional additional claims to embed in the token.

    Returns:
        str: Signed JWT access token string.
    """
    cfg = _get_jwt_settings()
    expire = datetime.now(timezone.utc) + timedelta(minutes=cfg["access_expire_minutes"])

    payload: Dict[str, Any] = {
        "sub": subject,
        "role": role,
        "uid": user_id,
        "type": "access",
        "iat": datetime.now(timezone.utc),
        "exp": expire,
    }

    if extra_claims:
        payload.update(extra_claims)

    token = jwt.encode(payload, cfg["secret_key"], algorithm=cfg["algorithm"])
    logger.debug("Access token created for subject=%s expires=%s", subject, expire.isoformat())
    return token


def create_refresh_token(subject: str, user_id: int) -> str:
    """
    Create a signed JWT refresh token with a longer TTL.

    Args:
        subject: The token subject — typically the username.
        user_id: The user's database primary key.

    Returns:
        str: Signed JWT refresh token string.
    """
    cfg = _get_jwt_settings()
    expire = datetime.now(timezone.utc) + timedelta(days=cfg["refresh_expire_days"])

    payload: Dict[str, Any] = {
        "sub": subject,
        "uid": user_id,
        "type": "refresh",
        "iat": datetime.now(timezone.utc),
        "exp": expire,
    }

    return jwt.encode(payload, cfg["secret_key"], algorithm=cfg["algorithm"])


def decode_token(token: str) -> Dict[str, Any]:
    """
    Decode and validate a JWT token.

    Args:
        token: The raw JWT string.

    Returns:
        Dict[str, Any]: Decoded token payload.

    Raises:
        JWTError: If the token is invalid, expired, or tampered.
    """
    cfg = _get_jwt_settings()
    payload = jwt.decode(token, cfg["secret_key"], algorithms=[cfg["algorithm"]])
    return payload


def verify_access_token(token: str) -> Optional[Dict[str, Any]]:
    """
    Safely verify an access token, returning None on any failure.

    Args:
        token: The raw JWT access token string.

    Returns:
        Dict[str, Any]: Decoded payload if valid, None if invalid/expired.
    """
    try:
        payload = decode_token(token)
        if payload.get("type") != "access":
            logger.warning("Token verification failed: not an access token.")
            return None
        return payload
    except JWTError as exc:
        logger.warning("Access token verification failed: %s", exc)
        return None


def verify_refresh_token(token: str) -> Optional[Dict[str, Any]]:
    """
    Safely verify a refresh token, returning None on any failure.

    Args:
        token: The raw JWT refresh token string.

    Returns:
        Dict[str, Any]: Decoded payload if valid, None if invalid/expired.
    """
    try:
        payload = decode_token(token)
        if payload.get("type") != "refresh":
            logger.warning("Token verification failed: not a refresh token.")
            return None
        return payload
    except JWTError as exc:
        logger.warning("Refresh token verification failed: %s", exc)
        return None


def get_token_expire_seconds() -> int:
    """Return the access token TTL in seconds."""
    cfg = _get_jwt_settings()
    return cfg["access_expire_minutes"] * 60
