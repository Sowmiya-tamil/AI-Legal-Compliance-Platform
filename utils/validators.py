"""
utils/validators.py
===================
Input validation utilities for API requests and data ingestion.
Provides reusable validation functions with clear error messages.

Author: Automated Legal Compliance Platform
Day: 1 — Machine Learning Foundation
"""

import re
from typing import Optional

from utils.logger import get_logger

logger = get_logger(__name__)


# ── Regex Patterns ────────────────────────────────────────────────────────────

_EMAIL_PATTERN: re.Pattern = re.compile(
    r"^[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}$"
)
_USERNAME_PATTERN: re.Pattern = re.compile(r"^[a-zA-Z0-9_\-]{3,50}$")
_PHONE_PATTERN: re.Pattern = re.compile(
    r"^(\+91[\-\s]?)?[6-9]\d{9}$|^(\+1[\-\s]?)?[2-9]\d{9}$"
)


# ── Text Validators ───────────────────────────────────────────────────────────

def validate_text_not_empty(text: str, field_name: str = "text") -> str:
    """
    Ensure a string is non-empty after stripping whitespace.

    Args:
        text:       Input string.
        field_name: Display name of the field (used in error messages).

    Returns:
        str: Stripped, non-empty string.

    Raises:
        ValueError: If the stripped string is empty.
    """
    stripped = text.strip()
    if not stripped:
        raise ValueError(f"'{field_name}' must not be empty.")
    return stripped


def validate_text_length(
    text: str,
    min_length: int = 1,
    max_length: int = 100_000,
    field_name: str = "text",
) -> str:
    """
    Validate that text length is within an acceptable range.

    Args:
        text:       Input string.
        min_length: Minimum allowed character count.
        max_length: Maximum allowed character count.
        field_name: Display name of the field.

    Returns:
        str: The validated text string.

    Raises:
        ValueError: If length is outside the specified bounds.
    """
    length = len(text)
    if length < min_length:
        raise ValueError(
            f"'{field_name}' is too short ({length} chars). "
            f"Minimum is {min_length} characters."
        )
    if length > max_length:
        raise ValueError(
            f"'{field_name}' is too long ({length} chars). "
            f"Maximum is {max_length:,} characters."
        )
    return text


# ── Credential Validators ─────────────────────────────────────────────────────

def validate_email(email: str) -> str:
    """
    Validate and normalise an email address.

    Args:
        email: Raw email string.

    Returns:
        str: Lowercased, validated email address.

    Raises:
        ValueError: If the email format is invalid.
    """
    email = email.strip().lower()
    if not _EMAIL_PATTERN.match(email):
        raise ValueError(f"Invalid email address format: '{email}'.")
    return email


def validate_username(username: str) -> str:
    """
    Validate a username (3–50 chars; alphanumeric, underscore, hyphen).

    Args:
        username: Raw username string.

    Returns:
        str: Validated username.

    Raises:
        ValueError: If the username format is invalid.
    """
    username = username.strip()
    if not _USERNAME_PATTERN.match(username):
        raise ValueError(
            f"Invalid username '{username}'. Must be 3–50 characters and contain "
            "only letters, digits, underscores, or hyphens."
        )
    return username


def validate_password(password: str) -> str:
    """
    Validate password strength (minimum 8 characters, mixed case and digit).

    Args:
        password: Raw password string.

    Returns:
        str: Validated password.

    Raises:
        ValueError: If the password is too weak.
    """
    if len(password) < 8:
        raise ValueError("Password must be at least 8 characters long.")
    if not any(c.isupper() for c in password):
        raise ValueError("Password must contain at least one uppercase letter.")
    if not any(c.islower() for c in password):
        raise ValueError("Password must contain at least one lowercase letter.")
    if not any(c.isdigit() for c in password):
        raise ValueError("Password must contain at least one digit.")
    return password


# ── Data Validators ───────────────────────────────────────────────────────────

def validate_label(label: str, allowed_labels: list) -> str:
    """
    Ensure a label belongs to the set of permitted class names.

    Args:
        label:          The label string to validate.
        allowed_labels: List of valid class labels.

    Returns:
        str: Validated label (uppercase).

    Raises:
        ValueError: If the label is not in the allowed set.
    """
    label_upper = label.strip().upper()
    if label_upper not in [lb.upper() for lb in allowed_labels]:
        raise ValueError(
            f"Label '{label}' is not valid. Allowed labels: {allowed_labels}."
        )
    return label_upper


def validate_confidence(confidence: float) -> float:
    """
    Validate that a confidence score is in [0.0, 1.0].

    Args:
        confidence: Probability/confidence value.

    Returns:
        float: Validated confidence value.

    Raises:
        ValueError: If out of [0, 1] range.
    """
    if not (0.0 <= confidence <= 1.0):
        raise ValueError(
            f"Confidence must be between 0.0 and 1.0, got {confidence:.4f}."
        )
    return confidence


def validate_positive_int(value: int, field_name: str = "value") -> int:
    """
    Validate that an integer is strictly positive (> 0).

    Args:
        value:      Integer to validate.
        field_name: Display name of the field.

    Returns:
        int: Validated positive integer.

    Raises:
        ValueError: If value <= 0.
    """
    if value <= 0:
        raise ValueError(f"'{field_name}' must be a positive integer, got {value}.")
    return value
