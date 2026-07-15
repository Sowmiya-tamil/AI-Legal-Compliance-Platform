"""
utils/helpers.py
================
Shared utility functions used across the entire platform.
Contains text utilities, file I/O helpers, and common transformations.

Author: Automated Legal Compliance Platform
Day: 1 — Machine Learning Foundation
"""

import hashlib
import json
import os
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Union

from utils.logger import get_logger

logger = get_logger(__name__)


# ── Text Utilities ────────────────────────────────────────────────────────────

def generate_request_id() -> str:
    """
    Generate a unique request correlation ID (UUID4).

    Returns:
        str: A hyphenated UUID4 string (e.g., '550e8400-e29b-41d4-a716-446655440000').
    """
    return str(uuid.uuid4())


def utc_now() -> datetime:
    """
    Return the current UTC datetime with timezone info.

    Returns:
        datetime: Timezone-aware UTC datetime object.
    """
    return datetime.now(timezone.utc)


def utc_now_str() -> str:
    """
    Return the current UTC datetime as an ISO 8601 string.

    Returns:
        str: ISO 8601 formatted UTC timestamp.
    """
    return utc_now().isoformat()


def hash_text(text: str) -> str:
    """
    Compute a SHA-256 hash of the given text string.

    Used for deduplication and change detection.

    Args:
        text: Input string to hash.

    Returns:
        str: 64-character hexadecimal SHA-256 digest.
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def truncate_text(text: str, max_length: int = 200, suffix: str = "...") -> str:
    """
    Truncate text to a maximum character length, appending a suffix.

    Args:
        text:       Input string.
        max_length: Maximum number of characters before truncation.
        suffix:     String appended when truncation occurs.

    Returns:
        str: Truncated (or original) string.
    """
    if len(text) <= max_length:
        return text
    return text[:max_length - len(suffix)] + suffix


def count_words(text: str) -> int:
    """
    Count the number of whitespace-delimited words in a string.

    Args:
        text: Input string.

    Returns:
        int: Word count.
    """
    return len(text.split())


def sanitize_filename(filename: str) -> str:
    """
    Remove unsafe characters from a filename, retaining alphanumerics,
    dots, hyphens, and underscores.

    Args:
        filename: Raw filename string.

    Returns:
        str: Sanitized filename safe for filesystem use.
    """
    return re.sub(r"[^\w\-.]", "_", filename)


# ── File I/O Utilities ────────────────────────────────────────────────────────

def ensure_directory(path: str) -> None:
    """
    Create a directory (and all parents) if it does not already exist.

    Args:
        path: Absolute or relative path to the directory.
    """
    os.makedirs(path, exist_ok=True)


def read_json(filepath: str) -> Dict[str, Any]:
    """
    Read and parse a JSON file.

    Args:
        filepath: Path to the JSON file.

    Returns:
        Dict[str, Any]: Parsed JSON content as a dictionary.

    Raises:
        FileNotFoundError: If the file does not exist.
        json.JSONDecodeError: If the file is not valid JSON.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"JSON file not found: {filepath}")
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(filepath: str, data: Dict[str, Any], indent: int = 2) -> None:
    """
    Serialize data to a JSON file, creating parent directories if needed.

    Args:
        filepath: Destination file path.
        data:     Data to serialize.
        indent:   JSON indentation level.
    """
    ensure_directory(os.path.dirname(filepath))
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, default=str)
    logger.debug("JSON written to %s", filepath)


def file_exists(filepath: str) -> bool:
    """
    Check whether a file exists at the given path.

    Args:
        filepath: Path to check.

    Returns:
        bool: True if the file exists and is a regular file.
    """
    return os.path.isfile(filepath)


def get_file_size_kb(filepath: str) -> float:
    """
    Return the size of a file in kilobytes.

    Args:
        filepath: Path to the file.

    Returns:
        float: File size in KB, or 0.0 if the file does not exist.
    """
    if not os.path.isfile(filepath):
        return 0.0
    return os.path.getsize(filepath) / 1024.0


# ── Data Utilities ────────────────────────────────────────────────────────────

def flatten_dict(
    d: Dict[str, Any],
    parent_key: str = "",
    sep: str = ".",
) -> Dict[str, Any]:
    """
    Flatten a nested dictionary using dot-notation keys.

    Args:
        d:          Input dictionary (may be nested).
        parent_key: Key prefix for nested levels.
        sep:        Separator between key segments.

    Returns:
        Dict[str, Any]: Flat dictionary with dot-notation keys.

    Example:
        >>> flatten_dict({"a": {"b": 1}})
        {'a.b': 1}
    """
    items: List = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(flatten_dict(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """
    Perform division without raising ZeroDivisionError.

    Args:
        numerator:   The dividend.
        denominator: The divisor.
        default:     Value returned when denominator is zero.

    Returns:
        float: Division result or default value.
    """
    return numerator / denominator if denominator != 0 else default


def format_percentage(value: float, decimals: int = 2) -> str:
    """
    Format a float fraction as a percentage string.

    Args:
        value:    Float in [0.0, 1.0] range.
        decimals: Number of decimal places.

    Returns:
        str: Formatted percentage string (e.g., '95.43%').
    """
    return f"{value * 100:.{decimals}f}%"
