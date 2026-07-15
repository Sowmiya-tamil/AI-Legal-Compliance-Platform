"""
utils/logger.py
===============
Centralized structured logging configuration for the entire platform.
Uses Python's built-in logging module with a structured format.
All modules import `get_logger` from this module.

Author: Automated Legal Compliance Platform
Day: 1 — Machine Learning Foundation
"""

import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from typing import Optional


_INITIALIZED: bool = False
_LOG_FORMAT: str = (
    "[%(asctime)s] %(levelname)-8s [%(name)s:%(lineno)d] %(message)s"
)
_DATE_FORMAT: str = "%Y-%m-%d %H:%M:%S"


def _ensure_log_dir(log_file: str) -> None:
    """Create the log directory if it does not exist."""
    log_dir = os.path.dirname(log_file)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)


def setup_logging(
    level: str = "INFO",
    log_file: Optional[str] = None,
    max_bytes: int = 10 * 1024 * 1024,  # 10 MB
    backup_count: int = 5,
) -> None:
    """
    Configure the root logger with console and optional file handlers.

    This function is idempotent — calling it multiple times has no effect
    after the first successful initialization.

    Args:
        level:        Logging level string (DEBUG, INFO, WARNING, ERROR, CRITICAL).
        log_file:     Optional absolute path to a rotating log file.
        max_bytes:    Maximum size of each log file before rotation (bytes).
        backup_count: Number of backup log files to retain.
    """
    global _INITIALIZED
    if _INITIALIZED:
        return

    numeric_level = getattr(logging, level.upper(), logging.INFO)
    formatter = logging.Formatter(fmt=_LOG_FORMAT, datefmt=_DATE_FORMAT)

    root_logger = logging.getLogger()
    root_logger.setLevel(numeric_level)

    # Console handler — writes to stdout
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(numeric_level)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # Rotating file handler — optional
    if log_file:
        _ensure_log_dir(log_file)
        file_handler = RotatingFileHandler(
            filename=log_file,
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

    # Suppress noisy third-party loggers
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    _INITIALIZED = True


def get_logger(name: str) -> logging.Logger:
    """
    Retrieve a named logger for a specific module.

    Automatically initializes logging with defaults if not already configured.
    Use this function in every module instead of calling logging.getLogger()
    directly, to guarantee consistent formatting.

    Args:
        name: Logger name — typically ``__name__`` of the calling module.

    Returns:
        logging.Logger: A configured logger instance.

    Example:
        >>> from utils.logger import get_logger
        >>> logger = get_logger(__name__)
        >>> logger.info("Module initialized.")
    """
    # Lazy initialization with sensible defaults
    if not _INITIALIZED:
        _try_init_from_settings()

    return logging.getLogger(name)


def _try_init_from_settings() -> None:
    """
    Attempt to initialize logging from application settings.
    Falls back to safe defaults if settings are unavailable.
    """
    try:
        from backend.config.settings import settings
        setup_logging(level=settings.LOG_LEVEL, log_file=settings.LOG_FILE)
    except Exception:
        # Fallback: INFO level, console only
        setup_logging(level="INFO", log_file=None)
