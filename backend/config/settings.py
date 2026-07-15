"""
backend/config/settings.py
===========================
Centralized application configuration using Pydantic Settings.
Reads from environment variables and .env file.
Supports migration from SQLite to PostgreSQL without code changes.

Author: Automated Legal Compliance Platform
Day: 1 — Machine Learning Foundation
"""

import os
from functools import lru_cache
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Application settings loaded from environment variables and .env file.

    All configuration is typed and validated by Pydantic.
    Defaults are production-safe unless overridden.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    # ── Application ───────────────────────────────────────────
    APP_NAME: str = "Automated Legal Compliance Platform"
    APP_VERSION: str = "1.0.0"
    APP_DESCRIPTION: str = (
        "AI-powered legal compliance platform for GDPR & CCPA data privacy regulations."
    )
    DEBUG: bool = False

    # ── Server ────────────────────────────────────────────────
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    ALLOWED_ORIGINS: List[str] = ["http://localhost:8501", "http://127.0.0.1:8501"]

    # ── Database ─────────────────────────────────────────────
    # SQLite default — swap to postgresql+psycopg2://... for PostgreSQL
    DATABASE_URL: str = "sqlite:///./database/compliance.db"
    DATABASE_ECHO: bool = False  # Set True for SQL query logging

    # ── Security / JWT ───────────────────────────────────────
    SECRET_KEY: str = "change-this-secret-key-to-a-strong-random-value-in-production"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    REFRESH_TOKEN_EXPIRE_DAYS: int = 7

    # ── Machine Learning ─────────────────────────────────────
    TFIDF_MAX_FEATURES: int = 10000
    TFIDF_NGRAM_RANGE_MIN: int = 1
    TFIDF_NGRAM_RANGE_MAX: int = 2
    TEST_SIZE: float = 0.2
    RANDOM_STATE: int = 42
    CV_FOLDS: int = 5

    # ── Paths (computed from project root) ───────────────────
    BASE_DIR: str = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..")
    )

    @property
    def MODELS_DIR(self) -> str:
        """Absolute path to the saved models directory."""
        return os.path.join(self.BASE_DIR, "models")

    @property
    def DATASETS_DIR(self) -> str:
        """Absolute path to the datasets directory."""
        return os.path.join(self.BASE_DIR, "datasets")

    @property
    def LOGS_DIR(self) -> str:
        """Absolute path to the logs directory."""
        return os.path.join(self.BASE_DIR, "logs")

    @property
    def REPORTS_DIR(self) -> str:
        """Absolute path to the compliance reports directory."""
        return os.path.join(self.BASE_DIR, "reports")

    @property
    def EXPORTS_DIR(self) -> str:
        """Absolute path to the exports directory."""
        return os.path.join(self.BASE_DIR, "exports")

    @property
    def DATASET_PATH(self) -> str:
        """Full path to the primary PII dataset CSV file."""
        return os.path.join(self.DATASETS_DIR, "pii_dataset.csv")

    @property
    def VECTORIZER_PATH(self) -> str:
        """Full path to the saved TF-IDF vectorizer."""
        return os.path.join(self.MODELS_DIR, "tfidf_vectorizer.pkl")

    @property
    def BEST_MODEL_PATH(self) -> str:
        """Full path to the best-performing saved model."""
        return os.path.join(self.MODELS_DIR, "best_pii_classifier.pkl")

    @property
    def LOG_FILE(self) -> str:
        """Full path to the application log file."""
        return os.path.join(self.LOGS_DIR, "app.log")

    # ── Logging ──────────────────────────────────────────────
    LOG_LEVEL: str = "INFO"

    # ── PII Labels ───────────────────────────────────────────
    PII_LABELS: List[str] = [
        "EMAIL",
        "PHONE",
        "AADHAAR",
        "PAN",
        "PASSPORT",
        "CREDIT_CARD",
        "ADDRESS",
        "PERSON_NAME",
        "ORGANIZATION",
        "DOB",
        "NON_SENSITIVE",
    ]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Return the cached application settings singleton.

    Using lru_cache ensures Settings is instantiated only once,
    preventing repeated .env file reads.

    Returns:
        Settings: The validated application configuration object.
    """
    return Settings()


# Module-level singleton for convenience imports
settings: Settings = get_settings()
