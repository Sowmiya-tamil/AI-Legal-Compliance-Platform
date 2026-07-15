"""
tests/conftest.py
==================
Pytest configuration and shared fixtures for the entire test suite.

Provides:
  - Project root path setup
  - Temporary file-based SQLite test database
  - FastAPI TestClient
  - Authenticated test user fixtures
  - Pre-trained classifier fixture (module-scoped for speed)

Author: Automated Legal Compliance Platform
Day: 1 — Machine Learning Foundation
"""

import os
import sys
import tempfile
from typing import Generator

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

# ── Project root on sys.path ──────────────────────────────────────────────────
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from database.database import Base, get_db
from tests.fixtures.test_data import (
    ALL_LABELS,
    SAMPLE_DATASET_ROWS,
    TEST_ADMIN_CREDENTIALS,
    TEST_ANALYST_CREDENTIALS,
)


# ── Temporary File-Based Test Database ─────────────────────────────────────────

@pytest.fixture(scope="session")
def test_db_file() -> Generator[str, None, None]:
    """Create a temporary file for the SQLite database."""
    fd, path = tempfile.mkstemp(suffix=".db", prefix="compliance_test_")
    os.close(fd)
    yield path
    try:
        os.remove(path)
    except OSError:
        pass


@pytest.fixture(scope="session")
def test_engine(test_db_file: str):
    """Session-scoped SQLAlchemy engine."""
    engine = create_engine(
        f"sqlite:///{test_db_file}",
        connect_args={"check_same_thread": False},
    )
    yield engine


@pytest.fixture(scope="function")
def db_session(test_engine) -> Generator[Session, None, None]:
    """
    Function-scoped database session.
    Recreates tables for every test to guarantee clean, isolated state.
    """
    Base.metadata.drop_all(bind=test_engine)
    Base.metadata.create_all(bind=test_engine)

    TestSessionLocal = sessionmaker(bind=test_engine, autocommit=False, autoflush=False)
    session = TestSessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


# ── FastAPI Test Client ───────────────────────────────────────────────────────

@pytest.fixture(scope="function")
def test_client(db_session: Session) -> Generator[TestClient, None, None]:
    """
    Function-scoped FastAPI TestClient.
    Shares the function-scoped db_session for consistent transactional access.
    """
    from backend.core.app import app

    def _override_get_db():
        yield db_session

    app.dependency_overrides[get_db] = _override_get_db

    with TestClient(app) as client:
        yield client

    app.dependency_overrides.clear()


# ── Auth Fixtures ─────────────────────────────────────────────────────────────

@pytest.fixture(scope="function")
def admin_token(test_client: TestClient) -> str:
    """Register a test admin and return a valid access token for this test."""
    test_client.post("/api/v1/auth/register", json={
        "username": TEST_ADMIN_CREDENTIALS["username"],
        "email": TEST_ADMIN_CREDENTIALS["email"],
        "password": TEST_ADMIN_CREDENTIALS["password"],
        "role": TEST_ADMIN_CREDENTIALS["role"],
    })
    resp = test_client.post("/api/v1/auth/login", json={
        "username": TEST_ADMIN_CREDENTIALS["username"],
        "password": TEST_ADMIN_CREDENTIALS["password"],
    })
    return resp.json().get("access_token", "")


@pytest.fixture(scope="function")
def analyst_token(test_client: TestClient) -> str:
    """Register a test analyst and return a valid access token for this test."""
    test_client.post("/api/v1/auth/register", json={
        "username": TEST_ANALYST_CREDENTIALS["username"],
        "email": TEST_ANALYST_CREDENTIALS["email"],
        "password": TEST_ANALYST_CREDENTIALS["password"],
        "role": TEST_ANALYST_CREDENTIALS["role"],
    })
    resp = test_client.post("/api/v1/auth/login", json={
        "username": TEST_ANALYST_CREDENTIALS["username"],
        "password": TEST_ANALYST_CREDENTIALS["password"],
    })
    return resp.json().get("access_token", "")


@pytest.fixture(scope="function")
def admin_headers(admin_token: str) -> dict:
    """Return Authorization headers for the test admin user."""
    return {"Authorization": f"Bearer {admin_token}"}


@pytest.fixture(scope="function")
def analyst_headers(analyst_token: str) -> dict:
    """Return Authorization headers for the test analyst user."""
    return {"Authorization": f"Bearer {analyst_token}"}


# ── ML Pipeline Fixtures ──────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def small_pii_df() -> pd.DataFrame:
    """
    Session-scoped small PII DataFrame (11 classes × 10 samples = 110 rows).
    Appends indexes to make texts unique and prevent deduplication drops.
    """
    rows = []
    for i in range(10):
        for row in SAMPLE_DATASET_ROWS:
            new_row = row.copy()
            new_row["text"] = f"{row['text']} [sample {i}]"
            rows.append(new_row)
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def trained_preprocessor(small_pii_df: pd.DataFrame):
    """Session-scoped fitted TextPreprocessor."""
    from machine_learning.preprocessing.text_preprocessor import TextPreprocessor
    preprocessor = TextPreprocessor(test_size=0.2, random_state=42)
    preprocessor.fit_transform(small_pii_df)
    return preprocessor


@pytest.fixture(scope="session")
def trained_classifier(small_pii_df: pd.DataFrame):
    """
    Session-scoped trained PIIClassifier with all 3 models.
    Uses a small vocabulary for speed; suitable for all unit tests.
    """
    from machine_learning.preprocessing.text_preprocessor import TextPreprocessor
    from machine_learning.classifiers.pii_classifier import PIIClassifier

    with tempfile.TemporaryDirectory() as tmpdir:
        preprocessor = TextPreprocessor(test_size=0.2, random_state=42)
        X_train, X_test, _, _, y_enc_train, y_enc_test = preprocessor.fit_transform(small_pii_df)
        label_classes = preprocessor.get_label_classes()

        clf = PIIClassifier(max_features=500, random_state=42, models_dir=tmpdir)
        clf.train_all(X_train, y_enc_train, label_classes)

        yield {
            "classifier": clf,
            "preprocessor": preprocessor,
            "X_test": X_test,
            "y_enc_test": y_enc_test,
            "label_classes": label_classes,
        }
