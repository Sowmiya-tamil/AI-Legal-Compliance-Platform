"""
tests/integration/test_api.py
==============================
Integration tests for the FastAPI REST API endpoints.

Tests cover:
  - Auth: register, login, token refresh, /me endpoint
  - Scan: text scanning, file scanning, result retrieval
  - Models: pipeline status endpoint
  - Health: root and /health endpoints
  - RBAC: role-based access control enforcement

Run with: pytest tests/integration/test_api.py -v

Author: Automated Legal Compliance Platform
Day: 1 — Machine Learning Foundation
"""

import io
import os
import sys

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from tests.fixtures.test_data import TEST_ADMIN_CREDENTIALS, TEST_ANALYST_CREDENTIALS


# ── Health Endpoints ──────────────────────────────────────────────────────────

class TestHealthEndpoints:

    def test_root_returns_200(self, test_client: TestClient) -> None:
        """GET / should return 200 with status=running."""
        resp = test_client.get("/")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "running"

    def test_health_check_returns_200(self, test_client: TestClient) -> None:
        """GET /api/v1/health should return 200 with status=healthy."""
        resp = test_client.get("/api/v1/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "healthy"
        assert "database" in data
        assert "version" in data


# ── Authentication Endpoints ──────────────────────────────────────────────────

class TestAuthEndpoints:

    def test_register_new_user(self, test_client: TestClient) -> None:
        """POST /register should return 201 with user data."""
        resp = test_client.post("/api/v1/auth/register", json={
            "username": "integration_user1",
            "email": "integration1@test.com",
            "password": "IntegTest1",
            "role": "ANALYST",
        })
        assert resp.status_code == 201
        data = resp.json()
        assert data["username"] == "integration_user1"
        assert data["role"] == "ANALYST"
        assert "hashed_password" not in data

    def test_register_duplicate_username_fails(self, test_client: TestClient) -> None:
        """Registering the same username twice should return 409."""
        payload = {
            "username": "dup_user_api",
            "email": "duptest@test.com",
            "password": "DupTest123",
            "role": "VIEWER",
        }
        test_client.post("/api/v1/auth/register", json=payload)
        resp = test_client.post("/api/v1/auth/register", json=payload)
        assert resp.status_code == 409

    def test_login_valid_credentials(self, test_client: TestClient) -> None:
        """POST /login with valid credentials should return JWT tokens."""
        # First register
        test_client.post("/api/v1/auth/register", json={
            "username": "login_test_user",
            "email": "logintest@test.com",
            "password": "LoginTest1",
            "role": "VIEWER",
        })
        # Then login
        resp = test_client.post("/api/v1/auth/login", json={
            "username": "login_test_user",
            "password": "LoginTest1",
        })
        assert resp.status_code == 200
        data = resp.json()
        assert "access_token" in data
        assert "refresh_token" in data
        assert data["token_type"] == "bearer"
        assert data["expires_in"] > 0

    def test_login_invalid_password_fails(self, test_client: TestClient) -> None:
        """POST /login with wrong password should return 401."""
        resp = test_client.post("/api/v1/auth/login", json={
            "username": "admin",
            "password": "WrongPassword999",
        })
        assert resp.status_code == 401

    def test_get_me_authenticated(
        self, test_client: TestClient, analyst_headers: dict
    ) -> None:
        """GET /me with valid token should return the current user's profile."""
        resp = test_client.get("/api/v1/auth/me", headers=analyst_headers)
        assert resp.status_code == 200
        data = resp.json()
        assert "username" in data
        assert "role" in data

    def test_get_me_unauthenticated_fails(self, test_client: TestClient) -> None:
        """GET /me without token should return 401."""
        resp = test_client.get("/api/v1/auth/me")
        assert resp.status_code == 401

    def test_list_users_admin_only(
        self, test_client: TestClient, admin_headers: dict, analyst_headers: dict
    ) -> None:
        """GET /users should succeed for ADMIN, fail for ANALYST."""
        admin_resp = test_client.get("/api/v1/auth/users", headers=admin_headers)
        assert admin_resp.status_code == 200
        assert isinstance(admin_resp.json(), list)

        analyst_resp = test_client.get("/api/v1/auth/users", headers=analyst_headers)
        assert analyst_resp.status_code == 403

    def test_token_refresh(self, test_client: TestClient) -> None:
        """POST /refresh with valid refresh token should return new tokens."""
        test_client.post("/api/v1/auth/register", json={
            "username": "refresh_test_user",
            "email": "refreshtest@test.com",
            "password": "RefreshTest1",
            "role": "VIEWER",
        })
        login_resp = test_client.post("/api/v1/auth/login", json={
            "username": "refresh_test_user",
            "password": "RefreshTest1",
        })
        refresh_token = login_resp.json()["refresh_token"]

        resp = test_client.post(
            "/api/v1/auth/refresh", json={"refresh_token": refresh_token}
        )
        assert resp.status_code == 200
        assert "access_token" in resp.json()


# ── Scan Endpoints ────────────────────────────────────────────────────────────

class TestScanEndpoints:

    def test_scan_text_requires_auth(self, test_client: TestClient) -> None:
        """POST /scan/text without token should return 401."""
        resp = test_client.post(
            "/api/v1/scan/text",
            json={"text": "Please contact john@example.com for help."}
        )
        assert resp.status_code == 401

    def test_scan_text_returns_result(
        self, test_client: TestClient, analyst_headers: dict
    ) -> None:
        """POST /scan/text with valid input should return scan result."""
        resp = test_client.post(
            "/api/v1/scan/text",
            json={"text": "Send the invoice to john.doe@gmail.com or call +91-9876543210."},
            headers=analyst_headers,
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "total_entities_detected" in data
        assert "risk_score" in data
        assert "risk_level" in data
        assert "entities" in data
        assert isinstance(data["entities"], list)

    def test_scan_text_short_input_rejected(
        self, test_client: TestClient, analyst_headers: dict
    ) -> None:
        """Text shorter than 10 characters should return 422 validation error."""
        resp = test_client.post(
            "/api/v1/scan/text",
            json={"text": "short"},
            headers=analyst_headers,
        )
        assert resp.status_code in (400, 422)

    def test_scan_text_detects_email(
        self, test_client: TestClient, analyst_headers: dict
    ) -> None:
        """Scan of text with email should detect EMAIL category."""
        resp = test_client.post(
            "/api/v1/scan/text",
            json={"text": "Please reach out to admin@compliance-platform.local for assistance."},
            headers=analyst_headers,
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "EMAIL" in data.get("pii_categories_found", {})

    def test_scan_file_upload(
        self, test_client: TestClient, analyst_headers: dict
    ) -> None:
        """POST /scan/file with .txt content should return a valid scan result."""
        content = b"Call us at +91-9876543210 or email support@example.com."
        resp = test_client.post(
            "/api/v1/scan/file",
            files={"file": ("test_doc.txt", io.BytesIO(content), "text/plain")},
            headers=analyst_headers,
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "total_entities_detected" in data

    def test_list_scan_results(
        self, test_client: TestClient, analyst_headers: dict
    ) -> None:
        """GET /scan/results should return a list of scan results."""
        resp = test_client.get("/api/v1/scan/results", headers=analyst_headers)
        assert resp.status_code == 200
        data = resp.json()
        assert "items" in data
        assert isinstance(data["items"], list)


# ── Model Management Endpoints ────────────────────────────────────────────────

class TestModelEndpoints:

    def test_pipeline_status_accessible_to_viewer(
        self, test_client: TestClient, analyst_headers: dict
    ) -> None:
        """GET /models/status should be accessible to ANALYST and VIEWER roles."""
        resp = test_client.get("/api/v1/models/status", headers=analyst_headers)
        assert resp.status_code == 200
        data = resp.json()
        assert "is_ready" in data
        assert "message" in data

    def test_train_models_requires_admin(
        self, test_client: TestClient, analyst_headers: dict
    ) -> None:
        """POST /models/train should require ADMIN role."""
        resp = test_client.post(
            "/api/v1/models/train",
            json={"force_retrain": False},
            headers=analyst_headers,
        )
        assert resp.status_code == 403

    def test_list_models_returns_list(
        self, test_client: TestClient, analyst_headers: dict
    ) -> None:
        """GET /models/ should return model registry (may be empty initially)."""
        resp = test_client.get("/api/v1/models/", headers=analyst_headers)
        assert resp.status_code == 200
        data = resp.json()
        assert "models" in data
        assert isinstance(data["models"], list)

    def test_compare_models_endpoint(
        self, test_client: TestClient, analyst_headers: dict
    ) -> None:
        """GET /models/compare should return a comparison response."""
        resp = test_client.get("/api/v1/models/compare", headers=analyst_headers)
        assert resp.status_code == 200
        data = resp.json()
        assert "comparison" in data
