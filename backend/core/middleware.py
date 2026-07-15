"""
backend/core/middleware.py
===========================
FastAPI middleware stack:
  - Request/Response logging with correlation IDs
  - CORS configuration
  - Process time header injection

Author: Automated Legal Compliance Platform
Day: 1 — Machine Learning Foundation
"""

import time
from typing import Callable

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware

from utils.helpers import generate_request_id
from utils.logger import get_logger

logger = get_logger(__name__)


# ── Request Logging Middleware ────────────────────────────────────────────────

async def request_logging_middleware(request: Request, call_next: Callable) -> Response:
    """
    Log every incoming request and outgoing response with timing.

    Attaches a unique X-Request-ID header for distributed tracing.
    Logs the HTTP method, path, status code, and processing time.

    Args:
        request:   The incoming FastAPI Request object.
        call_next: The next middleware or route handler.

    Returns:
        Response: The HTTP response with additional headers.
    """
    request_id = generate_request_id()
    start_time = time.perf_counter()

    # Attach request ID to state for use in route handlers
    request.state.request_id = request_id

    logger.info(
        "=> %s %s [%s] client=%s",
        request.method,
        request.url.path,
        request_id[:8],
        request.client.host if request.client else "unknown",
    )

    try:
        response = await call_next(request)
    except Exception as exc:
        logger.error(
            "ERR %s %s [%s] UNHANDLED: %s",
            request.method, request.url.path, request_id[:8], exc
        )
        raise

    process_time_ms = (time.perf_counter() - start_time) * 1000

    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-Ms"] = f"{process_time_ms:.2f}"

    logger.info(
        "<= %s %s [%s] status=%d time=%.2fms",
        request.method,
        request.url.path,
        request_id[:8],
        response.status_code,
        process_time_ms,
    )

    return response


# ── Middleware Registration ───────────────────────────────────────────────────

def register_middleware(app: FastAPI) -> None:
    """
    Register all middleware with the FastAPI application.

    The order matters: middleware added last is executed first on requests
    (LIFO for request processing, FIFO for response processing).

    Args:
        app: The FastAPI application instance.
    """
    # CORS — must be registered before logging middleware
    try:
        from backend.config.settings import settings
        allowed_origins = settings.ALLOWED_ORIGINS
    except Exception:
        allowed_origins = ["http://localhost:8501", "http://127.0.0.1:8501"]

    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID", "X-Process-Time-Ms"],
    )

    # Request/Response logging
    app.middleware("http")(request_logging_middleware)

    logger.info("Middleware stack registered: CORS + RequestLogging.")
