"""
backend/core/app.py
====================
FastAPI application factory.
Creates and configures the complete FastAPI application with all routers,
middleware, exception handlers, and startup/shutdown lifecycle events.

Author: Automated Legal Compliance Platform
Day: 1 — Machine Learning Foundation
"""

from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from backend.core.exceptions import register_exception_handlers
from backend.core.middleware import register_middleware
from utils.helpers import utc_now_str
from utils.logger import get_logger, setup_logging

logger = get_logger(__name__)


# ── Lifespan Context Manager ──────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    FastAPI lifespan context manager for startup and shutdown events.

    Startup:
        - Initialize logging
        - Initialize database tables
        - Check DB connectivity
        - Verify ML models are available (non-blocking)

    Shutdown:
        - Log graceful shutdown
    """
    # ── Startup ──────────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("  Automated Legal Compliance Platform — Starting Up")
    logger.info("=" * 60)

    # Initialize database
    try:
        from database.database import init_db, check_db_connection
        init_db()
        if check_db_connection():
            logger.info("✓ Database connection verified.")
        else:
            logger.warning("⚠ Database connection check failed.")
    except Exception as exc:
        logger.error("✗ Database initialization error: %s", exc)

    # Create default admin user if no users exist
    try:
        _create_default_admin()
    except Exception as exc:
        logger.warning("Could not create default admin: %s", exc)

    logger.info("✓ Application startup complete.")
    logger.info("=" * 60)

    yield  # Application is running

    # ── Shutdown ─────────────────────────────────────────────────────────
    logger.info("Automated Legal Compliance Platform — Shutting down gracefully.")


def _create_default_admin() -> None:
    """
    Create a default admin account on first run if no users exist.
    Credentials: admin / Admin@1234 — change immediately in production.
    """
    from database.database import get_db_context
    from database.crud.crud import get_user_by_username, create_user
    from backend.authentication.jwt_handler import hash_password

    with get_db_context() as db:
        existing = get_user_by_username(db, "admin")
        if existing is None:
            create_user(
                db=db,
                username="admin",
                email="admin@compliance-platform.com",
                hashed_password=hash_password("Admin@1234"),
                full_name="System Administrator",
                role="ADMIN",
            )
            logger.info("✓ Default admin account created (username=admin).")


# ── Application Factory ───────────────────────────────────────────────────────

def create_application() -> FastAPI:
    """
    Create and fully configure the FastAPI application.

    Returns:
        FastAPI: The production-ready application instance.
    """
    # Load settings
    try:
        from backend.config.settings import settings
        app_name = settings.APP_NAME
        app_version = settings.APP_VERSION
        app_description = settings.APP_DESCRIPTION
        debug = settings.DEBUG
        setup_logging(level=settings.LOG_LEVEL, log_file=settings.LOG_FILE)
    except Exception:
        app_name = "Automated Legal Compliance Platform"
        app_version = "1.0.0"
        app_description = "AI-powered legal compliance for GDPR & CCPA."
        debug = False
        setup_logging()

    app = FastAPI(
        title=app_name,
        version=app_version,
        description=app_description,
        debug=debug,
        docs_url="/api/docs",
        redoc_url="/api/redoc",
        openapi_url="/api/openapi.json",
        lifespan=lifespan,
        contact={
            "name": "Compliance Platform Team",
            "email": "admin@compliance-platform.com",
        },
        license_info={
            "name": "University Research License",
        },
    )

    # Register middleware
    register_middleware(app)

    # Register exception handlers
    register_exception_handlers(app)

    # Register API routers
    _register_routers(app)

    logger.info("FastAPI application factory complete: %s v%s", app_name, app_version)
    return app


def _register_routers(app: FastAPI) -> None:
    """
    Include all API version routers.
    New routers are added here as the project grows across days.

    Args:
        app: The FastAPI application instance.
    """
    from backend.api.v1.auth import router as auth_router
    from backend.api.v1.scan import router as scan_router
    from backend.api.v1.models_router import router as models_router
    from backend.api.v1.deep_learning_router import router as dl_router

    API_V1_PREFIX = "/api/v1"

    app.include_router(auth_router, prefix=f"{API_V1_PREFIX}/auth", tags=["Authentication"])
    app.include_router(scan_router, prefix=f"{API_V1_PREFIX}/scan", tags=["PII Scanning"])
    app.include_router(models_router, prefix=f"{API_V1_PREFIX}/models", tags=["Model Management"])
    app.include_router(dl_router, prefix=f"{API_V1_PREFIX}/dl", tags=["Deep Learning"])

    # Root health check
    @app.get("/", include_in_schema=False)
    async def root() -> JSONResponse:
        return JSONResponse(
            content={
                "name": "Automated Legal Compliance Platform",
                "version": "1.0.0",
                "status": "running",
                "docs": "/api/docs",
                "timestamp": utc_now_str(),
            }
        )

    @app.get("/api/v1/health", tags=["Health"])
    async def health_check() -> JSONResponse:
        """
        API health check endpoint.
        Returns system status, version, and database connectivity.
        """
        from database.database import check_db_connection
        db_status = "connected" if check_db_connection() else "disconnected"

        return JSONResponse(
            content={
                "status": "healthy",
                "version": "1.0.0",
                "database": db_status,
                "timestamp": utc_now_str(),
            }
        )

    logger.info(
        "Routers registered: auth, scan, models, dl at prefix=%s", API_V1_PREFIX
    )


# ── Application Singleton ─────────────────────────────────────────────────────

app: FastAPI = create_application()
