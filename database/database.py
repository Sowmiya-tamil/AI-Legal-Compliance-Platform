"""
database/database.py
====================
SQLAlchemy engine, session factory, and declarative base.
Designed for SQLite (Day 1) with zero-code migration to PostgreSQL:
  - Change DATABASE_URL in .env to a PostgreSQL connection string.
  - Run alembic upgrade head.

Author: Automated Legal Compliance Platform
Day: 1 — Machine Learning Foundation
"""

import os
from contextlib import contextmanager
from typing import Generator

from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from utils.logger import get_logger

logger = get_logger(__name__)


# ── Declarative Base ──────────────────────────────────────────────────────────

class Base(DeclarativeBase):
    """
    SQLAlchemy declarative base for all ORM models.

    All database models must inherit from this class to be discovered
    by Alembic for migrations.
    """
    pass


# ── Engine Factory ────────────────────────────────────────────────────────────

def _build_engine(database_url: str, echo: bool = False) -> Engine:
    """
    Build and configure the SQLAlchemy engine.

    For SQLite: enables WAL mode and foreign key enforcement.
    For PostgreSQL: uses connection pooling with sensible defaults.

    Args:
        database_url: SQLAlchemy connection string.
        echo:         If True, log all SQL statements (development only).

    Returns:
        Engine: Configured SQLAlchemy engine.
    """
    is_sqlite = database_url.startswith("sqlite")

    connect_args = {"check_same_thread": False} if is_sqlite else {}

    engine = create_engine(
        database_url,
        echo=echo,
        connect_args=connect_args,
        # PostgreSQL pool settings (ignored for SQLite)
        pool_pre_ping=True,
        pool_recycle=3600,
    )

    # SQLite-specific pragmas for correctness and performance
    if is_sqlite:
        @event.listens_for(engine, "connect")
        def _set_sqlite_pragmas(dbapi_conn, _connection_record) -> None:
            cursor = dbapi_conn.cursor()
            cursor.execute("PRAGMA foreign_keys = ON;")
            cursor.execute("PRAGMA journal_mode = WAL;")
            cursor.execute("PRAGMA synchronous = NORMAL;")
            cursor.close()

    logger.info("Database engine created: %s", database_url.split("?")[0])
    return engine


# ── Module-level Engine and Session Factory ───────────────────────────────────

def _get_database_url() -> str:
    """Retrieve the database URL from settings, falling back to a safe default."""
    try:
        from backend.config.settings import settings
        return settings.DATABASE_URL
    except Exception:
        return os.getenv(
            "DATABASE_URL", "sqlite:///./database/compliance.db"
        )


def _get_echo_setting() -> bool:
    """Retrieve SQL echo setting from configuration."""
    try:
        from backend.config.settings import settings
        return settings.DATABASE_ECHO
    except Exception:
        return False


_DATABASE_URL: str = _get_database_url()
_ECHO: bool = _get_echo_setting()

engine: Engine = _build_engine(_DATABASE_URL, echo=_ECHO)

SessionLocal: sessionmaker = sessionmaker(
    bind=engine,
    autocommit=False,
    autoflush=False,
    expire_on_commit=False,
)


# ── Session Dependency (FastAPI) ──────────────────────────────────────────────

def get_db() -> Generator[Session, None, None]:
    """
    FastAPI dependency that provides a database session per request.

    Automatically commits on success and rolls back on exception.
    Ensures the session is always closed after the request.

    Yields:
        Session: An active SQLAlchemy session.

    Example (in a FastAPI route):
        >>> @router.get("/items")
        >>> def list_items(db: Session = Depends(get_db)):
        >>>     return db.query(Item).all()
    """
    db: Session = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


# ── Context Manager (non-FastAPI usage) ───────────────────────────────────────

@contextmanager
def get_db_context() -> Generator[Session, None, None]:
    """
    Context manager for database sessions outside of FastAPI request scope.

    Used in background tasks, ML pipelines, CLI scripts, and services.

    Yields:
        Session: An active SQLAlchemy session.

    Example:
        >>> with get_db_context() as db:
        ...     user = db.query(User).filter(User.id == 1).first()
    """
    db: Session = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


# ── Database Initialization ───────────────────────────────────────────────────

def init_db() -> None:
    """
    Create all database tables defined by ORM models.

    Imports all model modules to ensure they are registered with
    the Base metadata before table creation.
    Called once at application startup.
    """
    # Import models so their table definitions are registered
    from database.models import models  # noqa: F401

    os.makedirs(os.path.dirname("./database/compliance.db"), exist_ok=True)
    Base.metadata.create_all(bind=engine)
    logger.info("Database tables initialized successfully.")


def check_db_connection() -> bool:
    """
    Perform a lightweight health check on the database connection.

    Returns:
        bool: True if the connection is healthy, False otherwise.
    """
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        logger.debug("Database health check: OK")
        return True
    except Exception as exc:
        logger.error("Database health check failed: %s", exc)
        return False
