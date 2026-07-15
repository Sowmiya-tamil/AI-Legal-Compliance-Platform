"""
backend/api/v1/auth.py
=======================
Authentication API endpoints: register, login, token refresh, and user profile.
All endpoints are documented for Swagger UI.

Endpoints:
    POST /api/v1/auth/register  — Register a new user
    POST /api/v1/auth/login     — Authenticate and receive JWT tokens
    POST /api/v1/auth/refresh   — Refresh an access token
    GET  /api/v1/auth/me        — Get current user profile
    GET  /api/v1/auth/users     — List all users (Admin only)

Author: Automated Legal Compliance Platform
Day: 1 — Machine Learning Foundation
"""

from fastapi import APIRouter, Depends, Request, status
from sqlalchemy.orm import Session

from backend.authentication.jwt_handler import (
    create_access_token,
    create_refresh_token,
    get_token_expire_seconds,
    hash_password,
    verify_password,
    verify_refresh_token,
)
from backend.authentication.rbac import (
    get_current_user_payload,
    get_user_id_from_payload,
    require_admin,
    require_viewer,
)
from backend.core.exceptions import (
    AuthenticationError,
    DuplicateResourceError,
    ResourceNotFoundError,
    ValidationAppError,
)
from database.crud.crud import (
    create_user,
    get_user_by_email,
    get_user_by_id,
    get_user_by_username,
    list_users,
    log_audit_event,
    update_user_last_login,
)
from database.database import get_db
from database.schemas.schemas import (
    TokenRefreshRequest,
    TokenResponse,
    UserLoginRequest,
    UserRegisterRequest,
    UserResponse,
)
from utils.logger import get_logger
from utils.validators import validate_email, validate_password, validate_username

logger = get_logger(__name__)
router = APIRouter()


# ── POST /register ────────────────────────────────────────────────────────────

@router.post(
    "/register",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new user",
    description="Create a new user account with a specified role. Email and username must be unique.",
)
async def register_user(
    body: UserRegisterRequest,
    request: Request,
    db: Session = Depends(get_db),
) -> UserResponse:
    """
    Register a new user account.

    - Validates username, email, and password strength.
    - Checks for existing username/email conflicts.
    - Hashes the password before storage.
    - Logs the registration event to the audit trail.
    """
    # Validate inputs
    try:
        validate_username(body.username)
        validate_email(body.email)
        validate_password(body.password)
    except ValueError as exc:
        raise ValidationAppError(str(exc))

    # Check for duplicate username
    if get_user_by_username(db, body.username):
        raise DuplicateResourceError(
            f"Username '{body.username}' is already registered."
        )

    # Check for duplicate email
    if get_user_by_email(db, body.email):
        raise DuplicateResourceError(
            f"Email '{body.email}' is already registered."
        )

    # Create user
    hashed_pw = hash_password(body.password)
    user = create_user(
        db=db,
        username=body.username,
        email=body.email,
        hashed_password=hashed_pw,
        full_name=body.full_name,
        role=body.role,
    )

    # Audit log
    log_audit_event(
        db=db,
        action="user.register",
        user_id=user.id,
        resource_type="user",
        resource_id=user.id,
        ip_address=request.client.host if request.client else None,
        user_agent=request.headers.get("user-agent"),
        status="SUCCESS",
    )

    logger.info("New user registered: username=%s role=%s", user.username, user.role)
    return UserResponse.model_validate(user)


# ── POST /login ───────────────────────────────────────────────────────────────

@router.post(
    "/login",
    response_model=TokenResponse,
    status_code=status.HTTP_200_OK,
    summary="User login",
    description="Authenticate with username and password. Returns a JWT access token and refresh token.",
)
async def login(
    body: UserLoginRequest,
    request: Request,
    db: Session = Depends(get_db),
) -> TokenResponse:
    """
    Authenticate a user and issue JWT tokens.

    - Verifies username existence and password hash.
    - Returns an access token (short-lived) and refresh token (long-lived).
    - Updates last_login timestamp.
    - Logs authentication attempt to audit trail.
    """
    user = get_user_by_username(db, body.username)

    if not user or not verify_password(body.password, user.hashed_password):
        log_audit_event(
            db=db,
            action="user.login",
            user_id=user.id if user else None,
            ip_address=request.client.host if request.client else None,
            status="FAILURE",
            details={"reason": "invalid_credentials"},
        )
        raise AuthenticationError("Invalid username or password.")

    if not user.is_active:
        raise AuthenticationError("Account is deactivated. Please contact an administrator.")

    # Issue tokens
    access_token = create_access_token(
        subject=user.username, role=user.role, user_id=user.id
    )
    refresh_token = create_refresh_token(subject=user.username, user_id=user.id)

    # Update last login
    update_user_last_login(db, user.id)

    # Audit log
    log_audit_event(
        db=db,
        action="user.login",
        user_id=user.id,
        resource_type="user",
        resource_id=user.id,
        ip_address=request.client.host if request.client else None,
        user_agent=request.headers.get("user-agent"),
        status="SUCCESS",
    )

    logger.info("User logged in: username=%s role=%s", user.username, user.role)
    return TokenResponse(
        access_token=access_token,
        refresh_token=refresh_token,
        token_type="bearer",
        expires_in=get_token_expire_seconds(),
    )


# ── POST /refresh ─────────────────────────────────────────────────────────────

@router.post(
    "/refresh",
    response_model=TokenResponse,
    status_code=status.HTTP_200_OK,
    summary="Refresh access token",
    description="Exchange a valid refresh token for a new access token.",
)
async def refresh_token(
    body: TokenRefreshRequest,
    db: Session = Depends(get_db),
) -> TokenResponse:
    """
    Exchange a valid refresh token for a new access token.

    Does not require the current access token — only the refresh token.
    """
    payload = verify_refresh_token(body.refresh_token)
    if payload is None:
        raise AuthenticationError("Invalid or expired refresh token.")

    user_id = int(payload.get("uid", 0))
    user = get_user_by_id(db, user_id)
    if not user or not user.is_active:
        raise AuthenticationError("User account not found or deactivated.")

    new_access_token = create_access_token(
        subject=user.username, role=user.role, user_id=user.id
    )
    new_refresh_token = create_refresh_token(subject=user.username, user_id=user.id)

    return TokenResponse(
        access_token=new_access_token,
        refresh_token=new_refresh_token,
        token_type="bearer",
        expires_in=get_token_expire_seconds(),
    )


# ── GET /me ───────────────────────────────────────────────────────────────────

@router.get(
    "/me",
    response_model=UserResponse,
    status_code=status.HTTP_200_OK,
    summary="Get current user profile",
    description="Return the profile of the currently authenticated user.",
)
async def get_current_user(
    payload: dict = Depends(require_viewer),
    db: Session = Depends(get_db),
) -> UserResponse:
    """Return the authenticated user's profile."""
    user_id = get_user_id_from_payload(payload)
    user = get_user_by_id(db, user_id)
    if not user:
        raise ResourceNotFoundError("User", user_id)
    return UserResponse.model_validate(user)


# ── GET /users ────────────────────────────────────────────────────────────────

@router.get(
    "/users",
    response_model=list[UserResponse],
    status_code=status.HTTP_200_OK,
    summary="List all users (Admin only)",
    description="Return a paginated list of all user accounts. Requires ADMIN role.",
)
async def list_all_users(
    skip: int = 0,
    limit: int = 50,
    payload: dict = Depends(require_admin),
    db: Session = Depends(get_db),
) -> list[UserResponse]:
    """Return a paginated list of all users. Requires ADMIN role."""
    users = list_users(db, skip=skip, limit=limit)
    return [UserResponse.model_validate(u) for u in users]
