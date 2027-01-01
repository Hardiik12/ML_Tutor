"""Authentication & RBAC JWT-issuing service for SDP Project #42."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, Literal

import jwt
from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from services.auth.security import (
    create_access_token,
    create_refresh_token,
    decode_refresh_token,
    verify_dummy_password,
    verify_password,
)
from services.auth.progress import (
    InMemoryProgressStore,
    LearnerProgressSummary,
    ProgressEvent,
    ProgressEventCreate,
)
from services.auth.store import (
    InMemoryUserStore,
    RefreshTokenRevocationStore,
    UserRecord,
    should_seed_demo_users,
)
from shared.auth_dep.jwt_guard import Role, TokenPayload, get_current_user, require_faculty, require_learner
from shared.contracts.mod1_schemas import HealthResponse

user_store = InMemoryUserStore()
revocation_store = RefreshTokenRevocationStore()
progress_store = InMemoryProgressStore()


def _init_store() -> None:
    if should_seed_demo_users():
        user_store.seed_demo_users()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _init_store()
    yield


app = FastAPI(title="ML Tutor — Auth Service", version="0.3.0", lifespan=lifespan)


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": "http_error", "detail": exc.detail},
        headers=getattr(exc, "headers", None),
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={
            "error": "validation_error",
            "detail": "Request payload failed validation.",
            "errors": jsonable_encoder(exc.errors()),
        },
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request: Request, _exc: Exception) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"error": "internal_error", "detail": "An unexpected authentication error occurred."},
    )


class LoginRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    email: str = Field(..., min_length=3, max_length=254)
    password: str = Field(..., min_length=1, max_length=256)


class RefreshRequest(BaseModel):
    refresh_token: str = Field(..., min_length=1)


class LogoutResponse(BaseModel):
    status: Literal["revoked"] = "revoked"


class UserPublic(BaseModel):
    user_id: str
    email: str
    full_name: str
    role: Role


class TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int
    refresh_expires_in: int
    user: UserPublic


def _to_public_user(record: UserRecord) -> UserPublic:
    return UserPublic(
        user_id=record.user_id,
        email=record.email,
        full_name=record.full_name,
        role=record.role,
    )


def _issue_token_pair(record: UserRecord) -> TokenResponse:
    access_token, access_ttl = create_access_token(
        sub=record.user_id,
        role=record.role,
        email=record.email,
    )
    refresh_token, refresh_ttl = create_refresh_token(
        sub=record.user_id,
        role=record.role,
        email=record.email,
    )
    return TokenResponse(
        access_token=access_token,
        refresh_token=refresh_token,
        expires_in=access_ttl,
        refresh_expires_in=refresh_ttl,
        user=_to_public_user(record),
    )


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


@app.get("/health", response_model=HealthResponse, tags=["health"])
async def health() -> HealthResponse:
    return HealthResponse(service="auth", version="0.3.0")


@app.post("/auth/login", response_model=TokenResponse, tags=["auth"])
async def login(payload: LoginRequest) -> TokenResponse:
    _init_store()
    record = user_store.get_by_email(payload.email)
    if record is None:
        # Uniform Argon2 cost prevents email-enumeration timing leaks.
        verify_dummy_password(payload.password)
        raise _unauthorized("Invalid email or password.")
    if not record.is_active or not verify_password(payload.password, record.password_hash):
        raise _unauthorized("Invalid email or password.")
    return _issue_token_pair(record)


@app.post("/auth/refresh", response_model=TokenResponse, tags=["auth"])
async def refresh(payload: RefreshRequest) -> TokenResponse:
    _init_store()
    try:
        claims: dict[str, Any] = decode_refresh_token(payload.refresh_token)
    except jwt.ExpiredSignatureError as exc:
        raise _unauthorized("Refresh token has expired.") from exc
    except jwt.InvalidTokenError as exc:
        raise _unauthorized("Invalid refresh token.") from exc

    jti = claims.get("jti")
    exp = claims.get("exp")
    if jti and exp is not None:
        if not revocation_store.consume(str(jti), int(exp)):
            raise _unauthorized("Refresh token has been revoked.")

    record = user_store.get_by_id(str(claims["sub"]))
    if record is None or not record.is_active:
        raise _unauthorized("User account not found or inactive.")

    return _issue_token_pair(record)


@app.post("/auth/logout", response_model=LogoutResponse, tags=["auth"])
async def logout(payload: RefreshRequest) -> LogoutResponse:
    try:
        claims: dict[str, Any] = decode_refresh_token(payload.refresh_token)
    except jwt.ExpiredSignatureError as exc:
        raise _unauthorized("Refresh token has expired.") from exc
    except jwt.InvalidTokenError as exc:
        raise _unauthorized("Invalid refresh token.") from exc

    jti = claims.get("jti")
    exp = claims.get("exp")
    if jti and exp is not None:
        revocation_store.revoke(str(jti), int(exp))
    return LogoutResponse()


@app.get("/auth/me", response_model=UserPublic, tags=["auth"])
async def me(user: TokenPayload = Depends(get_current_user)) -> UserPublic:
    _init_store()
    record = user_store.get_by_id(user.sub)
    if record is not None:
        return _to_public_user(record)
    return UserPublic(
        user_id=user.sub,
        email=user.email or "",
        full_name=user.sub,
        role=user.role,
    )


@app.get("/progress/me", response_model=LearnerProgressSummary, tags=["progress"])
async def get_my_progress(user: TokenPayload = Depends(require_learner)) -> LearnerProgressSummary:
    return progress_store.get_summary(user.sub)


@app.post("/progress/events", response_model=ProgressEvent, status_code=status.HTTP_201_CREATED, tags=["progress"])
async def record_progress_event(
    payload: ProgressEventCreate,
    user: TokenPayload = Depends(require_learner),
) -> ProgressEvent:
    return progress_store.record(user.sub, payload)


@app.get("/progress/learners/{user_id}", response_model=LearnerProgressSummary, tags=["progress"])
async def get_learner_progress(
    user_id: str,
    _reviewer: TokenPayload = Depends(require_faculty),
) -> LearnerProgressSummary:
    return progress_store.get_summary(user_id)
