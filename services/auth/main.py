"""Authentication & RBAC JWT-issuing service for SDP Project #42."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, Literal

import jwt
from fastapi import Depends, FastAPI, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field

from services.auth.security import (
    create_access_token,
    create_refresh_token,
    decode_refresh_token,
    verify_password,
)
from services.auth.store import InMemoryUserStore, UserRecord, should_seed_demo_users
from shared.auth_dep.jwt_guard import Role, TokenPayload, get_current_user
from shared.contracts.mod1_schemas import HealthResponse

user_store = InMemoryUserStore()


def _init_store() -> None:
    if should_seed_demo_users():
        user_store.seed_demo_users()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _init_store()
    yield


app = FastAPI(title="ML Tutor — Auth Service", version="0.2.0", lifespan=lifespan)


class LoginRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    email: str = Field(..., min_length=3, max_length=254)
    password: str = Field(..., min_length=1, max_length=256)


class RefreshRequest(BaseModel):
    refresh_token: str = Field(..., min_length=1)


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


@app.get("/health", response_model=HealthResponse, tags=["health"])
async def health() -> HealthResponse:
    return HealthResponse(service="auth", version="0.2.0")


@app.post("/auth/login", response_model=TokenResponse, tags=["auth"])
async def login(payload: LoginRequest) -> TokenResponse:
    _init_store()
    record = user_store.get_by_email(payload.email)
    if record is None or not record.is_active or not verify_password(payload.password, record.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return _issue_token_pair(record)


@app.post("/auth/refresh", response_model=TokenResponse, tags=["auth"])
async def refresh(payload: RefreshRequest) -> TokenResponse:
    _init_store()
    try:
        claims: dict[str, Any] = decode_refresh_token(payload.refresh_token)
    except jwt.ExpiredSignatureError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Refresh token has expired.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
    except jwt.InvalidTokenError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid refresh token.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    record = user_store.get_by_id(str(claims["sub"]))
    if record is None or not record.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account not found or inactive.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return _issue_token_pair(record)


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
