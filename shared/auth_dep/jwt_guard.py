"""Shared FastAPI JWT verification and RBAC guard.

Validates Bearer JWT tokens (401 on missing, malformed, expired, unsigned, or
invalid tokens) and enforces role-based access control for learner, faculty,
and admin (403 on insufficient permissions).
"""

from __future__ import annotations

import os
from collections.abc import Callable
from enum import Enum
from typing import Any

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

_bearer_scheme = HTTPBearer(auto_error=False)
ALLOWED_JWT_ALGORITHMS = frozenset(
    {"HS256", "HS384", "HS512", "RS256", "RS384", "RS512", "ES256", "ES384"}
)


class Role(str, Enum):
    """Supported platform roles for RBAC."""

    LEARNER = "learner"
    FACULTY = "faculty"
    ADMIN = "admin"


class TokenPayload(BaseModel):
    """Validated JWT claims exposed to route handlers."""

    sub: str = Field(..., min_length=1, description="Subject / user identifier.")
    role: Role
    email: str | None = None
    iss: str | None = None
    aud: str | list[str] | None = None
    exp: int | None = None
    jti: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


def _get_jwt_settings() -> tuple[str, str, str | None, str | None]:
    secret_key = os.getenv("JWT_SECRET_KEY", "").strip()
    algorithm = os.getenv("JWT_ALGORITHM", "HS256").strip()
    issuer = os.getenv("JWT_ISSUER") or None
    audience = os.getenv("JWT_AUDIENCE") or None

    if not secret_key:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="JWT_SECRET_KEY is not configured on the service.",
        )

    if algorithm not in ALLOWED_JWT_ALGORITHMS:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Unsupported JWT_ALGORITHM '{algorithm}'.",
        )

    return secret_key, algorithm, issuer, audience


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
) -> TokenPayload:
    """Validate the Authorization Bearer JWT and return the parsed payload."""
    if credentials is None or credentials.scheme.lower() != "bearer" or not credentials.credentials:
        raise _unauthorized("Missing or invalid Authorization header.")

    secret_key, algorithm, issuer, audience = _get_jwt_settings()

    decode_kwargs: dict[str, Any] = {
        "algorithms": [algorithm],
        "options": {"require": ["exp", "sub"]},
    }
    if issuer:
        decode_kwargs["issuer"] = issuer
    if audience:
        decode_kwargs["audience"] = audience

    try:
        raw_claims: dict[str, Any] = jwt.decode(
            credentials.credentials,
            secret_key,
            **decode_kwargs,
        )
    except jwt.ExpiredSignatureError as exc:
        raise _unauthorized("Token has expired.") from exc
    except jwt.InvalidTokenError as exc:
        raise _unauthorized("Invalid authentication token.") from exc

    sub = raw_claims.get("sub")
    role_value = raw_claims.get("role")
    if not sub or not role_value:
        raise _unauthorized("Token is missing required claims (sub, role).")

    try:
        role = Role(str(role_value).lower())
    except ValueError as exc:
        raise _unauthorized("Token contains an unrecognized role.") from exc

    token_type = raw_claims.get("token_type")
    if token_type is not None and str(token_type).lower() != "access":
        raise _unauthorized("Invalid token type; access token required.")

    known_keys = {"sub", "role", "email", "iss", "aud", "exp", "jti"}
    extra = {k: v for k, v in raw_claims.items() if k not in known_keys}

    return TokenPayload(
        sub=str(sub),
        role=role,
        email=raw_claims.get("email"),
        iss=raw_claims.get("iss"),
        aud=raw_claims.get("aud"),
        exp=raw_claims.get("exp"),
        jti=raw_claims.get("jti"),
        extra=extra,
    )


def require_roles(*allowed_roles: Role) -> Callable[[TokenPayload], TokenPayload]:
    """Dependency factory enforcing that the authenticated user has an allowed role."""
    if not allowed_roles:
        raise ValueError("require_roles() requires at least one Role.")

    allowed_set = set(allowed_roles)

    def _guard(user: TokenPayload = Depends(get_current_user)) -> TokenPayload:
        if user.role not in allowed_set:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Insufficient permissions. Required role(s): {', '.join(r.value for r in allowed_roles)}.",
            )
        return user

    return _guard


require_learner = require_roles(Role.LEARNER, Role.FACULTY, Role.ADMIN)
require_faculty = require_roles(Role.FACULTY, Role.ADMIN)
require_admin = require_roles(Role.ADMIN)
