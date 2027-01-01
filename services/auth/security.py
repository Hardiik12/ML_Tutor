"""Password hashing (Argon2id) and JWT token helpers for services/auth."""

from __future__ import annotations

import os
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

from shared.auth_dep.jwt_guard import Role

_password_hasher = PasswordHasher()


def hash_password(plain_password: str) -> str:
    """Hash a plaintext password using Argon2id."""
    return _password_hasher.hash(plain_password)


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a plaintext password against an Argon2id hash."""
    try:
        return _password_hasher.verify(password_hash, plain_password)
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


def get_auth_jwt_settings() -> dict[str, Any]:
    """Read JWT signing configuration from environment variables."""
    secret_key = os.getenv("JWT_SECRET_KEY", "").strip()
    if not secret_key:
        raise RuntimeError("JWT_SECRET_KEY must be configured for services/auth.")

    return {
        "secret_key": secret_key,
        "algorithm": os.getenv("JWT_ALGORITHM", "HS256").strip(),
        "issuer": os.getenv("JWT_ISSUER") or None,
        "audience": os.getenv("JWT_AUDIENCE") or None,
        "access_expire_minutes": int(os.getenv("JWT_ACCESS_TOKEN_EXPIRE_MINUTES", "30")),
        "refresh_expire_days": int(os.getenv("JWT_REFRESH_TOKEN_EXPIRE_DAYS", "7")),
    }


def _create_token(
    *,
    sub: str,
    role: Role,
    email: str,
    token_type: str,
    expires_delta: timedelta,
) -> tuple[str, int]:
    settings = get_auth_jwt_settings()
    now = datetime.now(timezone.utc)
    exp = now + expires_delta

    claims: dict[str, Any] = {
        "sub": sub,
        "role": role.value,
        "email": email,
        "token_type": token_type,
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
        "jti": uuid.uuid4().hex,
    }
    if settings["issuer"]:
        claims["iss"] = settings["issuer"]
    if settings["audience"]:
        claims["aud"] = settings["audience"]

    encoded = jwt.encode(
        claims,
        settings["secret_key"],
        algorithm=settings["algorithm"],
    )
    return encoded, int(expires_delta.total_seconds())


def create_access_token(*, sub: str, role: Role, email: str) -> tuple[str, int]:
    """Issue a short-lived access JWT carrying the user's role claim."""
    settings = get_auth_jwt_settings()
    return _create_token(
        sub=sub,
        role=role,
        email=email,
        token_type="access",
        expires_delta=timedelta(minutes=settings["access_expire_minutes"]),
    )


def create_refresh_token(*, sub: str, role: Role, email: str) -> tuple[str, int]:
    """Issue a refresh JWT for obtaining new access tokens via /auth/refresh."""
    settings = get_auth_jwt_settings()
    return _create_token(
        sub=sub,
        role=role,
        email=email,
        token_type="refresh",
        expires_delta=timedelta(days=settings["refresh_expire_days"]),
    )


def decode_refresh_token(token: str) -> dict[str, Any]:
    """Decode and validate a refresh JWT. Raises jwt.InvalidTokenError on failure."""
    settings = get_auth_jwt_settings()
    decode_kwargs: dict[str, Any] = {"algorithms": [settings["algorithm"]]}
    if settings["issuer"]:
        decode_kwargs["issuer"] = settings["issuer"]
    if settings["audience"]:
        decode_kwargs["audience"] = settings["audience"]

    claims: dict[str, Any] = jwt.decode(token, settings["secret_key"], **decode_kwargs)
    if str(claims.get("token_type", "")).lower() != "refresh":
        raise jwt.InvalidTokenError("Token is not a refresh token.")
    if not claims.get("sub") or not claims.get("role"):
        raise jwt.InvalidTokenError("Refresh token missing required claims.")
    return claims
