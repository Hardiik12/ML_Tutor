"""Thread-safe user store, demo account seeding, and refresh-token revocation."""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass

from services.auth.security import hash_password
from shared.auth_dep.jwt_guard import Role


@dataclass(frozen=True)
class UserRecord:
    """Stored user account representation."""

    user_id: str
    email: str
    full_name: str
    role: Role
    password_hash: str
    is_active: bool = True


_DEMO_SEED_DATA: tuple[tuple[str, str, str, Role, str], ...] = (
    ("usr-learner-001", "learner@mltutor.edu", "Demo Learner", Role.LEARNER, "LearnerDemo!2026"),
    ("usr-faculty-001", "faculty@mltutor.edu", "Demo Faculty", Role.FACULTY, "FacultyDemo!2026"),
    ("usr-admin-001", "admin@mltutor.edu", "Demo Admin", Role.ADMIN, "AdminDemo!2026"),
)


class InMemoryUserStore:
    """Thread-safe scaffold store keyed by normalized email and user_id."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._by_email: dict[str, UserRecord] = {}
        self._by_id: dict[str, UserRecord] = {}

    def seed_demo_users(self) -> None:
        """Seed demo accounts with Argon2id password hashes if not already present."""
        with self._lock:
            for user_id, email, full_name, role, plain_password in _DEMO_SEED_DATA:
                norm_email = email.lower()
                if norm_email in self._by_email:
                    continue
                record = UserRecord(
                    user_id=user_id,
                    email=norm_email,
                    full_name=full_name,
                    role=role,
                    password_hash=hash_password(plain_password),
                )
                self._by_email[norm_email] = record
                self._by_id[user_id] = record

    def get_by_email(self, email: str) -> UserRecord | None:
        with self._lock:
            return self._by_email.get(email.strip().lower())

    def get_by_id(self, user_id: str) -> UserRecord | None:
        with self._lock:
            return self._by_id.get(user_id)

    def count(self) -> int:
        with self._lock:
            return len(self._by_id)


class RefreshTokenRevocationStore:
    """Thread-safe in-memory denylist enforcing single-use refresh token rotation.

    Stores revoked `jti` values mapped to their `exp` UNIX timestamp and prunes
    expired entries automatically. Swap with MongoDB TTL collection in production.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._revoked: dict[str, int] = {}

    def _prune(self, now_ts: int) -> None:
        expired = [jti for jti, exp_ts in self._revoked.items() if exp_ts <= now_ts]
        for jti in expired:
            del self._revoked[jti]

    def revoke(self, jti: str, exp_ts: int) -> None:
        now_ts = int(time.time())
        with self._lock:
            self._prune(now_ts)
            self._revoked[jti] = exp_ts

    def is_revoked(self, jti: str) -> bool:
        now_ts = int(time.time())
        with self._lock:
            self._prune(now_ts)
            return jti in self._revoked

    def consume(self, jti: str, exp_ts: int) -> bool:
        """Atomically revoke `jti` if not already revoked.

        Returns True on first consumption, False if `jti` was already revoked.
        """
        now_ts = int(time.time())
        with self._lock:
            self._prune(now_ts)
            if jti in self._revoked:
                return False
            self._revoked[jti] = exp_ts
            return True

    def clear(self) -> None:
        with self._lock:
            self._revoked.clear()


def should_seed_demo_users() -> bool:
    return os.getenv("AUTH_SEED_DEMO_USERS", "true").strip().lower() in {"1", "true", "yes"}
