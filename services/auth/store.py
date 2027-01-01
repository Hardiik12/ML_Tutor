"""User store and demo account seeding for services/auth.

Seeds development/demo accounts for learner, faculty, and admin with Argon2id
password hashes. Plaintext demo passwords are documented in README.md only.
"""

from __future__ import annotations

import os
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
    """Thread-safe-enough scaffold store keyed by normalized email and user_id."""

    def __init__(self) -> None:
        self._by_email: dict[str, UserRecord] = {}
        self._by_id: dict[str, UserRecord] = {}

    def seed_demo_users(self) -> None:
        """Seed demo accounts with Argon2id password hashes if not already present."""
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
        return self._by_email.get(email.strip().lower())

    def get_by_id(self, user_id: str) -> UserRecord | None:
        return self._by_id.get(user_id)

    def count(self) -> int:
        return len(self._by_id)


def should_seed_demo_users() -> bool:
    return os.getenv("AUTH_SEED_DEMO_USERS", "true").strip().lower() in {"1", "true", "yes"}
