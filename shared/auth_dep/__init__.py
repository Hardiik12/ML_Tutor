"""Shared JWT validation and RBAC dependencies."""

from shared.auth_dep.jwt_guard import (
    Role,
    TokenPayload,
    get_current_user,
    require_admin,
    require_faculty,
    require_learner,
    require_roles,
)

__all__ = [
    "Role",
    "TokenPayload",
    "get_current_user",
    "require_admin",
    "require_faculty",
    "require_learner",
    "require_roles",
]
