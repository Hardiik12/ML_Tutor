"""Tests for services/auth, services/gateway, and shared/auth_dep/jwt_guard."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import httpx
import jwt
import pytest
from fastapi.testclient import TestClient

from services.auth.main import app as auth_app
from services.auth.main import revocation_store, user_store
from services.auth.security import get_auth_jwt_settings
from services.gateway.main import app as gateway_app
from shared.auth_dep.jwt_guard import Role

TEST_SECRET = "unit-test-secret-key-at-least-32-chars"
TEST_ISSUER = "ml-tutor-auth-test"
TEST_AUDIENCE = "ml-tutor-services-test"


@pytest.fixture(autouse=True)
def _configure_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JWT_SECRET_KEY", TEST_SECRET)
    monkeypatch.setenv("JWT_ALGORITHM", "HS256")
    monkeypatch.setenv("JWT_ISSUER", TEST_ISSUER)
    monkeypatch.setenv("JWT_AUDIENCE", TEST_AUDIENCE)
    monkeypatch.setenv("JWT_ACCESS_TOKEN_EXPIRE_MINUTES", "15")
    monkeypatch.setenv("JWT_REFRESH_TOKEN_EXPIRE_DAYS", "7")
    monkeypatch.setenv("AUTH_SEED_DEMO_USERS", "true")
    monkeypatch.setenv("APP_ENV", "development")
    revocation_store.clear()
    user_store.seed_demo_users()


def _make_token(
    *,
    sub: str = "usr-test-001",
    role: Role = Role.LEARNER,
    email: str = "test@mltutor.edu",
    token_type: str = "access",
    expires_delta: timedelta = timedelta(minutes=15),
) -> str:
    now = datetime.now(timezone.utc)
    claims: dict[str, Any] = {
        "sub": sub,
        "role": role.value,
        "email": email,
        "token_type": token_type,
        "iss": TEST_ISSUER,
        "aud": TEST_AUDIENCE,
        "iat": int(now.timestamp()),
        "exp": int((now + expires_delta).timestamp()),
    }
    return jwt.encode(claims, TEST_SECRET, algorithm="HS256")


# ---------------------------------------------------------------------------
# Auth Service Tests
# ---------------------------------------------------------------------------
def test_auth_health() -> None:
    client = TestClient(auth_app)
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["service"] == "auth"


@pytest.mark.parametrize(
    ("email", "password", "expected_role"),
    [
        ("learner@mltutor.edu", "LearnerDemo!2026", "learner"),
        ("faculty@mltutor.edu", "FacultyDemo!2026", "faculty"),
        ("admin@mltutor.edu", "AdminDemo!2026", "admin"),
    ],
)
def test_demo_login_and_role_claims(email: str, password: str, expected_role: str) -> None:
    client = TestClient(auth_app)
    resp = client.post("/auth/login", json={"email": email, "password": password})
    assert resp.status_code == 200
    data = resp.json()
    assert data["token_type"] == "bearer"
    assert data["user"]["role"] == expected_role

    access_claims = jwt.decode(
        data["access_token"],
        TEST_SECRET,
        algorithms=["HS256"],
        issuer=TEST_ISSUER,
        audience=TEST_AUDIENCE,
    )
    refresh_claims = jwt.decode(
        data["refresh_token"],
        TEST_SECRET,
        algorithms=["HS256"],
        issuer=TEST_ISSUER,
        audience=TEST_AUDIENCE,
    )
    assert access_claims["role"] == expected_role
    assert access_claims["token_type"] == "access"
    assert refresh_claims["role"] == expected_role
    assert refresh_claims["token_type"] == "refresh"
    assert refresh_claims["exp"] > access_claims["exp"]


def test_login_invalid_password_returns_401() -> None:
    client = TestClient(auth_app)
    resp = client.post(
        "/auth/login",
        json={"email": "learner@mltutor.edu", "password": "wrong-password"},
    )
    assert resp.status_code == 401
    assert resp.json()["error"] == "http_error"

    resp_unknown = client.post(
        "/auth/login",
        json={"email": "does-not-exist@mltutor.edu", "password": "any-password"},
    )
    assert resp_unknown.status_code == 401
    assert resp_unknown.json()["error"] == "http_error"


def test_refresh_token_rotation_and_replay_rejection() -> None:
    client = TestClient(auth_app)
    login_resp = client.post(
        "/auth/login",
        json={"email": "faculty@mltutor.edu", "password": "FacultyDemo!2026"},
    )
    assert login_resp.status_code == 200
    old_refresh = login_resp.json()["refresh_token"]

    refresh_resp = client.post("/auth/refresh", json={"refresh_token": old_refresh})
    assert refresh_resp.status_code == 200
    new_data = refresh_resp.json()
    assert new_data["user"]["role"] == "faculty"
    assert new_data["access_token"]
    assert new_data["refresh_token"] != old_refresh

    # Replaying the rotated-out refresh token must fail with 401.
    replay_resp = client.post("/auth/refresh", json={"refresh_token": old_refresh})
    assert replay_resp.status_code == 401
    assert "revoked" in replay_resp.json()["detail"].lower()


def test_logout_revokes_refresh_token() -> None:
    client = TestClient(auth_app)
    login_resp = client.post(
        "/auth/login",
        json={"email": "admin@mltutor.edu", "password": "AdminDemo!2026"},
    )
    refresh_token = login_resp.json()["refresh_token"]

    logout_resp = client.post("/auth/logout", json={"refresh_token": refresh_token})
    assert logout_resp.status_code == 200
    assert logout_resp.json()["status"] == "revoked"

    after_logout = client.post("/auth/refresh", json={"refresh_token": refresh_token})
    assert after_logout.status_code == 401


def test_auth_settings_reject_disallowed_alg_and_short_prod_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JWT_ALGORITHM", "none")
    with pytest.raises(RuntimeError, match="Unsupported JWT_ALGORITHM"):
        get_auth_jwt_settings()

    monkeypatch.setenv("JWT_ALGORITHM", "HS256")
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("JWT_SECRET_KEY", "too-short-secret")
    with pytest.raises(RuntimeError, match="at least 32 characters"):
        get_auth_jwt_settings()


def test_refresh_rejects_expired_and_access_tokens() -> None:
    client = TestClient(auth_app)

    expired_refresh = _make_token(
        sub="usr-learner-001",
        role=Role.LEARNER,
        token_type="refresh",
        expires_delta=timedelta(minutes=-5),
    )
    resp_expired = client.post("/auth/refresh", json={"refresh_token": expired_refresh})
    assert resp_expired.status_code == 401

    access_token = _make_token(sub="usr-learner-001", role=Role.LEARNER, token_type="access")
    resp_wrong_type = client.post("/auth/refresh", json={"refresh_token": access_token})
    assert resp_wrong_type.status_code == 401


def test_auth_me_valid_and_expired() -> None:
    client = TestClient(auth_app)
    valid = _make_token(sub="usr-learner-001", role=Role.LEARNER)
    resp_ok = client.get("/auth/me", headers={"Authorization": f"Bearer {valid}"})
    assert resp_ok.status_code == 200
    assert resp_ok.json()["role"] == "learner"

    expired = _make_token(
        sub="usr-learner-001",
        role=Role.LEARNER,
        expires_delta=timedelta(seconds=-10),
    )
    resp_exp = client.get("/auth/me", headers={"Authorization": f"Bearer {expired}"})
    assert resp_exp.status_code == 401


# ---------------------------------------------------------------------------
# Gateway Service Tests
# ---------------------------------------------------------------------------
_REAL_ASYNC_CLIENT = httpx.AsyncClient


def _mock_async_client(monkeypatch: pytest.MonkeyPatch, handler) -> None:
    transport = httpx.MockTransport(handler)

    def _factory(*args, **kwargs):
        kwargs["transport"] = transport
        return _REAL_ASYNC_CLIENT(*args, **kwargs)

    monkeypatch.setattr("services.gateway.main.httpx.AsyncClient", _factory)


def test_gateway_health() -> None:
    client = TestClient(gateway_app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["service"] == "gateway"


def test_gateway_missing_and_expired_tokens_return_401() -> None:
    client = TestClient(gateway_app)

    resp_missing = client.get("/api/mod1/health")
    assert resp_missing.status_code == 401
    assert resp_missing.headers["content-type"].startswith("application/json")

    expired = _make_token(role=Role.LEARNER, expires_delta=timedelta(minutes=-1))
    resp_expired = client.get("/api/mod1/health", headers={"Authorization": f"Bearer {expired}"})
    assert resp_expired.status_code == 401
    assert resp_expired.json()["error"] == "http_error"

    refresh = _make_token(role=Role.LEARNER, token_type="refresh")
    resp_refresh = client.get("/api/mod1/health", headers={"Authorization": f"Bearer {refresh}"})
    assert resp_refresh.status_code == 401

    # Token missing `exp` must be rejected by jwt_guard.
    no_exp = jwt.encode(
        {"sub": "usr-test-001", "role": "learner", "iss": TEST_ISSUER, "aud": TEST_AUDIENCE},
        TEST_SECRET,
        algorithm="HS256",
    )
    resp_no_exp = client.get("/api/mod1/health", headers={"Authorization": f"Bearer {no_exp}"})
    assert resp_no_exp.status_code == 401

    # Unsigned alg=none token must be rejected.
    unsigned = jwt.encode(
        {
            "sub": "usr-admin-001",
            "role": "admin",
            "iss": TEST_ISSUER,
            "aud": TEST_AUDIENCE,
            "exp": int((datetime.now(timezone.utc) + timedelta(minutes=10)).timestamp()),
        },
        None,
        algorithm="none",
    )
    resp_none = client.get("/api/mod4/jobs", headers={"Authorization": f"Bearer {unsigned}"})
    assert resp_none.status_code == 401


def test_gateway_security_headers_traversal_and_bare_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"ok": True, "url": str(req.url)})

    _mock_async_client(monkeypatch, handler)
    client = TestClient(gateway_app)
    faculty_token = _make_token(sub="usr-faculty-001", role=Role.FACULTY)

    resp_bare = client.get("/api/mod4", headers={"Authorization": f"Bearer {faculty_token}"})
    assert resp_bare.status_code == 200
    assert resp_bare.headers["x-content-type-options"] == "nosniff"
    assert resp_bare.headers["x-frame-options"] == "DENY"
    assert resp_bare.headers["referrer-policy"] == "no-referrer"
    assert resp_bare.headers["cache-control"] == "no-store"
    assert resp_bare.headers["x-request-id"]

    resp_trav = client.get(
        "/api/mod1/%2e%2e/%2e%2e/etc/passwd",
        headers={"Authorization": f"Bearer {faculty_token}"},
    )
    assert resp_trav.status_code == 400
    assert resp_trav.json()["error"] == "bad_request"


def test_gateway_health_services_admin_only(monkeypatch: pytest.MonkeyPatch) -> None:
    def all_ok(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"status": "ok"})

    _mock_async_client(monkeypatch, all_ok)
    client = TestClient(gateway_app)

    for role in (Role.LEARNER, Role.FACULTY):
        tok = _make_token(role=role)
        resp_forbidden = client.get("/health/services", headers={"Authorization": f"Bearer {tok}"})
        assert resp_forbidden.status_code == 403

    admin_tok = _make_token(role=Role.ADMIN)
    resp_ok = client.get("/health/services", headers={"Authorization": f"Bearer {admin_tok}"})
    assert resp_ok.status_code == 200
    assert resp_ok.json()["status"] == "ok"
    assert len(resp_ok.json()["services"]) == 5

    def one_down(req: httpx.Request) -> httpx.Response:
        if "mod3" in str(req.url):
            raise httpx.ConnectError("down", request=req)
        return httpx.Response(200, json={"status": "ok"})

    _mock_async_client(monkeypatch, one_down)
    resp_degraded = client.get("/health/services", headers={"Authorization": f"Bearer {admin_tok}"})
    assert resp_degraded.status_code == 503
    assert resp_degraded.json()["status"] == "degraded"
    assert resp_degraded.json()["services"]["mod3_rag"]["status"] == "unreachable"


def test_gateway_proxies_valid_tokens_and_injects_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        captured.append(req)
        return httpx.Response(200, json={"proxied": True, "url": str(req.url)})

    _mock_async_client(monkeypatch, handler)
    client = TestClient(gateway_app)
    learner_token = _make_token(sub="usr-learner-001", role=Role.LEARNER)

    for module in ("mod1", "mod2", "mod3"):
        resp = client.get(
            f"/api/{module}/health",
            headers={
                "Authorization": f"Bearer {learner_token}",
                "X-User-Role": "admin",  # spoofed header must be stripped
            },
        )
        assert resp.status_code == 200
        assert resp.json()["proxied"] is True

    assert len(captured) == 3
    for req in captured:
        assert req.headers["x-user-id"] == "usr-learner-001"
        assert req.headers["x-user-role"] == "learner"


def test_gateway_rbac_wrong_role_returns_403(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"ok": True, "role": req.headers.get("x-user-role")})

    _mock_async_client(monkeypatch, handler)
    client = TestClient(gateway_app)

    learner_token = _make_token(sub="usr-learner-001", role=Role.LEARNER)
    resp_forbidden = client.get("/api/mod4/jobs", headers={"Authorization": f"Bearer {learner_token}"})
    assert resp_forbidden.status_code == 403
    assert resp_forbidden.headers["content-type"].startswith("application/json")

    faculty_token = _make_token(sub="usr-faculty-001", role=Role.FACULTY)
    resp_faculty = client.get("/api/mod4/jobs", headers={"Authorization": f"Bearer {faculty_token}"})
    assert resp_faculty.status_code == 200
    assert resp_faculty.json()["role"] == "faculty"

    admin_token = _make_token(sub="usr-admin-001", role=Role.ADMIN)
    resp_admin = client.get("/api/mod4/jobs", headers={"Authorization": f"Bearer {admin_token}"})
    assert resp_admin.status_code == 200
    assert resp_admin.json()["role"] == "admin"


def test_gateway_formats_upstream_errors_as_json(monkeypatch: pytest.MonkeyPatch) -> None:
    def plain_text_500(req: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="boom", headers={"content-type": "text/plain"})

    _mock_async_client(monkeypatch, plain_text_500)
    client = TestClient(gateway_app)
    token = _make_token(role=Role.LEARNER)

    resp_500 = client.get("/api/mod1/diagnose/text", headers={"Authorization": f"Bearer {token}"})
    assert resp_500.status_code == 500
    assert resp_500.headers["content-type"].startswith("application/json")
    assert resp_500.json()["error"] == "upstream_error"

    def raise_connect_error(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=req)

    _mock_async_client(monkeypatch, raise_connect_error)
    resp_502 = client.get("/api/mod2/health", headers={"Authorization": f"Bearer {token}"})
    assert resp_502.status_code == 502
    assert resp_502.json()["error"] == "bad_gateway"

    def raise_timeout(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=req)

    _mock_async_client(monkeypatch, raise_timeout)
    resp_504 = client.get("/api/mod3/health", headers={"Authorization": f"Bearer {token}"})
    assert resp_504.status_code == 504
    assert resp_504.json()["error"] == "gateway_timeout"

    def upstream_401(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            json={"error": "http_error", "detail": "Invalid credentials."},
            headers={"WWW-Authenticate": "Bearer"},
        )

    _mock_async_client(monkeypatch, upstream_401)
    resp_401 = client.post("/auth/login", json={"email": "x@y.z", "password": "bad"})
    assert resp_401.status_code == 401
    assert resp_401.headers["www-authenticate"] == "Bearer"
