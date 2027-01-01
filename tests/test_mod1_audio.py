"""Tests for Module 1 POST /diagnose/audio endpoint, schemas, and JSON errors."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import jwt
import pytest
from fastapi import HTTPException, status
from fastapi.testclient import TestClient

from services.mod1_multimodal.main import app as mod1_app
from shared.auth_dep.jwt_guard import Role, require_learner
from shared.contracts.mod1_schemas import (
    AudioDiagnosisResult,
    DiagnosisResponse,
    ModalityType,
)

TEST_SECRET = "mod1-audio-test-secret-key-32-chars-min"
TEST_ISSUER = "ml-tutor-auth-audio"
TEST_AUDIENCE = "ml-tutor-services-audio"


@pytest.fixture(autouse=True)
def _configure_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JWT_SECRET_KEY", TEST_SECRET)
    monkeypatch.setenv("JWT_ALGORITHM", "HS256")
    monkeypatch.setenv("JWT_ISSUER", TEST_ISSUER)
    monkeypatch.setenv("JWT_AUDIENCE", TEST_AUDIENCE)
    mod1_app.dependency_overrides.clear()


def _make_token(
    *,
    sub: str = "usr-learner-001",
    role: Role = Role.LEARNER,
    token_type: str = "access",
    expires_delta: timedelta = timedelta(minutes=15),
) -> str:
    now = datetime.now(timezone.utc)
    claims: dict[str, Any] = {
        "sub": sub,
        "role": role.value,
        "email": f"{role.value}@mltutor.edu",
        "token_type": token_type,
        "iss": TEST_ISSUER,
        "aud": TEST_AUDIENCE,
        "iat": int(now.timestamp()),
        "exp": int((now + expires_delta).timestamp()),
    }
    return jwt.encode(claims, TEST_SECRET, algorithm="HS256")


def test_audio_diagnosis_with_transcript_returns_gaps_and_segments() -> None:
    client = TestClient(mod1_app)
    token = _make_token(role=Role.LEARNER)

    resp = client.post(
        "/diagnose/audio",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "audio_uri": "s3://ml-tutor/uploads/overfit.wav",
            "mime_type": "audio/wav",
            "duration_seconds": 12.0,
            "language": "en",
            "topic_hint": "Overfitting",
            "transcript": (
                "My model hits 99% training accuracy. "
                "So more epochs always prevents overfitting, right?"
            ),
        },
    )
    assert resp.status_code == 200
    parsed = DiagnosisResponse.model_validate(resp.json())
    assert parsed.modality == ModalityType.AUDIO
    assert parsed.user_id == "usr-learner-001"
    assert isinstance(parsed.result, AudioDiagnosisResult)
    assert "more epochs always" in parsed.result.transcript.lower()
    assert len(parsed.result.segments) == 2
    assert parsed.result.segments[-1].end_sec == pytest.approx(12.0, abs=0.05)
    assert len(parsed.result.gaps) >= 1
    assert len(parsed.result.misconceptions) >= 1
    assert len(parsed.result.citations) >= 1


def test_audio_diagnosis_without_transcript_flags_asr_gap() -> None:
    client = TestClient(mod1_app)
    token = _make_token(role=Role.FACULTY, sub="usr-faculty-001")

    resp = client.post(
        "/diagnose/audio",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "audio_uri": "s3://ml-tutor/uploads/sample.mp3",
            "mime_type": "audio/mpeg",
            "topic_hint": "Gradient Descent learning rate",
        },
    )
    assert resp.status_code == 200
    parsed = DiagnosisResponse.model_validate(resp.json())
    assert parsed.modality == ModalityType.AUDIO
    assert isinstance(parsed.result, AudioDiagnosisResult)
    assert "[ASR pending]" in parsed.result.transcript
    assert any("ASR transcription pending" in gap for gap in parsed.result.gaps)
    assert "gradient_descent_learning_rate" in parsed.result.detected_concepts


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"audio_uri": "   "},
        {"audio_uri": "s3://bucket/a.wav", "mime_type": "video/mp4"},
        {"audio_uri": "s3://bucket/a.wav", "duration_seconds": -5},
        {"audio_uri": "s3://bucket/a.wav", "language": "x"},
    ],
)
def test_audio_diagnosis_validation_errors_return_json_422(bad_payload: dict[str, Any]) -> None:
    client = TestClient(mod1_app)
    token = _make_token()
    resp = client.post(
        "/diagnose/audio",
        headers={"Authorization": f"Bearer {token}"},
        json=bad_payload,
    )
    assert resp.status_code == 422
    assert resp.headers["content-type"].startswith("application/json")
    body = resp.json()
    assert body["error"] == "validation_error"
    assert isinstance(body["errors"], list)


def test_audio_diagnosis_auth_guards_401_and_403() -> None:
    client = TestClient(mod1_app)
    valid_payload = {"audio_uri": "s3://bucket/a.wav"}

    # Missing Bearer header -> 401 JSON
    resp_missing = client.post("/diagnose/audio", json=valid_payload)
    assert resp_missing.status_code == 401
    assert resp_missing.json()["error"] == "http_error"

    # Expired token -> 401 JSON
    expired = _make_token(expires_delta=timedelta(minutes=-1))
    resp_expired = client.post(
        "/diagnose/audio",
        headers={"Authorization": f"Bearer {expired}"},
        json=valid_payload,
    )
    assert resp_expired.status_code == 401
    assert resp_expired.json()["error"] == "http_error"

    # Refresh token presented as access token -> 401 JSON
    refresh = _make_token(token_type="refresh")
    resp_refresh = client.post(
        "/diagnose/audio",
        headers={"Authorization": f"Bearer {refresh}"},
        json=valid_payload,
    )
    assert resp_refresh.status_code == 401
    assert resp_refresh.json()["error"] == "http_error"

    # 403 JSON format check when RBAC dependency denies access
    def _deny() -> None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Insufficient permissions.",
        )

    mod1_app.dependency_overrides[require_learner] = _deny
    try:
        resp_forbidden = client.post(
            "/diagnose/audio",
            headers={"Authorization": f"Bearer {_make_token()}"},
            json=valid_payload,
        )
    finally:
        mod1_app.dependency_overrides.clear()

    assert resp_forbidden.status_code == 403
    assert resp_forbidden.headers["content-type"].startswith("application/json")
    assert resp_forbidden.json()["error"] == "http_error"


def test_audio_diagnosis_unhandled_error_returns_json_500(monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(_payload):
        raise RuntimeError("sensitive internal detail")

    monkeypatch.setattr("services.mod1_multimodal.main.run_baseline_audio_diagnosis", _boom)
    client = TestClient(mod1_app, raise_server_exceptions=False)
    resp = client.post(
        "/diagnose/audio",
        headers={"Authorization": f"Bearer {_make_token()}"},
        json={"audio_uri": "s3://bucket/a.wav"},
    )
    assert resp.status_code == 500
    assert resp.headers["content-type"].startswith("application/json")
    body = resp.json()
    assert body["error"] == "internal_error"
    assert "sensitive internal detail" not in resp.text
