"""End-to-end tests covering all Problem Statement #42 additions."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import jwt
import pytest
from fastapi.testclient import TestClient

from services.auth.main import app as auth_app
from services.auth.main import progress_store, user_store
from services.gateway.main import app as gateway_app
from services.mod1_multimodal.main import app as mod1_app
from services.mod2_transformers.sampling import (
    filter_top_k,
    filter_top_p,
    run_sampling_ablation_report,
    softmax_with_temperature,
)
from services.mod2_transformers.train_seq2seq_summary import (
    Seq2SeqSummaryConfig,
    summary_token_f1,
    train_seq2seq_summary,
)
from services.mod3_rag.main import app as mod3_app
from shared.auth_dep.jwt_guard import Role

TEST_SECRET = "sdp42-complete-test-secret-32-chars-min"
TEST_ISSUER = "ml-tutor-auth-sdp42"
TEST_AUDIENCE = "ml-tutor-services-sdp42"
REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _configure_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("JWT_SECRET_KEY", TEST_SECRET)
    monkeypatch.setenv("JWT_ALGORITHM", "HS256")
    monkeypatch.setenv("JWT_ISSUER", TEST_ISSUER)
    monkeypatch.setenv("JWT_AUDIENCE", TEST_AUDIENCE)
    monkeypatch.setenv("RAG_BACKEND", "local")
    monkeypatch.setenv("RAG_EMBEDDER", "hashed")
    monkeypatch.setenv("RAG_GENERATOR", "extractive")
    monkeypatch.setenv("RAG_PERSIST_DIR", str(tmp_path / "rag_api_idx"))
    progress_store.clear()
    user_store.seed_demo_users()


def _make_token(sub: str = "usr-learner-001", role: Role = Role.LEARNER) -> str:
    now = datetime.now(timezone.utc)
    claims: dict[str, Any] = {
        "sub": sub,
        "role": role.value,
        "email": f"{role.value}@mltutor.edu",
        "token_type": "access",
        "iss": TEST_ISSUER,
        "aud": TEST_AUDIENCE,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=15)).timestamp()),
    }
    return jwt.encode(claims, TEST_SECRET, algorithm="HS256")


def test_mod1_exact_problem_42_schemas_all_four_modalities() -> None:
    client = TestClient(mod1_app)
    headers = {"Authorization": f"Bearer {_make_token()}"}

    # Text: explanation, formula, worked_steps[]
    r_text = client.post(
        "/diagnose/text",
        headers=headers,
        json={"query": "Why does learning rate 1.2 diverge in gradient descent?"},
    )
    assert r_text.status_code == 200
    t_res = r_text.json()["result"]
    assert t_res["explanation"]
    assert t_res["formula"]
    assert len(t_res["worked_steps"]) >= 2

    # Audio: transcript, gaps[]
    r_audio = client.post(
        "/diagnose/audio",
        headers=headers,
        json={"audio_uri": "s3://b/a.wav", "transcript": "Larger learning rate always faster!"},
    )
    assert r_audio.status_code == 200
    a_res = r_audio.json()["result"]
    assert a_res["transcript"]
    assert len(a_res["gaps"]) >= 1

    # Video: summary, mcqs[]
    r_video = client.post(
        "/diagnose/video",
        headers=headers,
        json={"video_uri": "s3://b/v.mp4", "topic_hint": "Overfitting and L2 regularization"},
    )
    assert r_video.status_code == 200
    v_res = r_video.json()["result"]
    assert v_res["summary"]
    assert len(v_res["mcqs"]) >= 2
    assert len(v_res["mcqs"][0]["options"]) >= 2

    # Plot (loss curve): diagnosis, evidence[], suggestions[]
    r_loss = client.post(
        "/diagnose/plot",
        headers=headers,
        json={
            "image_uri": "s3://b/loss.png",
            "plot_type_hint": "loss_curve",
            "metrics_context": {"train_loss": 0.12, "val_loss": 0.68},
        },
    )
    assert r_loss.status_code == 200
    p_loss = r_loss.json()["result"]
    assert "Overfitting" in p_loss["diagnosis"]
    assert len(p_loss["evidence"]) >= 1
    assert len(p_loss["suggestions"]) >= 1

    # Plot (confusion matrix): imbalance detection
    r_cm = client.post(
        "/diagnose/plot",
        headers=headers,
        json={
            "image_uri": "s3://b/cm.png",
            "plot_type_hint": "confusion_matrix",
            "metrics_context": {"tp": 2, "fp": 4, "fn": 8, "tn": 986},
        },
    )
    assert r_cm.status_code == 200
    p_cm = r_cm.json()["result"]
    assert "imbalance" in p_cm["diagnosis"].lower()
    assert any("Recall=0.200" in e for e in p_cm["evidence"])


def test_per_learner_progress_rbac() -> None:
    client = TestClient(auth_app)
    learner_tok = _make_token("usr-learner-001", Role.LEARNER)
    faculty_tok = _make_token("usr-faculty-001", Role.FACULTY)

    ev = client.post(
        "/progress/events",
        headers={"Authorization": f"Bearer {learner_tok}"},
        json={"module": "mod1", "topic": "overfitting", "score": 0.9, "completed": True},
    )
    assert ev.status_code == 201

    own = client.get("/progress/me", headers={"Authorization": f"Bearer {learner_tok}"})
    assert own.status_code == 200
    assert own.json()["total_events"] == 1
    assert "overfitting" in own.json()["topics_mastered"]

    # Learner cannot read another learner's progress endpoint (faculty/admin only).
    denied = client.get(
        "/progress/learners/usr-other-002",
        headers={"Authorization": f"Bearer {learner_tok}"},
    )
    assert denied.status_code == 403

    allowed = client.get(
        "/progress/learners/usr-learner-001",
        headers={"Authorization": f"Bearer {faculty_tok}"},
    )
    assert allowed.status_code == 200
    assert allowed.json()["total_events"] == 1


def test_mod2_sampling_and_seq2seq_dry_run() -> None:
    logits = [3.2, 2.5, 1.8, 0.9, 0.1, -0.5]
    vocab = ["overfitting", "dropout", "bias", "variance", "loss", "lr"]

    cold = softmax_with_temperature(logits, temperature=0.3)
    hot = softmax_with_temperature(logits, temperature=2.0)
    assert cold[0] > hot[0]
    assert sum(1 for p in filter_top_k(hot, 2) if p > 0) == 2
    assert sum(1 for p in filter_top_p(cold, 0.8) if p > 0) <= len(logits)

    report = run_sampling_ablation_report(logits, vocab, seed=7)
    assert len(report) == 3
    assert report[0]["entropy"] < report[-1]["entropy"]

    summary = train_seq2seq_summary(Seq2SeqSummaryConfig(epochs=2), dry_run=True)
    assert summary["architecture"] == "encoder_decoder_transformer"
    assert summary["train_examples"] > 0 and summary["val_examples"] > 0
    assert summary_token_f1("use early stopping", "use early stopping") == 1.0


def test_mod3_api_auth_answer_and_abstention() -> None:
    client = TestClient(mod3_app)
    learner_tok = _make_token("usr-learner-001", Role.LEARNER)
    faculty_tok = _make_token("usr-faculty-001", Role.FACULTY)

    # Unauthenticated retrieve rejected with 401.
    assert client.post("/retrieve", json={"question": "What is PCA?"}).status_code == 401

    # Learner cannot trigger ingest (403); faculty can (200).
    assert (
        client.post("/ingest", headers={"Authorization": f"Bearer {learner_tok}"}).status_code
        == 403
    )
    ing = client.post("/ingest", headers={"Authorization": f"Bearer {faculty_tok}"})
    assert ing.status_code == 200
    assert ing.json()["indexed_chunks"] >= 20

    ans = client.post(
        "/answer",
        headers={"Authorization": f"Bearer {learner_tok}"},
        json={"question": "What is Principal Component Analysis?", "top_k": 5},
    )
    assert ans.status_code == 200
    body = ans.json()
    assert body["grounded"] is True
    assert body["abstained"] is False
    assert len(body["citations"]) >= 1
    assert body["provider"] == "scikit_learn_extractive"
    assert body["answer"]

    abstain = client.post(
        "/answer",
        headers={"Authorization": f"Bearer {learner_tok}"},
        json={"question": "medieval sourdough baking fermentation recipe", "top_k": 5},
    )
    assert abstain.status_code == 200
    assert abstain.json()["abstained"] is True
    assert abstain.json()["citations"] == []


def test_rag_eval_report_has_20_questions_and_nonzero_hit_rate() -> None:
    report_path = REPO_ROOT / "docs" / "rag_eval_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["total_questions"] == 20
    assert report["retrieval_hit_rate"] > 0.8
    assert report["faithfulness_score"] is not None


def test_gateway_proxies_frontend_and_progress(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(str(req.url))
        if "frontend" in str(req.url):
            return httpx.Response(200, text="<html>ML Tutor</html>", headers={"content-type": "text/html"})
        return httpx.Response(200, json={"total_events": 0})

    real_client = httpx.AsyncClient
    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        "services.gateway.main.httpx.AsyncClient",
        lambda *args, **kwargs: real_client(*args, transport=transport, **kwargs),
    )

    client = TestClient(gateway_app)
    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "ML Tutor" in r_root.text

    tok = _make_token()
    r_prog = client.get("/api/progress/me", headers={"Authorization": f"Bearer {tok}"})
    assert r_prog.status_code == 200
    assert any("progress/me" in u for u in seen)
