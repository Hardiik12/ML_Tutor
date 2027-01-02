"""Strict rule verification tests covering Modules 1, 2, 3, and JWT security."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import jwt
import pytest
from fastapi.testclient import TestClient

from services.mod2_transformers.main import app as mod2_app
from services.mod2_transformers.train_decoder_qgen import DecoderQGenConfig, train_decoder_qgen
from services.mod3_rag.ingest_retrieve import load_corpus_documents
from shared.auth_dep.jwt_guard import Role

TEST_SECRET = "strict-mod1-3-test-secret-32-chars-min"
TEST_ISSUER = "ml-tutor-auth-strict"
TEST_AUDIENCE = "ml-tutor-services-strict"
REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _configure_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JWT_SECRET_KEY", TEST_SECRET)
    monkeypatch.setenv("JWT_ALGORITHM", "HS256")
    monkeypatch.setenv("JWT_ISSUER", TEST_ISSUER)
    monkeypatch.setenv("JWT_AUDIENCE", TEST_AUDIENCE)


def _make_token(role: Role = Role.LEARNER) -> str:
    now = datetime.now(timezone.utc)
    claims: dict[str, Any] = {
        "sub": f"usr-{role.value}-001",
        "role": role.value,
        "email": f"{role.value}@mltutor.edu",
        "token_type": "access",
        "iss": TEST_ISSUER,
        "aud": TEST_AUDIENCE,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=15)).timestamp()),
    }
    return jwt.encode(claims, TEST_SECRET, algorithm="HS256")


def test_mod2_api_jwt_protection_and_all_three_families() -> None:
    client = TestClient(mod2_app)
    headers = {"Authorization": f"Bearer {_make_token()}"}

    # JWT required on every Mod 2 endpoint (401 JSON when missing)
    assert client.get("/report").status_code == 401
    assert client.post("/classify", json={"text": "overfitting"}).status_code == 401
    assert client.post("/generate-question", json={"topic": "overfitting"}).status_code == 401
    assert client.post("/summarise", json={"text": "Overfitting memorizes training noise and raises val loss."}).status_code == 401

    r_rep = client.get("/report", headers=headers)
    assert r_rep.status_code == 200
    assert "encoder_classifier" in r_rep.json()
    assert "decoder_qgen" in r_rep.json()
    assert "encoder_decoder_summariser" in r_rep.json()

    r_cls = client.post("/classify", headers=headers, json={"text": "My confusion matrix has TP=2, FN=8, skewed accuracy"})
    assert r_cls.status_code == 200
    assert r_cls.json()["predicted_label"] == "class_imbalance_metrics"

    r_qg = client.post(
        "/generate-question",
        headers=headers,
        json={"topic": "vanishing gradients sigmoid", "temperature": 0.7, "top_k": 5, "top_p": 0.9},
    )
    assert r_qg.status_code == 200
    assert r_qg.json()["question"].endswith("?")
    assert len(r_qg.json()["sampling_ablation"]) == 3

    r_sum = client.post(
        "/summarise",
        headers=headers,
        json={"text": "Overfitting raises validation loss. Early stopping saves the best checkpoint. More data helps.", "max_sentences": 2},
    )
    assert r_sum.status_code == 200
    assert "Early stopping" in r_sum.json()["summary"]


def test_mod2_decoder_qgen_dry_run() -> None:
    res = train_decoder_qgen(DecoderQGenConfig(epochs=2), dry_run=True)
    assert res["architecture"] == "decoder_only_transformer_qgen"
    assert res["train_examples"] > 0 and res["val_examples"] > 0 and res["test_examples"] > 0


def test_mod3_mixed_format_ingestion_csv_json_jsonl_html(tmp_path: Path) -> None:
    (tmp_path / "notes.md").write_text("# Loss Curve\nValidation loss diverges when overfitting.\n", encoding="utf-8")
    (tmp_path / "rows.csv").write_text("concept,formula\nRecall,TP / (TP + FN)\n", encoding="utf-8")
    (tmp_path / "qa.json").write_text(
        json.dumps([{"id": "p1", "title": "Scaled Attention", "worked_solution": "Divide by sqrt(d_k)."}]),
        encoding="utf-8",
    )
    (tmp_path / "extra.jsonl").write_text(
        json.dumps({"id": "j1", "title": "L2 Penalty", "text": "Adds (lambda/2)||w||_2^2."}) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "page.html").write_text(
        "<html><head><style>body{}</style></head><body><h1>Early Stopping</h1><p>Stop at min val loss.</p></body></html>",
        encoding="utf-8",
    )

    docs = load_corpus_documents(tmp_path)
    source_ids = [d[0] for d in docs]
    assert any(s.startswith("notes.md#") for s in source_ids)
    assert any(s.startswith("rows.csv#") for s in source_ids)
    assert any(s.startswith("qa.json#") for s in source_ids)
    assert any(s.startswith("extra.jsonl#") for s in source_ids)
    assert "page.html" in source_ids


def test_mod1_sklearn_engine_and_zero_gemini() -> None:
    from services.mod1_multimodal.sklearn_engine import classify_ml_concept

    label, conf, scores = classify_ml_concept("Why does validation loss diverge upward while train loss falls?")
    assert label == "overfitting_regularization"
    assert 0.0 < conf <= 1.0
    assert abs(sum(scores.values()) - 1.0) < 0.02

    mod1_src = (REPO_ROOT / "services" / "mod1_multimodal" / "main.py").read_text(encoding="utf-8").lower()
    mod3_src = (REPO_ROOT / "services" / "mod3_rag" / "main.py").read_text(encoding="utf-8").lower()
    assert "gemini" not in mod1_src
    assert "gemini" not in mod3_src


def test_mod3_rag_eval_report_strict_metrics() -> None:
    report = json.loads((REPO_ROOT / "docs" / "rag_eval_report.json").read_text(encoding="utf-8"))
    assert set(report["source_formats"]) >= {".csv", ".json", ".md"}
    assert report["total_questions"] >= 20
    assert report["retrieval_hit_rate"] == 1.0
    assert report["faithfulness_score"] is not None
    assert report["out_of_domain_abstention_rate"] == 1.0
