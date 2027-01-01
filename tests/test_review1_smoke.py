"""Review-1 smoke tests for shared schemas, Mod 1 text endpoint, Mod 2 config, and Mod 3 RAG."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import jwt
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from services.mod1_multimodal.main import app as mod1_app
from services.mod2_transformers.train_baseline import (
    SimpleWhitespaceTokenizer,
    TransformerBaselineConfig,
    load_config,
    split_train_val,
    train_baseline,
)
from services.mod3_rag.ingest_retrieve import (
    LocalJsonVectorStore,
    chunk_documents,
    create_vector_store,
    ingest_and_retrieve,
    load_corpus_documents,
)
from shared.auth_dep.jwt_guard import Role
from shared.contracts.mod1_schemas import (
    AudioDiagnosisRequest,
    AudioDiagnosisResult,
    CitationRef,
    DiagnosisResponse,
    DiagnosisSeverity,
    ModalityType,
    PlotDiagnosisRequest,
    PlotDiagnosisResult,
    PlotIssue,
    PlotType,
    TextDiagnosisRequest,
    TextDiagnosisResult,
    VideoDiagnosisRequest,
    VideoDiagnosisResult,
)

TEST_SECRET = "review1-smoke-test-secret-32-chars-min"
TEST_ISSUER = "ml-tutor-auth-smoke"
TEST_AUDIENCE = "ml-tutor-services-smoke"
REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _configure_jwt_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JWT_SECRET_KEY", TEST_SECRET)
    monkeypatch.setenv("JWT_ALGORITHM", "HS256")
    monkeypatch.setenv("JWT_ISSUER", TEST_ISSUER)
    monkeypatch.setenv("JWT_AUDIENCE", TEST_AUDIENCE)


def _make_access_token(
    *,
    sub: str = "usr-learner-001",
    role: Role = Role.LEARNER,
    expires_delta: timedelta = timedelta(minutes=15),
) -> str:
    now = datetime.now(timezone.utc)
    claims: dict[str, Any] = {
        "sub": sub,
        "role": role.value,
        "email": "learner@mltutor.edu",
        "token_type": "access",
        "iss": TEST_ISSUER,
        "aud": TEST_AUDIENCE,
        "iat": int(now.timestamp()),
        "exp": int((now + expires_delta).timestamp()),
    }
    return jwt.encode(claims, TEST_SECRET, algorithm="HS256")


# ---------------------------------------------------------------------------
# Schema Smoke Tests
# ---------------------------------------------------------------------------
def test_mod1_schemas_valid_roundtrip() -> None:
    citation = CitationRef(
        source_id="ml_concepts.md#overfitting-and-regularization",
        title="Overfitting",
        snippet="Use early stopping and dropout.",
        score=0.88,
    )
    text_req = TextDiagnosisRequest(query="  Why does validation loss rise?  ", topic="Overfitting")
    assert text_req.query == "Why does validation loss rise?"

    text_res = TextDiagnosisResult(
        summary="Likely overfitting.",
        detected_concepts=["overfitting"],
        severity=DiagnosisSeverity.MEDIUM,
        confidence=0.8,
        citations=[citation],
    )
    envelope = DiagnosisResponse(
        request_id="diag-001",
        modality=ModalityType.TEXT,
        user_id="usr-learner-001",
        result=text_res,
    )
    assert envelope.model_dump(mode="json")["result"]["modality"] == "text"

    AudioDiagnosisRequest(audio_uri="s3://bucket/sample.wav", duration_seconds=12.5)
    AudioDiagnosisResult(transcript="hello", summary="ok", confidence=0.5)
    VideoDiagnosisRequest(video_uri="s3://bucket/clip.mp4", sample_fps=1.0)
    VideoDiagnosisResult(summary="ok", confidence=0.6)
    PlotDiagnosisRequest(image_uri="s3://bucket/loss.png", plot_type_hint=PlotType.LOSS_CURVE)
    PlotDiagnosisResult(
        detected_plot_type=PlotType.LOSS_CURVE,
        summary="Gap widening.",
        issues=[PlotIssue(label="overfitting", description="Val loss diverges.")],
        confidence=0.75,
    )


def test_mod1_schemas_reject_invalid_values() -> None:
    with pytest.raises(ValidationError):
        TextDiagnosisRequest(query="   ")
    with pytest.raises(ValidationError):
        CitationRef(source_id="src-1", score=1.5)
    with pytest.raises(ValidationError):
        VideoDiagnosisRequest(video_uri="s3://bucket/clip.mp4", sample_fps=10.0)


# ---------------------------------------------------------------------------
# Mod 1 Endpoint Smoke Tests
# ---------------------------------------------------------------------------
def test_mod1_diagnose_text_endpoint_and_json_errors() -> None:
    client = TestClient(mod1_app)

    resp_health = client.get("/health")
    assert resp_health.status_code == 200
    assert resp_health.json()["service"] == "mod1_multimodal"

    resp_no_auth = client.post("/diagnose/text", json={"query": "What is overfitting?"})
    assert resp_no_auth.status_code == 401
    assert resp_no_auth.json()["error"] == "http_error"

    expired = _make_access_token(expires_delta=timedelta(minutes=-2))
    resp_expired = client.post(
        "/diagnose/text",
        headers={"Authorization": f"Bearer {expired}"},
        json={"query": "What is overfitting?"},
    )
    assert resp_expired.status_code == 401
    assert resp_expired.json()["error"] == "http_error"

    token = _make_access_token()
    resp_bad_body = client.post(
        "/diagnose/text",
        headers={"Authorization": f"Bearer {token}"},
        json={"query": "   ", "language": "e"},
    )
    assert resp_bad_body.status_code == 422
    assert resp_bad_body.json()["error"] == "validation_error"
    assert isinstance(resp_bad_body.json()["errors"], list)

    resp_ok = client.post(
        "/diagnose/text",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "query": "My model got 99% training accuracy, so more epochs always prevents overfitting right?",
            "topic": "Overfitting",
        },
    )
    assert resp_ok.status_code == 200
    parsed = DiagnosisResponse.model_validate(resp_ok.json())
    assert parsed.modality == ModalityType.TEXT
    assert parsed.user_id == "usr-learner-001"
    assert "overfitting_regularization" in parsed.result.detected_concepts
    assert len(parsed.result.misconceptions) >= 1
    assert len(parsed.result.citations) >= 1

    resp_video = client.post(
        "/diagnose/video",
        headers={"Authorization": f"Bearer {token}"},
        json={"video_uri": "s3://bucket/clip.mp4", "topic_hint": "Backpropagation"},
    )
    assert resp_video.status_code == 200
    video_parsed = DiagnosisResponse.model_validate(resp_video.json())
    assert video_parsed.modality == ModalityType.VIDEO
    assert video_parsed.result.summary
    assert len(video_parsed.result.mcqs) >= 1


# ---------------------------------------------------------------------------
# Mod 2 Baseline Transformer Smoke Tests
# ---------------------------------------------------------------------------
def test_mod2_config_and_dry_run(tmp_path: Path) -> None:
    cfg = load_config(REPO_ROOT / "services" / "mod2_transformers" / "config.json")
    assert cfg.d_model % cfg.n_heads == 0

    with pytest.raises(ValueError, match="divisible"):
        TransformerBaselineConfig(d_model=130, n_heads=4).validate()

    tok = SimpleWhitespaceTokenizer.fit(["Q: overfitting\nA: use dropout"])
    encoded = tok.encode("overfitting unknown_word", max_seq_len=8)
    assert len(encoded) == 8
    assert encoded[0] == tok.bos_id

    train_s, val_s = split_train_val([f"s{i}" for i in range(10)], val_split=0.2, seed=42)
    assert len(train_s) == 8 and len(val_s) == 2

    summary = train_baseline(cfg, dry_run=True)
    assert summary["dry_run"] is True
    assert summary["vocab_size"] > 4
    assert summary["train_examples"] > 0 and summary["val_examples"] > 0

    # Custom JSONL path smoke test
    jsonl_path = tmp_path / "mini.jsonl"
    jsonl_path.write_text(
        '{"prompt": "What is L2?", "completion": "Weight decay regularization."}\n'
        '{"prompt": "What is bias?", "completion": "Error from overly simple assumptions."}\n'
        '{"prompt": "What is recall?", "completion": "TP divided by TP plus FN."}\n',
        encoding="utf-8",
    )
    jsonl_summary = train_baseline(cfg, data_path=jsonl_path, dry_run=True)
    assert jsonl_summary["train_examples"] + jsonl_summary["val_examples"] == 3


def test_mod2_pytorch_train_if_installed(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    cfg = TransformerBaselineConfig(
        d_model=32,
        n_heads=4,
        n_layers=1,
        d_ff=64,
        max_seq_len=32,
        batch_size=4,
        epochs=1,
        device="cpu",
        output_dir=str(tmp_path / "ckpt"),
    )
    summary = train_baseline(cfg, dry_run=False)
    assert len(summary["history"]) == 1
    assert Path(summary["checkpoint_path"]).exists()


# ---------------------------------------------------------------------------
# Mod 3 RAG Ingest & Retrieval Smoke Tests
# ---------------------------------------------------------------------------
def test_mod3_ingest_chunk_and_retrieve_citations(tmp_path: Path) -> None:
    corpus_dir = REPO_ROOT / "services" / "mod3_rag" / "sample_corpus"
    docs = load_corpus_documents(corpus_dir)
    assert len(docs) >= 6

    chunks = chunk_documents(docs, chunk_size=35, overlap=10)
    assert len(chunks) > len(docs)
    assert all(c.source_id and c.title and c.text for c in chunks)

    with pytest.raises(ValueError, match="overlap"):
        chunk_documents(docs, chunk_size=20, overlap=20)

    store = LocalJsonVectorStore(tmp_path / "rag_index")
    count = store.index(chunks)
    assert count == len(chunks)
    assert store.index_path.exists()

    # Reload from disk in a fresh store instance
    reloaded = LocalJsonVectorStore(tmp_path / "rag_index")
    overfit_hits = reloaded.retrieve("How does regularization reduce overfitting?", top_k=2)
    assert len(overfit_hits) == 2
    assert all(isinstance(h, CitationRef) for h in overfit_hits)
    assert all(0.0 <= (h.score or 0.0) <= 1.0 for h in overfit_hits)
    assert "overfitting" in overfit_hits[0].source_id

    grad_hits = reloaded.retrieve("vanishing gradient sigmoid backpropagation", top_k=2)
    assert "backpropagation" in grad_hits[0].source_id

    e2e = ingest_and_retrieve(
        corpus_path=corpus_dir,
        persist_dir=tmp_path / "e2e_rag",
        query="precision recall imbalanced accuracy",
        backend="local",
        top_k=2,
    )
    assert e2e["backend"] == "local"
    assert e2e["chunks_indexed"] >= len(docs)
    assert "imbalance" in e2e["citations"][0]["source_id"]


def test_mod3_missing_optional_backend_errors_clearly(tmp_path: Path) -> None:
    for backend_name, mod_name in (("chroma", "chromadb"), ("faiss", "faiss")):
        try:
            __import__(mod_name)
        except ImportError:
            with pytest.raises(RuntimeError, match="not installed|required"):
                create_vector_store(backend_name, tmp_path / backend_name)
