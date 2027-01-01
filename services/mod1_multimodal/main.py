"""Module 1: Multimodal Concept Diagnosis service (Review-1 baseline).

Implements a Pydantic-validated `POST /diagnose/text` baseline endpoint with
consistent JSON error handling. Audio, video, and plot endpoints remain wired
to shared schemas and return HTTP 501 until multimodal models are integrated.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from shared.auth_dep.jwt_guard import TokenPayload, require_learner
from shared.contracts.mod1_schemas import (
    AudioDiagnosisRequest,
    CitationRef,
    DiagnosisResponse,
    DiagnosisSeverity,
    HealthResponse,
    ModalityType,
    PlotDiagnosisRequest,
    TextDiagnosisRequest,
    TextDiagnosisResult,
    VideoDiagnosisRequest,
)

app = FastAPI(title="ML Tutor — Mod 1 Multimodal Diagnosis", version="0.2.0")


@dataclass(frozen=True)
class _ConceptRule:
    concept: str
    keywords: tuple[str, ...]
    misconception_triggers: tuple[str, ...]
    misconception_message: str
    next_step: str
    severity: DiagnosisSeverity
    source_id: str
    source_title: str
    snippet: str


_BASELINE_RULES: tuple[_ConceptRule, ...] = (
    _ConceptRule(
        concept="overfitting_regularization",
        keywords=("overfit", "overfitting", "variance", "memoriz", "regulariz", "dropout", "l2", "weight decay"),
        misconception_triggers=(
            "more epochs always",
            "training accuracy is enough",
            "ignore validation loss",
            "bigger model always better",
        ),
        misconception_message=(
            "High training accuracy or additional epochs do not prevent overfitting; "
            "rising validation loss signals memorization rather than generalization."
        ),
        next_step="Compare train vs. validation loss curves and apply early stopping, L2 decay, dropout, or more data.",
        severity=DiagnosisSeverity.MEDIUM,
        source_id="ml_concepts.md#overfitting-and-regularization",
        source_title="ML Concepts: Overfitting & Regularization",
        snippet="Monitor validation loss alongside training loss; use early stopping, L2 regularization, or dropout to reduce variance.",
    ),
    _ConceptRule(
        concept="bias_variance_tradeoff",
        keywords=("underfit", "underfitting", "bias", "bias-variance", "capacity"),
        misconception_triggers=("regularization fixes underfitting", "add dropout when underfitting"),
        misconception_message=(
            "Stronger regularization increases bias and typically worsens underfitting; "
            "underfitting needs higher model capacity, better features, or longer training."
        ),
        next_step="Reduce excessive regularization or inspect whether features capture the underlying signal.",
        severity=DiagnosisSeverity.MEDIUM,
        source_id="ml_concepts.md#bias-variance-tradeoff",
        source_title="ML Concepts: Bias-Variance Tradeoff",
        snippet="High bias (underfitting) yields poor train and validation scores; increase capacity or relax regularization.",
    ),
    _ConceptRule(
        concept="gradient_descent_learning_rate",
        keywords=("learning rate", "gradient descent", "sgd", "adam", "step size", "diverge", "oscillat"),
        misconception_triggers=("larger learning rate always faster", "learning rate does not matter"),
        misconception_message=(
            "An excessively large learning rate causes loss oscillation or divergence instead of faster convergence."
        ),
        next_step="Sweep learning rate logarithmically (e.g., 1e-4 to 1e-2) and consider warmup with cosine decay.",
        severity=DiagnosisSeverity.HIGH,
        source_id="ml_concepts.md#gradient-descent-and-optimization",
        source_title="ML Concepts: Gradient Descent & Optimization",
        snippet="Too large a learning rate overshoots minima and diverges; too small a rate stalls progress.",
    ),
    _ConceptRule(
        concept="backpropagation_gradients",
        keywords=("backprop", "backpropagation", "vanishing gradient", "exploding gradient", "chain rule", "relu"),
        misconception_triggers=("backprop updates weights directly", "sigmoid never saturates"),
        misconception_message=(
            "Backpropagation computes gradients via the chain rule; the optimizer performs parameter updates. "
            "Saturating activations like sigmoid can cause vanishing gradients in deep networks."
        ),
        next_step="Trace gradient magnitudes per layer and compare ReLU/GELU, residual connections, and gradient clipping.",
        severity=DiagnosisSeverity.MEDIUM,
        source_id="ml_concepts.md#backpropagation-and-gradient-flow",
        source_title="ML Concepts: Backpropagation & Gradient Flow",
        snippet="Use residual connections, normalization, and non-saturating activations to stabilize gradient flow.",
    ),
    _ConceptRule(
        concept="class_imbalance_metrics",
        keywords=("accuracy", "precision", "recall", "f1", "roc", "imbalanc", "confusion matrix"),
        misconception_triggers=("accuracy is best for imbalanced", "99% accuracy means good model"),
        misconception_message=(
            "Raw accuracy can be misleading on imbalanced datasets because predicting the majority class yields a high score."
        ),
        next_step="Evaluate Precision, Recall, F1-score, and PR-AUC alongside the confusion matrix.",
        severity=DiagnosisSeverity.HIGH,
        source_id="ml_concepts.md#evaluation-metrics-and-imbalance",
        source_title="ML Concepts: Evaluation Metrics & Class Imbalance",
        snippet="For skewed classes, prefer Precision-Recall curves, F1-score, and per-class recall over raw accuracy.",
    ),
    _ConceptRule(
        concept="transformers_attention",
        keywords=("transformer", "attention", "self-attention", "query", "key", "value", "positional"),
        misconception_triggers=("self-attention knows token order", "no positional encoding needed"),
        misconception_message=(
            "Self-attention is permutation-equivariant by itself; positional encodings or RoPE are required to encode token order."
        ),
        next_step="Review scaled dot-product attention (QK^T / sqrt(d_k)) and how positional embeddings preserve sequence order.",
        severity=DiagnosisSeverity.MEDIUM,
        source_id="ml_concepts.md#transformers-and-self-attention",
        source_title="ML Concepts: Transformers & Self-Attention",
        snippet="Transformers combine scaled dot-product self-attention with positional encodings to model ordered token context.",
    ),
)

_SEVERITY_RANK = {
    DiagnosisSeverity.INFO: 0,
    DiagnosisSeverity.LOW: 1,
    DiagnosisSeverity.MEDIUM: 2,
    DiagnosisSeverity.HIGH: 3,
}


# ---------------------------------------------------------------------------
# JSON Error Handlers
# ---------------------------------------------------------------------------
@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": "http_error", "detail": exc.detail},
        headers=getattr(exc, "headers", None),
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={
            "error": "validation_error",
            "detail": "Request payload failed Pydantic validation.",
            "errors": jsonable_encoder(exc.errors()),
        },
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request: Request, _exc: Exception) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "internal_error",
            "detail": "An unexpected error occurred in mod1_multimodal.",
        },
    )


# ---------------------------------------------------------------------------
# Baseline Text Diagnosis Logic (Review-1 Heuristic Pipeline)
# ---------------------------------------------------------------------------
def run_baseline_text_diagnosis(payload: TextDiagnosisRequest) -> TextDiagnosisResult:
    """Produce a deterministic, schema-valid diagnosis for Review-1 testing.

    Replaced/augmented by Mod 2 Transformer + Mod 3 RAG inference in later reviews.
    """
    combined_text = " ".join(part for part in (payload.topic, payload.query, payload.context) if part).lower()

    detected_concepts: list[str] = []
    misconceptions: list[str] = []
    next_steps: list[str] = []
    citations: list[CitationRef] = []
    max_severity = DiagnosisSeverity.INFO

    for rule in _BASELINE_RULES:
        keyword_match = any(kw in combined_text for kw in rule.keywords)
        trigger_match = any(trig in combined_text for trig in rule.misconception_triggers)
        if not (keyword_match or trigger_match):
            continue

        detected_concepts.append(rule.concept)
        next_steps.append(rule.next_step)
        citations.append(
            CitationRef(
                source_id=rule.source_id,
                title=rule.source_title,
                snippet=rule.snippet,
                score=0.9 if trigger_match else 0.72,
            )
        )
        if trigger_match:
            misconceptions.append(rule.misconception_message)
            if _SEVERITY_RANK[rule.severity] > _SEVERITY_RANK[max_severity]:
                max_severity = rule.severity

    if not detected_concepts:
        return TextDiagnosisResult(
            summary=(
                "Baseline diagnosis received your ML question, but no specific rubric concept rule matched. "
                "Include terms such as overfitting, learning rate, backpropagation, metrics, or attention for targeted hints."
            ),
            detected_concepts=["general_ml_query"],
            misconceptions=[],
            recommended_next_steps=[
                "State the model, metric, and observed symptom (e.g., train vs. validation gap).",
                "Query Module 3 RAG for cited lecture notes once indexed.",
            ],
            severity=DiagnosisSeverity.INFO,
            confidence=0.35,
            citations=[],
        )

    if misconceptions:
        summary = (
            f"Baseline diagnostic flagged {len(misconceptions)} potential misconception(s) "
            f"across: {', '.join(detected_concepts)}."
        )
        confidence = 0.8
    else:
        summary = (
            f"Identified ML concept(s): {', '.join(detected_concepts)}. "
            "No common misconception phrase triggered by baseline rules."
        )
        if _SEVERITY_RANK[max_severity] < _SEVERITY_RANK[DiagnosisSeverity.LOW]:
            max_severity = DiagnosisSeverity.LOW
        confidence = 0.65

    return TextDiagnosisResult(
        summary=summary,
        detected_concepts=detected_concepts,
        misconceptions=misconceptions,
        recommended_next_steps=next_steps,
        severity=max_severity,
        confidence=confidence,
        citations=citations,
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/health", response_model=HealthResponse, tags=["health"])
async def health() -> HealthResponse:
    return HealthResponse(service="mod1_multimodal", version="0.2.0")


@app.post("/diagnose/text", response_model=DiagnosisResponse, tags=["diagnosis"])
async def diagnose_text(
    payload: TextDiagnosisRequest,
    user: TokenPayload = Depends(require_learner),
) -> DiagnosisResponse:
    result = run_baseline_text_diagnosis(payload)
    return DiagnosisResponse(
        request_id=f"diag-{uuid.uuid4().hex[:12]}",
        modality=ModalityType.TEXT,
        user_id=user.sub,
        result=result,
    )


@app.post("/diagnose/audio", tags=["diagnosis"])
async def diagnose_audio(
    payload: AudioDiagnosisRequest,
    user: TokenPayload = Depends(require_learner),
) -> None:
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail=f"Audio diagnosis model not yet implemented (user={user.sub}).",
    )


@app.post("/diagnose/video", tags=["diagnosis"])
async def diagnose_video(
    payload: VideoDiagnosisRequest,
    user: TokenPayload = Depends(require_learner),
) -> None:
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail=f"Video diagnosis model not yet implemented (user={user.sub}).",
    )


@app.post("/diagnose/plot", tags=["diagnosis"])
async def diagnose_plot(
    payload: PlotDiagnosisRequest,
    user: TokenPayload = Depends(require_learner),
) -> None:
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail=f"Plot diagnosis model not yet implemented (user={user.sub}).",
    )
