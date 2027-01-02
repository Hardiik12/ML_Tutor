"""Module 1: Multimodal Concept Diagnosis service (Problem Statement #42).

Implements Pydantic-validated handlers for all four modalities returning the
exact Problem Statement #42 JSON contracts plus consistent JSON errors
(401/403/422/500):
- Text:  { explanation, formula, worked_steps[], ... }
- Audio: { transcript, gaps[], ... }
- Video: { summary, mcqs[], ... }
- Image: { diagnosis, evidence[], suggestions[], ... }

Uses Gemini REST API when GEMINI_API_KEY is configured and falls back cleanly
to deterministic worked-math baselines when running offline/in CI.
"""

from __future__ import annotations

import json
import os
import re
import uuid
from dataclasses import dataclass
from typing import Any

import httpx
from fastapi import Depends, FastAPI, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from shared.auth_dep.jwt_guard import TokenPayload, require_learner
from shared.contracts.mod1_schemas import (
    AudioDiagnosisRequest,
    AudioDiagnosisResult,
    AudioTranscriptSegment,
    CitationRef,
    DiagnosisResponse,
    DiagnosisSeverity,
    HealthResponse,
    MCQItem,
    ModalityType,
    PlotDiagnosisRequest,
    PlotDiagnosisResult,
    PlotIssue,
    PlotType,
    TextDiagnosisRequest,
    TextDiagnosisResult,
    VideoDiagnosisRequest,
    VideoDiagnosisResult,
    VideoKeyframeNote,
)

app = FastAPI(title="ML Tutor — Mod 1 Multimodal Diagnosis", version="0.4.0")


@dataclass(frozen=True)
class _ConceptRule:
    concept: str
    keywords: tuple[str, ...]
    misconception_triggers: tuple[str, ...]
    misconception_message: str
    explanation: str
    formula: str
    worked_steps: tuple[str, ...]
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
        explanation=(
            "Overfitting happens when a model fits noise in the training data, producing a widening "
            "gap between low training loss and rising validation loss. Regularization penalizes excessive "
            "parameter magnitudes or co-adaptation so the learned function generalizes better."
        ),
        formula="L_total(w) = L_data(w) + (lambda / 2) * ||w||_2^2",
        worked_steps=(
            "1. Compare epoch curves: e.g., train_loss=0.12 while val_loss=0.68 implies generalization gap = 0.56.",
            "2. Apply L2 weight decay with lambda=0.01 and ||w||_2^2=4.0: penalty term = (0.01 / 2) * 4.0 = 0.02.",
            "3. Track val_loss each epoch and apply early stopping at the minimum validation loss epoch (plus dropout/augmentation).",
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
        explanation=(
            "Expected prediction error decomposes into squared bias, variance, and irreducible noise. "
            "Underfitting is dominated by high bias, where both training and validation errors stay high."
        ),
        formula="E[(y - f_hat(x))^2] = Bias[f_hat(x)]^2 + Var[f_hat(x)] + sigma^2",
        worked_steps=(
            "1. Suppose Bias=0.50, Var=0.10, and noise sigma^2=0.05.",
            "2. Total expected MSE = 0.50^2 + 0.10 + 0.05 = 0.25 + 0.10 + 0.05 = 0.40.",
            "3. Because Bias^2=0.25 dominates, increase model capacity or reduce excessive regularization first.",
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
        explanation=(
            "Gradient descent moves parameters opposite the loss gradient scaled by learning rate eta. "
            "If eta is too large relative to local curvature, each step overshoots the valley and loss increases."
        ),
        formula="theta_{t+1} = theta_t - eta * grad_L(theta_t)",
        worked_steps=(
            "1. Take quadratic loss L(theta) = theta^2 with gradient 2*theta, starting at theta_0 = 2.0.",
            "2. With stable eta = 0.1: theta_1 = 2.0 - 0.1 * (4.0) = 1.6 (loss drops from 4.0 to 2.56).",
            "3. With excessive eta = 1.2: theta_1 = 2.0 - 1.2 * (4.0) = -2.8 (loss jumps from 4.0 to 7.84 — diverging).",
        ),
        next_step="Sweep learning rate logarithmically (e.g., 1e-4 to 1e-2) and consider warmup with cosine decay.",
        severity=DiagnosisSeverity.HIGH,
        source_id="ml_concepts.md#gradient-descent-and-optimization",
        source_title="ML Concepts: Gradient Descent & Optimization",
        snippet="Too large a learning rate overshoots minima and diverges; too small a rate stalls progress.",
    ),
    _ConceptRule(
        concept="backpropagation_gradients",
        keywords=("backprop", "backpropagation", "vanishing gradient", "exploding gradient", "chain rule", "relu", "sigmoid"),
        misconception_triggers=("backprop updates weights directly", "sigmoid never saturates"),
        misconception_message=(
            "Backpropagation computes gradients via the chain rule; the optimizer performs parameter updates. "
            "Saturating activations like sigmoid can cause vanishing gradients in deep networks."
        ),
        explanation=(
            "Backpropagation multiplies local derivatives backward through layers via the chain rule. "
            "Saturating activations such as sigmoid have max derivative 0.25, shrinking deep gradients exponentially."
        ),
        formula="dL/dx_0 = dL/dy * prod_{l=1}^{L} (dy_l / dy_{l-1}),  sigma'(z) = sigma(z) * (1 - sigma(z))",
        worked_steps=(
            "1. At z = 0, sigmoid sigma(0) = 0.5, so max derivative sigma'(0) = 0.5 * 0.5 = 0.25.",
            "2. Across 5 layers with local derivative 0.25 each: 0.25^5 = 0.000977 (~0.1% of original signal).",
            "3. Use ReLU/GELU, LayerNorm, residual skip connections, and gradient clipping to stabilize gradient flow.",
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
        explanation=(
            "When one class dominates, accuracy rewards trivial majority predictions. Precision, Recall, "
            "F1-score, and the confusion matrix reveal false positives and missed minority positives."
        ),
        formula="Precision = TP / (TP + FP),  Recall = TP / (TP + FN),  F1 = 2 * P * R / (P + R)",
        worked_steps=(
            "1. Example confusion matrix (1000 samples, 10 positive): TP=2, FN=8, FP=4, TN=986.",
            "2. Accuracy = (2 + 986) / 1000 = 98.8% (looks high!), while Recall = 2 / (2 + 8) = 20.0%.",
            "3. Precision = 2 / (2 + 4) = 33.3%, F1 = 2 * 0.333 * 0.200 / (0.333 + 0.200) = 25.0%.",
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
        explanation=(
            "Scaled dot-product attention scores every query-key pair and divides by sqrt(d_k) before softmax "
            "to keep logit variance stable and avoid tiny saturated gradients."
        ),
        formula="Attention(Q, K, V) = softmax((Q * K^T) / sqrt(d_k)) * V",
        worked_steps=(
            "1. Suppose d_k = 64, so sqrt(d_k) = 8.",
            "2. If raw dot products are [8, 0], scaling gives [1.0, 0.0].",
            "3. softmax([1.0, 0.0]) ≈ [0.731, 0.269] instead of overly sharp [0.9997, 0.0003], preserving healthy gradients.",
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


async def _try_gemini_json(prompt: str) -> dict[str, Any] | None:
    """Optional live Gemini API JSON helper (active when GEMINI_API_KEY is set)."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None
    model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash").strip()
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.post(
                url,
                params={"key": api_key},
                json={
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {"responseMimeType": "application/json"},
                },
            )
            if resp.status_code != 200:
                return None
            parts = (resp.json().get("candidates") or [{}])[0].get("content", {}).get("parts") or []
            raw_text = "".join(str(p.get("text", "")) for p in parts).strip()
            return json.loads(raw_text) if raw_text else None
    except (httpx.RequestError, ValueError, KeyError, IndexError):
        return None


# ---------------------------------------------------------------------------
# Baseline Worked-Math Pipelines
# ---------------------------------------------------------------------------
def run_baseline_text_diagnosis(payload: TextDiagnosisRequest) -> TextDiagnosisResult:
    """Return validated TextDiagnosisResult including explanation, formula, and worked_steps[]."""
    combined_text = " ".join(part for part in (payload.topic, payload.query, payload.context) if part).lower()

    matched_rules: list[_ConceptRule] = []
    misconceptions: list[str] = []
    next_steps: list[str] = []
    citations: list[CitationRef] = []
    max_severity = DiagnosisSeverity.INFO

    for rule in _BASELINE_RULES:
        keyword_match = any(kw in combined_text for kw in rule.keywords)
        trigger_match = any(trig in combined_text for trig in rule.misconception_triggers)
        if not (keyword_match or trigger_match):
            continue
        matched_rules.append(rule)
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

    if not matched_rules:
        msg = (
            "No specific rubric rule matched this query yet. Include ML concepts such as "
            "overfitting, bias-variance, learning rate, backpropagation, confusion matrix/F1, or attention."
        )
        return TextDiagnosisResult(
            explanation=msg,
            formula="y_hat = f(x; theta)",
            worked_steps=[
                "1. Identify the model family, objective/loss function, and evaluation metric.",
                "2. Compare training vs. validation behavior to isolate bias (underfitting) or variance (overfitting).",
                "3. Ask again with specific metrics or curve observations for a worked numeric step-through.",
            ],
            summary=msg,
            detected_concepts=["general_ml_query"],
            misconceptions=[],
            recommended_next_steps=[
                "State the model, metric, and observed symptom (e.g., train vs. validation gap).",
                "Query Module 3 RAG for cited lecture notes.",
            ],
            severity=DiagnosisSeverity.INFO,
            confidence=0.35,
            citations=[],
        )

    primary = matched_rules[0]
    detected_concepts = [r.concept for r in matched_rules]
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

    explanation = primary.explanation
    if misconceptions:
        explanation = f"{misconceptions[0]} {explanation}"

    return TextDiagnosisResult(
        explanation=explanation,
        formula=primary.formula,
        worked_steps=list(primary.worked_steps),
        summary=summary,
        detected_concepts=detected_concepts,
        misconceptions=misconceptions,
        recommended_next_steps=next_steps,
        severity=max_severity,
        confidence=confidence,
        citations=citations,
    )


def _split_transcript_segments(
    transcript: str,
    duration_seconds: float | None,
) -> list[AudioTranscriptSegment]:
    parts = [part.strip() for part in re.split(r"(?<=[.!?])\s+", transcript.strip()) if part.strip()]
    if not parts:
        return []
    word_counts = [max(1, len(part.split())) for part in parts]
    total_words = sum(word_counts)
    total_duration = duration_seconds if duration_seconds is not None else max(1.0, total_words * 0.4)

    segments: list[AudioTranscriptSegment] = []
    cursor = 0.0
    for part, words in zip(parts, word_counts):
        end_sec = min(total_duration, cursor + total_duration * (words / total_words))
        segments.append(
            AudioTranscriptSegment(
                start_sec=round(cursor, 2),
                end_sec=round(end_sec, 2),
                text=part,
                confidence=0.85,
            )
        )
        cursor = end_sec
    return segments


def run_baseline_audio_diagnosis(payload: AudioDiagnosisRequest) -> AudioDiagnosisResult:
    provided_transcript = (payload.transcript or "").strip()
    if not provided_transcript:
        gaps = ["ASR transcription pending: supply 'transcript' or enable the Whisper worker."]
        detected_concepts: list[str] = []
        misconceptions: list[str] = []
        citations: list[CitationRef] = []
        severity = DiagnosisSeverity.INFO
        confidence = 0.2

        if payload.topic_hint:
            hint_result = run_baseline_text_diagnosis(
                TextDiagnosisRequest(query=payload.topic_hint, topic=payload.topic_hint, language=payload.language)
            )
            detected_concepts = hint_result.detected_concepts
            misconceptions = hint_result.misconceptions
            citations = hint_result.citations
            severity = hint_result.severity
            gaps.extend(hint_result.recommended_next_steps)

        return AudioDiagnosisResult(
            transcript=f"[ASR pending] No transcript available yet for '{payload.audio_uri}' ({payload.mime_type}).",
            segments=[],
            gaps=gaps,
            summary=(
                "Audio request validated, but ASR transcription is not yet connected; "
                "provide a transcript or attach the Whisper worker for spoken-concept analysis."
            ),
            detected_concepts=detected_concepts,
            misconceptions=misconceptions,
            severity=severity,
            confidence=confidence,
            citations=citations,
        )

    text_result = run_baseline_text_diagnosis(
        TextDiagnosisRequest(query=provided_transcript, topic=payload.topic_hint, language=payload.language)
    )
    segments = _split_transcript_segments(provided_transcript, payload.duration_seconds)

    gaps: list[str] = []
    if text_result.misconceptions:
        gaps.extend(text_result.misconceptions)
    if text_result.recommended_next_steps:
        gaps.extend(text_result.recommended_next_steps)
    if not gaps:
        gaps.append("No rubric ML concept gap detected; provide concrete model and metric details.")

    return AudioDiagnosisResult(
        transcript=provided_transcript,
        segments=segments,
        gaps=gaps,
        summary=text_result.summary,
        detected_concepts=text_result.detected_concepts,
        misconceptions=text_result.misconceptions,
        severity=text_result.severity,
        confidence=text_result.confidence,
        citations=text_result.citations,
    )


def run_baseline_video_diagnosis(payload: VideoDiagnosisRequest) -> VideoDiagnosisResult:
    """Return validated VideoDiagnosisResult with `summary` and `mcqs[]`."""
    topic = (payload.topic_hint or "Machine Learning Fundamentals").strip()
    text_result = run_baseline_text_diagnosis(TextDiagnosisRequest(query=topic, topic=topic))
    primary_concept = text_result.detected_concepts[0] if text_result.detected_concepts else "general_ml"

    summary = (
        f"Lecture video '{payload.video_uri}' ({payload.mime_type}, sample_fps={payload.sample_fps}) "
        f"mapped to topic '{topic}'. {text_result.explanation}"
    )
    mcqs = [
        MCQItem(
            question=f"Which diagnostic step best verifies understanding of {topic}?",
            options=[
                "Check only training accuracy after the final epoch",
                "Compare training vs. validation metrics and inspect the underlying equation",
                "Remove the validation split to maximize training data",
                "Ignore learning curves and keep default hyperparameters",
            ],
            answer_index=1,
            explanation=text_result.recommended_next_steps[0] if text_result.recommended_next_steps else text_result.explanation,
        ),
        MCQItem(
            question=f"Which formula is most closely associated with {primary_concept.replace('_', ' ')}?",
            options=[
                text_result.formula or "y_hat = f(x; theta)",
                "a^2 + b^2 = c^2",
                "F = m * a",
                "PV = nRT",
            ],
            answer_index=0,
            explanation=f"Core formula reviewed in {topic}: {text_result.formula or 'y_hat = f(x; theta)'}.",
        ),
    ]
    keyframes = [
        VideoKeyframeNote(
            timestamp_sec=0.0,
            caption=f"Opening slide introducing {topic} (keyframe extraction baseline).",
            detected_equations=[text_result.formula] if text_result.formula else [],
        )
    ]

    return VideoDiagnosisResult(
        transcript=None if not payload.include_audio_transcript else f"[Baseline note] Video ASR worker pending for {payload.video_uri}.",
        keyframes=keyframes,
        summary=summary,
        mcqs=mcqs,
        detected_concepts=text_result.detected_concepts,
        misconceptions=text_result.misconceptions,
        severity=text_result.severity,
        confidence=0.55 if text_result.detected_concepts != ["general_ml_query"] else 0.3,
        citations=text_result.citations,
    )


def run_baseline_plot_diagnosis(payload: PlotDiagnosisRequest) -> PlotDiagnosisResult:
    """Interpret loss curves / confusion matrices returning `diagnosis`, `evidence[]`, `suggestions[]`."""
    ctx = payload.metrics_context or {}
    hint = payload.plot_type_hint or PlotType.OTHER
    question = (payload.learner_question or "").lower()

    detected_type = hint
    if detected_type == PlotType.OTHER:
        if any(k in ctx for k in ("train_loss", "val_loss")) or "loss" in question:
            detected_type = PlotType.LOSS_CURVE
        elif any(k in ctx for k in ("tp", "fp", "fn", "tn")) or "confusion" in question:
            detected_type = PlotType.CONFUSION_MATRIX

    evidence: list[str] = []
    suggestions: list[str] = []
    issues: list[PlotIssue] = []
    citations: list[CitationRef] = []

    if detected_type == PlotType.CONFUSION_MATRIX and all(k in ctx for k in ("tp", "fp", "fn", "tn")):
        tp, fp, fn, tn = (int(ctx["tp"]), int(ctx["fp"]), int(ctx["fn"]), int(ctx["tn"]))
        total = max(1, tp + fp + fn + tn)
        accuracy = (tp + tn) / total
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        evidence.extend(
            [
                f"TP={tp}, FP={fp}, FN={fn}, TN={tn} (N={total}).",
                f"Accuracy={accuracy:.3f}, Precision={precision:.3f}, Recall={recall:.3f}, F1={f1:.3f}.",
            ]
        )
        if recall < 0.6 and accuracy >= 0.85:
            diagnosis = "Class imbalance masking weak minority-class recall"
            issues.append(
                PlotIssue(
                    label="class_imbalance",
                    description="High accuracy hides low recall on the positive class.",
                    severity=DiagnosisSeverity.HIGH,
                    evidence_region="false_negative_cell",
                    suggested_fix="Lower decision threshold, apply class weights, and track PR-AUC/F1.",
                )
            )
            suggestions.extend(
                [
                    "Track Precision-Recall AUC and F1 instead of raw accuracy.",
                    "Inspect false negatives and tune the classification probability threshold.",
                ]
            )
        else:
            diagnosis = f"Balanced confusion matrix profile (Precision={precision:.2f}, Recall={recall:.2f}, F1={f1:.2f})"
            suggestions.append("Continue monitoring per-class recall across validation folds.")
        citations.append(
            CitationRef(
                source_id="ml_concepts.md#evaluation-metrics-and-imbalance",
                title="ML Concepts: Evaluation Metrics & Class Imbalance",
                snippet="For skewed classes, prefer Precision-Recall curves, F1-score, and per-class recall over raw accuracy.",
                score=0.92,
            )
        )
        confidence = 0.88
    elif detected_type in {PlotType.LOSS_CURVE, PlotType.LEARNING_CURVE} and "train_loss" in ctx and "val_loss" in ctx:
        tr = float(ctx["train_loss"])
        va = float(ctx["val_loss"])
        gap = va - tr
        evidence.extend([f"train_loss={tr:.4f}, val_loss={va:.4f}, generalization_gap={gap:+.4f}."])
        if gap > 0.2:
            diagnosis = "Overfitting (generalization gap between training and validation loss)"
            issues.append(
                PlotIssue(
                    label="overfitting",
                    description="Validation loss significantly exceeds training loss.",
                    severity=DiagnosisSeverity.HIGH,
                    evidence_region="late_epochs",
                    suggested_fix="Enable early stopping, add dropout/L2 weight decay, or augment data.",
                )
            )
            suggestions.extend(
                [
                    "Restore the checkpoint from the minimum validation-loss epoch (early stopping).",
                    "Add L2 weight decay, dropout, or additional diverse training samples.",
                ]
            )
        elif tr > 0.8 and va > 0.8:
            diagnosis = "Underfitting (both training and validation loss remain high)"
            issues.append(
                PlotIssue(
                    label="underfitting",
                    description="Model lacks capacity or training signal to reduce training loss.",
                    severity=DiagnosisSeverity.MEDIUM,
                    evidence_region="full_curve",
                    suggested_fix="Increase model capacity, improve features, or relax regularization.",
                )
            )
            suggestions.extend(
                [
                    "Reduce excessive regularization/dropout or increase model capacity.",
                    "Verify learning rate and feature normalization.",
                ]
            )
        else:
            diagnosis = "Healthy convergence trend (small generalization gap)"
            suggestions.append("Run k-fold or multi-seed confirmation before finalizing hyperparameters.")
        citations.append(
            CitationRef(
                source_id="ml_concepts.md#overfitting-and-regularization",
                title="ML Concepts: Overfitting & Regularization",
                snippet="Monitor validation loss alongside training loss; use early stopping, L2 regularization, or dropout to reduce variance.",
                score=0.9,
            )
        )
        confidence = 0.86
    else:
        diagnosis = (
            f"Visual plot '{payload.image_uri}' accepted ({detected_type.value}); "
            "attach vision API key (GEMINI_API_KEY) or structured metrics_context for quantitative diagnosis."
        )
        evidence.append(f"Image URI validated: {payload.image_uri} ({payload.mime_type}).")
        suggestions.extend(
            [
                "Supply metrics_context (train_loss/val_loss or tp/fp/fn/tn) for exact worked calculations.",
                "Set GEMINI_API_KEY on mod1_multimodal for live visual curve inspection.",
            ]
        )
        confidence = 0.35

    return PlotDiagnosisResult(
        detected_plot_type=detected_type,
        diagnosis=diagnosis,
        evidence=evidence,
        suggestions=suggestions,
        summary=diagnosis,
        issues=issues,
        recommended_next_steps=list(suggestions),
        confidence=confidence,
        citations=citations,
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/health", response_model=HealthResponse, tags=["health"])
async def health() -> HealthResponse:
    return HealthResponse(service="mod1_multimodal", version="0.4.0")


@app.post("/diagnose/text", response_model=DiagnosisResponse, tags=["diagnosis"])
async def diagnose_text(
    payload: TextDiagnosisRequest,
    user: TokenPayload = Depends(require_learner),
) -> DiagnosisResponse:
    result = run_baseline_text_diagnosis(payload)
    live = await _try_gemini_json(
        "Return strict JSON with keys explanation (str), formula (str), worked_steps (list[str]) "
        f"teaching this ML question with worked maths:\nQuestion: {payload.query}\nTopic: {payload.topic or ''}"
    )
    if live and isinstance(live.get("explanation"), str) and isinstance(live.get("worked_steps"), list):
        result = result.model_copy(
            update={
                "explanation": live["explanation"],
                "formula": str(live.get("formula") or result.formula or ""),
                "worked_steps": [str(s) for s in live["worked_steps"]],
                "summary": live["explanation"][:200],
            }
        )
    return DiagnosisResponse(
        request_id=f"diag-{uuid.uuid4().hex[:12]}",
        modality=ModalityType.TEXT,
        user_id=user.sub,
        result=result,
    )


@app.post("/diagnose/audio", response_model=DiagnosisResponse, tags=["diagnosis"])
async def diagnose_audio(
    payload: AudioDiagnosisRequest,
    user: TokenPayload = Depends(require_learner),
) -> DiagnosisResponse:
    result = run_baseline_audio_diagnosis(payload)
    if payload.transcript:
        live = await _try_gemini_json(
            "Return strict JSON with keys transcript (str) and gaps (list[str]) identifying "
            f"ML concept gaps in this spoken transcript:\n{payload.transcript}"
        )
        if live and isinstance(live.get("transcript"), str) and isinstance(live.get("gaps"), list):
            result = result.model_copy(
                update={
                    "transcript": live["transcript"],
                    "gaps": [str(g) for g in live["gaps"]],
                }
            )
    return DiagnosisResponse(
        request_id=f"diag-{uuid.uuid4().hex[:12]}",
        modality=ModalityType.AUDIO,
        user_id=user.sub,
        result=result,
    )


@app.post("/diagnose/video", response_model=DiagnosisResponse, tags=["diagnosis"])
async def diagnose_video(
    payload: VideoDiagnosisRequest,
    user: TokenPayload = Depends(require_learner),
) -> DiagnosisResponse:
    result = run_baseline_video_diagnosis(payload)
    live = await _try_gemini_json(
        "Return strict JSON with keys summary (str) and mcqs (list of {question, options, answer_index, explanation}) "
        f"for an ML lecture on topic: {payload.topic_hint or payload.video_uri}"
    )
    if live and isinstance(live.get("summary"), str) and isinstance(live.get("mcqs"), list):
        try:
            validated_mcqs = [MCQItem.model_validate(item) for item in live["mcqs"]]
            if validated_mcqs:
                result = result.model_copy(update={"summary": live["summary"], "mcqs": validated_mcqs})
        except Exception:
            pass
    return DiagnosisResponse(
        request_id=f"diag-{uuid.uuid4().hex[:12]}",
        modality=ModalityType.VIDEO,
        user_id=user.sub,
        result=result,
    )


@app.post("/diagnose/plot", response_model=DiagnosisResponse, tags=["diagnosis"])
async def diagnose_plot(
    payload: PlotDiagnosisRequest,
    user: TokenPayload = Depends(require_learner),
) -> DiagnosisResponse:
    result = run_baseline_plot_diagnosis(payload)
    live = await _try_gemini_json(
        "Return strict JSON with keys diagnosis (str), evidence (list[str]), suggestions (list[str]) "
        f"interpreting an ML {result.detected_plot_type.value} plot.\n"
        f"Metrics context: {json.dumps(payload.metrics_context or {})}\nQuestion: {payload.learner_question or ''}"
    )
    if (
        live
        and isinstance(live.get("diagnosis"), str)
        and isinstance(live.get("evidence"), list)
        and isinstance(live.get("suggestions"), list)
    ):
        result = result.model_copy(
            update={
                "diagnosis": live["diagnosis"],
                "evidence": [str(e) for e in live["evidence"]],
                "suggestions": [str(s) for s in live["suggestions"]],
                "summary": live["diagnosis"],
                "recommended_next_steps": [str(s) for s in live["suggestions"]],
            }
        )
    return DiagnosisResponse(
        request_id=f"diag-{uuid.uuid4().hex[:12]}",
        modality=ModalityType.PLOT,
        user_id=user.sub,
        result=result,
    )
