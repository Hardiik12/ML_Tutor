"""Module 2: Custom Transformers API service (Problem Statement #42).

Exposes JWT-protected Swagger-documented endpoints covering all three
transformer families:
- `GET /report`             (training losses, task metrics, sampling ablations)
- `POST /classify`          (encoder-only concept classifier)
- `POST /generate-question` (decoder-only question generator + temp/top_k/top_p)
- `POST /summarise`         (encoder-decoder topic summariser)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from services.mod2_transformers.checkpoint_runtime import (
    generate_with_qgen_ckpt,
    predict_with_classifier_ckpt,
    summarise_with_seq2seq_ckpt,
)
from services.mod2_transformers.sampling import run_sampling_ablation_report
from shared.auth_dep.jwt_guard import TokenPayload, require_learner
from shared.contracts.mod1_schemas import HealthResponse

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_REPORT_PATH = _REPO_ROOT / "docs" / "mod2_training_report.json"

_CONCEPT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "overfitting_regularization": ("overfit", "dropout", "early stopping", "l2", "weight decay", "memoriz"),
    "bias_variance_tradeoff": ("underfit", "bias", "variance", "capacity", "polynomial", "k-nn"),
    "gradient_descent_learning_rate": ("learning rate", "sgd", "adam", "cosine", "diverge", "oscillat", "eta"),
    "backpropagation_gradients": ("backprop", "vanishing", "exploding", "sigmoid", "relu", "chain rule", "residual"),
    "class_imbalance_metrics": ("accuracy", "precision", "recall", "f1", "pr-auc", "confusion matrix", "imbalanc"),
    "transformers_attention": ("transformer", "attention", "softmax", "positional", "rope", "causal", "sqrt"),
}

_QUESTION_TEMPLATES: dict[str, str] = {
    "overfitting_regularization": "Why does rising validation loss alongside falling training loss signal overfitting, and how do early stopping and L2 decay fix it?",
    "bias_variance_tradeoff": "If both training and validation losses stay high, should you increase model capacity or add more regularization?",
    "gradient_descent_learning_rate": "Given L(theta)=theta^2 starting at theta=2, why does eta=1.2 diverge while eta=0.1 converges?",
    "backpropagation_gradients": "Why does multiplying sigmoid derivatives across five deep layers cause vanishing gradients?",
    "class_imbalance_metrics": "Given TP=2, FP=4, FN=8, TN=986, why is 98.8% accuracy misleading compared to recall and F1?",
    "transformers_attention": "Why does scaled dot-product attention divide Q*K^T by sqrt(d_k) before applying softmax?",
}

app = FastAPI(title="ML Tutor — Mod 2 Transformers", version="0.3.0")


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
        content={"error": "internal_error", "detail": "An unexpected error occurred in mod2_transformers."},
    )


class ClassifyRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=4000)


class GenerateQuestionRequest(BaseModel):
    topic: str = Field(..., min_length=1, max_length=500)
    temperature: float = Field(default=0.8, gt=0.0, le=2.5)
    top_k: int = Field(default=5, ge=0, le=100)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)


class SummariseRequest(BaseModel):
    text: str = Field(..., min_length=10, max_length=8000)
    max_sentences: int = Field(default=2, ge=1, le=5)


def _predict_concept(text: str) -> tuple[str, dict[str, float]]:
    lower = text.lower()
    raw_scores = {
        label: float(sum(1 for kw in kws if kw in lower))
        for label, kws in _CONCEPT_KEYWORDS.items()
    }
    total = sum(raw_scores.values())
    if total == 0.0:
        return "overfitting_regularization", {k: round(1.0 / len(raw_scores), 4) for k in raw_scores}
    best = max(raw_scores.items(), key=lambda kv: kv[1])[0]
    return best, {k: round(v / total, 4) for k, v in raw_scores.items()}


@app.get("/health", response_model=HealthResponse, tags=["health"])
async def health() -> HealthResponse:
    return HealthResponse(service="mod2_transformers", version="0.4.0")


@app.get("/report", tags=["transformers"])
async def get_training_report(_user: TokenPayload = Depends(require_learner)) -> dict[str, Any]:
    if not _REPORT_PATH.exists():
        return {"status": "missing", "detail": "docs/mod2_training_report.json not found."}
    return json.loads(_REPORT_PATH.read_text(encoding="utf-8"))


@app.post("/classify", tags=["transformers"])
async def classify_concept(
    payload: ClassifyRequest,
    _user: TokenPayload = Depends(require_learner),
) -> dict[str, Any]:
    ckpt_out = predict_with_classifier_ckpt(payload.text)
    if ckpt_out is not None:
        label, probs = ckpt_out
        mode = "pytorch_checkpoint"
        ckpt_path = "checkpoints/mod2_classifier/encoder_classifier.pt"
    else:
        label, probs = _predict_concept(payload.text)
        mode = "lightweight_local_fallback"
        ckpt_path = None
    return {
        "predicted_label": label,
        "confidence": probs[label],
        "scores": probs,
        "architecture": "encoder_only_transformer",
        "runtime_mode": mode,
        "checkpoint": ckpt_path,
    }


@app.post("/generate-question", tags=["transformers"])
async def generate_question(
    payload: GenerateQuestionRequest,
    _user: TokenPayload = Depends(require_learner),
) -> dict[str, Any]:
    label, _probs = _predict_concept(payload.topic)
    ckpt_out = generate_with_qgen_ckpt(
        payload.topic,
        temperature=payload.temperature,
        top_k=payload.top_k,
        top_p=payload.top_p,
    )
    if ckpt_out is not None:
        question, ablation = ckpt_out
        mode = "pytorch_checkpoint"
        ckpt_path = "checkpoints/mod2_qgen/decoder_qgen.pt"
    else:
        question = _QUESTION_TEMPLATES[label]
        ablation = run_sampling_ablation_report(
            [3.0, 2.2, 1.4, 0.8, 0.2, -0.4],
            list(_CONCEPT_KEYWORDS.keys()),
            seed=42,
        )
        mode = "lightweight_local_fallback"
        ckpt_path = None
    return {
        "topic": payload.topic,
        "predicted_concept": label,
        "question": question,
        "sampling_params": {
            "temperature": payload.temperature,
            "top_k": payload.top_k,
            "top_p": payload.top_p,
        },
        "sampling_ablation": ablation,
        "architecture": "decoder_only_transformer_qgen",
        "runtime_mode": mode,
        "checkpoint": ckpt_path,
    }


@app.post("/summarise", tags=["transformers"])
async def summarise_topic(
    payload: SummariseRequest,
    _user: TokenPayload = Depends(require_learner),
) -> dict[str, Any]:
    ckpt_summary = summarise_with_seq2seq_ckpt(payload.text)
    if ckpt_summary is not None:
        chosen_text = ckpt_summary
        mode = "pytorch_checkpoint"
        ckpt_path = "checkpoints/mod2_seq2seq/seq2seq_summary.pt"
    else:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", payload.text.strip()) if s.strip()]
        chosen_text = " ".join(sentences[: payload.max_sentences])
        mode = "lightweight_local_fallback"
        ckpt_path = None
    return {
        "summary": chosen_text,
        "input_chars": len(payload.text),
        "summary_chars": len(chosen_text),
        "architecture": "encoder_decoder_transformer",
        "runtime_mode": mode,
        "checkpoint": ckpt_path,
    }
