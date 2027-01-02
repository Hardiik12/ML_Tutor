"""Pydantic v2 contracts for Module 1 (Multimodal Concept Diagnosis).

Covers text, audio, video, and plot diagnosis request/response payloads.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator


class ModalityType(str, Enum):
    """Supported diagnostic input modalities."""

    TEXT = "text"
    AUDIO = "audio"
    VIDEO = "video"
    PLOT = "plot"


class DiagnosisSeverity(str, Enum):
    """Severity of a detected misconception or diagnostic finding."""

    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class PlotType(str, Enum):
    """Supported ML diagnostic plot categories."""

    LOSS_CURVE = "loss_curve"
    LEARNING_CURVE = "learning_curve"
    CONFUSION_MATRIX = "confusion_matrix"
    ROC_CURVE = "roc_curve"
    PR_CURVE = "pr_curve"
    RESIDUAL_PLOT = "residual_plot"
    SCATTER_DECISION_BOUNDARY = "scatter_decision_boundary"
    OTHER = "other"


class HealthResponse(BaseModel):
    """Standard health-check payload returned by every service."""

    status: Literal["ok", "degraded"] = "ok"
    service: str
    version: str = "0.1.0"
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class CitationRef(BaseModel):
    """Reference linking a diagnosis to supporting course or RAG material."""

    source_id: str = Field(..., min_length=1)
    title: str | None = None
    url: HttpUrl | None = None
    snippet: str | None = None
    score: float | None = Field(default=None, ge=0.0, le=1.0)


# ---------------------------------------------------------------------------
# Text Diagnosis
# ---------------------------------------------------------------------------
class TextDiagnosisRequest(BaseModel):
    """Learner text submission for misconception/concept diagnosis."""

    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(..., min_length=1, max_length=8000)
    topic: str | None = Field(default=None, max_length=200)
    context: str | None = Field(default=None, max_length=4000)
    language: str = Field(default="en", min_length=2, max_length=16)


class TextDiagnosisResult(BaseModel):
    """Structured result for text-based concept diagnosis.

    Includes Problem Statement #42 required keys: `explanation`, `formula`, `worked_steps[]`.
    """

    modality: Literal[ModalityType.TEXT] = ModalityType.TEXT
    explanation: str = ""
    formula: str | None = None
    worked_steps: list[str] = Field(default_factory=list)
    summary: str
    detected_concepts: list[str] = Field(default_factory=list)
    misconceptions: list[str] = Field(default_factory=list)
    recommended_next_steps: list[str] = Field(default_factory=list)
    severity: DiagnosisSeverity = DiagnosisSeverity.INFO
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    citations: list[CitationRef] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Audio Diagnosis
# ---------------------------------------------------------------------------
class AudioDiagnosisRequest(BaseModel):
    """Audio input metadata for spoken explanation diagnosis."""

    model_config = ConfigDict(str_strip_whitespace=True)

    audio_uri: str = Field(..., min_length=1, description="Object-storage URI or upload key.")
    mime_type: str = Field(default="audio/wav", examples=["audio/wav", "audio/mpeg", "audio/webm"])
    duration_seconds: float | None = Field(default=None, gt=0.0)
    language: str = Field(default="en", min_length=2, max_length=16)
    topic_hint: str | None = Field(default=None, max_length=200)
    transcript: str | None = Field(
        default=None,
        max_length=8000,
        description="Optional pre-transcribed explanation text when ASR is bypassed.",
    )

    @field_validator("mime_type")
    @classmethod
    def _validate_audio_mime_type(cls, value: str) -> str:
        normalized = value.strip().lower()
        if not normalized.startswith("audio/"):
            raise ValueError("mime_type must start with 'audio/'.")
        return normalized


class AudioTranscriptSegment(BaseModel):
    """Time-aligned transcript segment from speech-to-text."""

    start_sec: float = Field(..., ge=0.0)
    end_sec: float = Field(..., ge=0.0)
    text: str
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class AudioDiagnosisResult(BaseModel):
    """Structured result for audio-based concept diagnosis."""

    modality: Literal[ModalityType.AUDIO] = ModalityType.AUDIO
    transcript: str
    segments: list[AudioTranscriptSegment] = Field(default_factory=list)
    gaps: list[str] = Field(
        default_factory=list,
        description="Identified conceptual or missing-evidence gaps from the audio explanation.",
    )
    summary: str
    detected_concepts: list[str] = Field(default_factory=list)
    misconceptions: list[str] = Field(default_factory=list)
    severity: DiagnosisSeverity = DiagnosisSeverity.INFO
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    citations: list[CitationRef] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Video Diagnosis
# ---------------------------------------------------------------------------
class VideoDiagnosisRequest(BaseModel):
    """Video input metadata for whiteboard/lecture/screen explanation diagnosis."""

    video_uri: str = Field(..., min_length=1, description="Object-storage URI or upload key.")
    mime_type: str = Field(default="video/mp4", examples=["video/mp4", "video/webm"])
    duration_seconds: float | None = Field(default=None, gt=0.0)
    sample_fps: float = Field(default=0.5, gt=0.0, le=5.0)
    include_audio_transcript: bool = True
    topic_hint: str | None = Field(default=None, max_length=200)


class VideoKeyframeNote(BaseModel):
    """Observation extracted from a sampled video frame."""

    timestamp_sec: float = Field(..., ge=0.0)
    caption: str
    detected_equations: list[str] = Field(default_factory=list)
    flagged_issue: str | None = None


class MCQItem(BaseModel):
    """Multiple-choice check question generated from a lecture video."""

    question: str
    options: list[str] = Field(..., min_length=2)
    answer_index: int = Field(..., ge=0)
    explanation: str | None = None


class VideoDiagnosisResult(BaseModel):
    """Structured result for video-based concept diagnosis.

    Includes Problem Statement #42 required keys: `summary`, `mcqs[]`.
    """

    modality: Literal[ModalityType.VIDEO] = ModalityType.VIDEO
    transcript: str | None = None
    keyframes: list[VideoKeyframeNote] = Field(default_factory=list)
    summary: str
    mcqs: list[MCQItem] = Field(default_factory=list)
    detected_concepts: list[str] = Field(default_factory=list)
    misconceptions: list[str] = Field(default_factory=list)
    severity: DiagnosisSeverity = DiagnosisSeverity.INFO
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    citations: list[CitationRef] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Plot Diagnosis
# ---------------------------------------------------------------------------
class PlotDiagnosisRequest(BaseModel):
    """Uploaded ML plot metadata for visual diagnosis (e.g., overfitting, drift)."""

    image_uri: str = Field(..., min_length=1, description="Object-storage URI or upload key.")
    mime_type: str = Field(default="image/png", examples=["image/png", "image/jpeg"])
    plot_type_hint: PlotType | None = None
    learner_question: str | None = Field(default=None, max_length=2000)
    metrics_context: dict[str, Any] | None = None


class PlotIssue(BaseModel):
    """Single diagnostic finding observed in a plot."""

    label: str = Field(..., examples=["overfitting", "underfitting", "class_imbalance"])
    description: str
    severity: DiagnosisSeverity = DiagnosisSeverity.MEDIUM
    evidence_region: str | None = None
    suggested_fix: str | None = None


class PlotDiagnosisResult(BaseModel):
    """Structured result for plot-based ML diagnosis.

    Includes Problem Statement #42 required keys: `diagnosis`, `evidence[]`, `suggestions[]`.
    """

    modality: Literal[ModalityType.PLOT] = ModalityType.PLOT
    detected_plot_type: PlotType = PlotType.OTHER
    diagnosis: str = ""
    evidence: list[str] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)
    summary: str
    issues: list[PlotIssue] = Field(default_factory=list)
    recommended_next_steps: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    citations: list[CitationRef] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Unified API Envelope
# ---------------------------------------------------------------------------
class DiagnosisResponse(BaseModel):
    """Envelope returned by Module 1 diagnosis endpoints."""

    request_id: str
    modality: ModalityType
    user_id: str
    result: TextDiagnosisResult | AudioDiagnosisResult | VideoDiagnosisResult | PlotDiagnosisResult
    response_source: Literal["scikit_learn", "huggingface_whisper", "baseline"] = "scikit_learn"
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
