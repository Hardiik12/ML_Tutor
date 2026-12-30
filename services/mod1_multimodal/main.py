"""Module 1: Multimodal Concept Diagnosis service (starter scaffold).

Uses shared Pydantic contracts and JWT/RBAC guard; model inference is not yet implemented.
"""

from fastapi import Depends, FastAPI, HTTPException, status

from shared.auth_dep.jwt_guard import TokenPayload, require_learner
from shared.contracts.mod1_schemas import (
    AudioDiagnosisRequest,
    HealthResponse,
    PlotDiagnosisRequest,
    TextDiagnosisRequest,
    VideoDiagnosisRequest,
)

app = FastAPI(title="ML Tutor — Mod 1 Multimodal Diagnosis", version="0.1.0")


@app.get("/health", response_model=HealthResponse, tags=["health"])
async def health() -> HealthResponse:
    return HealthResponse(service="mod1_multimodal")


@app.post("/diagnose/text", tags=["diagnosis"])
async def diagnose_text(
    payload: TextDiagnosisRequest,
    user: TokenPayload = Depends(require_learner),
) -> None:
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail=f"Text diagnosis model not yet implemented (user={user.sub}).",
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
