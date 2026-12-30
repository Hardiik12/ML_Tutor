"""Module 4: Fine-tuning & Evaluation Pipeline service (starter scaffold)."""

from fastapi import FastAPI

from shared.contracts.mod1_schemas import HealthResponse

app = FastAPI(title="ML Tutor — Mod 4 Fine-tuning", version="0.1.0")


@app.get("/health", response_model=HealthResponse, tags=["health"])
async def health() -> HealthResponse:
    return HealthResponse(service="mod4_finetune")
