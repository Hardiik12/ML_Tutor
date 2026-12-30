"""Authentication & RBAC token-issuing service (starter scaffold)."""

from fastapi import FastAPI

from shared.contracts.mod1_schemas import HealthResponse

app = FastAPI(title="ML Tutor — Auth Service", version="0.1.0")


@app.get("/health", response_model=HealthResponse, tags=["health"])
async def health() -> HealthResponse:
    return HealthResponse(service="auth")
