"""API Gateway service (only service exposed publicly).

Routes external requests to internal services on the private Docker network.
"""

from fastapi import FastAPI

from shared.contracts.mod1_schemas import HealthResponse

app = FastAPI(title="ML Tutor — API Gateway", version="0.1.0")


@app.get("/health", response_model=HealthResponse, tags=["health"])
async def health() -> HealthResponse:
    return HealthResponse(service="gateway")
