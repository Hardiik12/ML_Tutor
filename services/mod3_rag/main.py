"""Module 3: RAG Retrieval & Grounding service (starter scaffold).

Connects to ChromaDB and/or local FAISS persistent volume once implemented.
"""

from fastapi import FastAPI

from shared.contracts.mod1_schemas import HealthResponse

app = FastAPI(title="ML Tutor — Mod 3 RAG", version="0.1.0")


@app.get("/health", response_model=HealthResponse, tags=["health"])
async def health() -> HealthResponse:
    return HealthResponse(service="mod3_rag")
