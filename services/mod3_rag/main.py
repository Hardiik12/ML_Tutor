from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from shared.contracts.mod1_schemas import HealthResponse
from services.mod3_rag.ingest_retrieve import ingest_documents, retrieve

app = FastAPI(title="ML Tutor — Mod 3 RAG", version="0.2.0")


class RetrieveRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=10)


@app.get("/health", response_model=HealthResponse, tags=["health"])
async def health():
    return HealthResponse(service="mod3_rag")


@app.post("/ingest")
async def ingest():
    try:
        return ingest_documents()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.post("/retrieve")
async def retrieve_documents(request: RetrieveRequest):
    try:
        chunks = retrieve(request.question, request.top_k)
        return {
            "question": request.question,
            "retrieved_count": len(chunks),
            "chunks": chunks
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))
