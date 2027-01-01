"""Module 3: RAG Retrieval & Grounded Answer service.

Uses lazy vector-store initialization via `services/mod3_rag/ingest_retrieve.py`
(ChromaDB, FAISS, or local JSON fallback), enforces JWT/RBAC through
`shared/auth_dep/jwt_guard.py`, and returns grounded citations + abstentions.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import httpx
from fastapi import Depends, FastAPI, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from services.mod3_rag.ingest_retrieve import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_MIN_SCORE,
    DEFAULT_OVERLAP,
    DEFAULT_TOP_K,
    chunk_documents,
    create_vector_store,
    load_corpus_documents,
    resolve_backend,
)
from shared.auth_dep.jwt_guard import TokenPayload, require_faculty, require_learner
from shared.contracts.mod1_schemas import HealthResponse

_SERVICE_DIR = Path(__file__).resolve().parent
_DEFAULT_CORPUS_DIRS = (
    _SERVICE_DIR / "knowledge_base",
    _SERVICE_DIR / "sample_corpus",
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

app = FastAPI(title="ML Tutor — Mod 3 RAG", version="0.3.0")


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
        content={"error": "internal_error", "detail": "An unexpected error occurred in mod3_rag."},
    )


class IngestRequest(BaseModel):
    chunk_size: int = Field(default=DEFAULT_CHUNK_SIZE, ge=20, le=500)
    overlap: int = Field(default=DEFAULT_OVERLAP, ge=0, le=200)


class RetrieveRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=20)
    min_score: float = Field(default=DEFAULT_MIN_SCORE, ge=0.0, le=1.0)


class AnswerRequest(RetrieveRequest):
    use_llm: bool = True


def _get_rag_store():
    requested_backend = os.getenv("RAG_BACKEND", "auto").strip().lower()
    persist_dir = os.getenv("RAG_PERSIST_DIR", os.getenv("FAISS_INDEX_DIR", str(_SERVICE_DIR / ".local_index")))
    chroma_host = os.getenv("CHROMA_HOST") or None
    chroma_port = int(os.getenv("CHROMA_PORT", "8000"))

    # Only pass HTTP host when explicitly targeting ChromaDB over HTTP.
    use_http = chroma_host if requested_backend == "chroma" and os.getenv("RAG_USE_CHROMA_HTTP", "false").lower() == "true" else None
    backend = resolve_backend(requested_backend)
    store = create_vector_store(
        backend,
        persist_dir,
        http_host=use_http,
        http_port=chroma_port,
    )
    return backend, store


def _load_all_corpus_docs() -> list[tuple[str, str, str]]:
    docs: list[tuple[str, str, str]] = []
    for folder in _DEFAULT_CORPUS_DIRS:
        if folder.exists():
            docs.extend(load_corpus_documents(folder))
    if not docs:
        raise ValueError("No knowledge-base or sample_corpus documents found.")
    return docs


def _synthesize_extractive_answer(citations: list[dict[str, Any]]) -> str:
    """Compose a concise grounded answer strictly from retrieved snippets."""
    parts: list[str] = []
    for idx, cite in enumerate(citations[:3], start=1):
        snippet = str(cite.get("snippet") or "").strip()
        if not snippet:
            continue
        first_sentences = _SENTENCE_SPLIT_RE.split(snippet)[:2]
        text = " ".join(s.strip() for s in first_sentences if s.strip())
        if text:
            parts.append(f"{text} [{idx}: {cite['source_id']}]")
    return " ".join(parts)


async def _generate_gemini_grounded_answer(question: str, citations: list[dict[str, Any]]) -> str | None:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None
    model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash").strip()
    context = "\n\n".join(
        f"[{i}] ({c['source_id']} — {c.get('title') or 'Source'}): {c.get('snippet') or ''}"
        for i, c in enumerate(citations, start=1)
    )
    prompt = (
        "Answer the ML learner's question using ONLY the numbered sources below. "
        "Cite source numbers like [1] after supported claims. If sources do not answer the question, say so.\n\n"
        f"Question: {question}\n\nSources:\n{context}"
    )
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.post(
                url,
                params={"key": api_key},
                json={"contents": [{"parts": [{"text": prompt}]}]},
            )
            if resp.status_code != 200:
                return None
            data = resp.json()
            candidates = data.get("candidates") or []
            if not candidates:
                return None
            parts = candidates[0].get("content", {}).get("parts") or []
            text = "".join(str(p.get("text", "")) for p in parts).strip()
            return text or None
    except httpx.RequestError:
        return None


@app.get("/health", response_model=HealthResponse, tags=["health"])
async def health() -> HealthResponse:
    return HealthResponse(service="mod3_rag", version="0.3.0")


@app.post("/ingest", tags=["rag"])
async def ingest(
    payload: IngestRequest | None = None,
    _user: TokenPayload = Depends(require_faculty),
) -> dict[str, Any]:
    req = payload or IngestRequest()
    if req.overlap >= req.chunk_size:
        return JSONResponse(
            status_code=422,
            content={"error": "validation_error", "detail": "overlap must be strictly less than chunk_size."},
        )
    backend, store = _get_rag_store()
    docs = _load_all_corpus_docs()
    chunks = chunk_documents(docs, chunk_size=req.chunk_size, overlap=req.overlap)
    indexed = store.index(chunks)
    return {
        "backend": backend,
        "documents": len(docs),
        "indexed_chunks": indexed,
        "chunk_size": req.chunk_size,
        "overlap": req.overlap,
    }


@app.post("/retrieve", tags=["rag"])
async def retrieve_documents(
    request: RetrieveRequest,
    _user: TokenPayload = Depends(require_learner),
) -> dict[str, Any]:
    backend, store = _get_rag_store()
    try:
        grounded = store.retrieve_grounded(
            request.question,
            top_k=request.top_k,
            min_score=request.min_score,
        )
    except FileNotFoundError:
        # Auto-index on first query in fresh local dev environments.
        docs = _load_all_corpus_docs()
        store.index(chunk_documents(docs))
        grounded = store.retrieve_grounded(
            request.question,
            top_k=request.top_k,
            min_score=request.min_score,
        )

    citations = [c.model_dump(mode="json") for c in grounded.citations]
    return {
        "backend": backend,
        "question": request.question,
        "top_k": grounded.top_k,
        "min_score": grounded.min_score,
        "grounded": grounded.grounded,
        "abstained": grounded.abstained,
        "abstention_reason": grounded.abstention_reason,
        "retrieved_count": len(citations),
        "citations": citations,
        "chunks": citations,
    }


@app.post("/answer", tags=["rag"])
async def answer_question(
    request: AnswerRequest,
    _user: TokenPayload = Depends(require_learner),
) -> dict[str, Any]:
    retrieval = await retrieve_documents(request, _user)
    if retrieval["abstained"] or not retrieval["citations"]:
        return {
            **retrieval,
            "answer": (
                "I cannot answer this from the indexed ML knowledge base. "
                f"{retrieval['abstention_reason'] or ''}"
            ).strip(),
            "provider": "abstention",
        }

    citations = retrieval["citations"]
    generated: str | None = None
    provider = "extractive_grounded_baseline"
    if request.use_llm:
        generated = await _generate_gemini_grounded_answer(request.question, citations)
        if generated:
            provider = "gemini"

    answer_text = generated or _synthesize_extractive_answer(citations)
    return {
        **retrieval,
        "answer": answer_text,
        "provider": provider,
    }
