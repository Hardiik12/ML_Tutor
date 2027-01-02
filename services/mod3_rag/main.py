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

from fastapi import Depends, FastAPI, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from starlette.exceptions import HTTPException as StarletteHTTPException

from services.mod3_rag.hf_models import (
    DEFAULT_HF_GEN_MODEL,
    generate_flan_t5_answer,
    get_hf_embedder,
)
from services.mod3_rag.ingest_retrieve import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_MIN_SCORE,
    DEFAULT_OVERLAP,
    DEFAULT_TOP_K,
    chunk_documents,
    create_vector_store,
    hashed_tfidf_embed,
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
    max_sentences: int = Field(default=3, ge=1, le=6)


def _get_rag_store():
    requested_backend = os.getenv("RAG_BACKEND", "auto").strip().lower()
    persist_dir = os.getenv("RAG_PERSIST_DIR", os.getenv("FAISS_INDEX_DIR", str(_SERVICE_DIR / ".local_index")))
    chroma_host = os.getenv("CHROMA_HOST") or None
    chroma_port = int(os.getenv("CHROMA_PORT", "8000"))

    hf_emb = get_hf_embedder()
    embedder_fn, embedder_name = hf_emb if hf_emb is not None else (hashed_tfidf_embed, "local_hashed_tfidf_2048")

    # Only pass HTTP host when explicitly targeting ChromaDB over HTTP.
    use_http = chroma_host if requested_backend == "chroma" and os.getenv("RAG_USE_CHROMA_HTTP", "false").lower() == "true" else None
    backend = resolve_backend(requested_backend)
    store = create_vector_store(
        backend,
        persist_dir,
        embedder=embedder_fn,
        http_host=use_http,
        http_port=chroma_port,
    )
    return backend, embedder_name, store


def _load_all_corpus_docs() -> list[tuple[str, str, str]]:
    docs: list[tuple[str, str, str]] = []
    for folder in _DEFAULT_CORPUS_DIRS:
        if folder.exists():
            docs.extend(load_corpus_documents(folder))
    if not docs:
        raise ValueError("No knowledge-base or sample_corpus documents found.")
    return docs


def _synthesize_sklearn_extractive_answer(
    question: str,
    citations: list[dict[str, Any]],
    max_sentences: int = 3,
) -> str:
    """Rank sentences from retrieved chunks using scikit-learn TF-IDF cosine similarity."""
    candidates: list[tuple[str, str, int]] = []
    for idx, cite in enumerate(citations[:5], start=1):
        snippet = str(cite.get("snippet") or "").strip()
        source_id = str(cite.get("source_id") or "")
        for sent in _SENTENCE_SPLIT_RE.split(snippet):
            clean = sent.strip()
            if clean:
                candidates.append((clean, source_id, idx))

    if not candidates:
        return ""

    texts = [c[0] for c in candidates]
    vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
    try:
        mat = vectorizer.fit_transform(texts + [question])
        sims = cosine_similarity(mat[-1:], mat[:-1]).flatten().tolist()
    except ValueError:
        sims = [1.0] * len(texts)

    ranked_indices = sorted(range(len(candidates)), key=lambda i: sims[i], reverse=True)[:max_sentences]
    # Keep document relevance order among selected sentences for cleaner reading.
    chosen = sorted(ranked_indices)
    return " ".join(
        f"{candidates[i][0]} [{candidates[i][2]}: {candidates[i][1]}]"
        for i in chosen
    )


@app.get("/health", response_model=HealthResponse, tags=["health"])
async def health() -> HealthResponse:
    return HealthResponse(service="mod3_rag", version="0.4.0")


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
    backend, embedder_name, store = _get_rag_store()
    docs = _load_all_corpus_docs()
    chunks = chunk_documents(docs, chunk_size=req.chunk_size, overlap=req.overlap)
    indexed = store.index(chunks)
    return {
        "backend": backend,
        "embedder": embedder_name,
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
    backend, embedder_name, store = _get_rag_store()
    effective_min_score = request.min_score
    if embedder_name != "local_hashed_tfidf_2048" and request.min_score == DEFAULT_MIN_SCORE:
        effective_min_score = 0.35
    try:
        grounded = store.retrieve_grounded(
            request.question,
            top_k=request.top_k,
            min_score=effective_min_score,
        )
    except (FileNotFoundError, ValueError):
        # Auto-index on first query or after switching embedding models.
        docs = _load_all_corpus_docs()
        store.index(chunk_documents(docs))
        grounded = store.retrieve_grounded(
            request.question,
            top_k=request.top_k,
            min_score=effective_min_score,
        )

    citations = [c.model_dump(mode="json") for c in grounded.citations]
    return {
        "backend": backend,
        "embedder": embedder_name,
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
    hf_answer = generate_flan_t5_answer(request.question, citations)
    if hf_answer:
        return {
            **retrieval,
            "answer": hf_answer,
            "provider": "huggingface_flan_t5",
            "generator_model": os.getenv("MOD3_GENERATOR_MODEL", DEFAULT_HF_GEN_MODEL),
        }

    answer_text = _synthesize_sklearn_extractive_answer(
        request.question,
        citations,
        max_sentences=request.max_sentences,
    )
    return {
        **retrieval,
        "answer": answer_text,
        "provider": "scikit_learn_extractive",
    }
