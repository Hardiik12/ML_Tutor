"""Tests for Module 3 ChromaDB, FAISS, and local RAG backends plus abstention handling."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import pytest

from services.mod3_rag.ingest_retrieve import (
    DEFAULT_TOP_K,
    ChromaVectorStore,
    FaissVectorStore,
    build_grounded_result,
    chunk_documents,
    ingest_and_retrieve,
    load_corpus_documents,
    resolve_backend,
)
from shared.contracts.mod1_schemas import CitationRef

REPO_ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = REPO_ROOT / "services" / "mod3_rag" / "sample_corpus"


def test_default_top_k_is_five_and_grounded_response(tmp_path: Path) -> None:
    assert DEFAULT_TOP_K == 5
    result = ingest_and_retrieve(
        corpus_path=CORPUS_DIR,
        persist_dir=tmp_path / "rag_default",
        query="overfitting regularization dropout early stopping",
        backend="local",
        chunk_size=40,
        overlap=10,
    )
    assert result["top_k"] == 5
    assert result["grounded"] is True
    assert result["abstained"] is False
    assert result["abstention_reason"] is None
    assert 1 <= len(result["citations"]) <= 5
    assert "overfitting" in result["citations"][0]["source_id"]


def test_explicit_abstention_when_no_source_supports_query(tmp_path: Path) -> None:
    result = ingest_and_retrieve(
        corpus_path=CORPUS_DIR,
        persist_dir=tmp_path / "rag_abstain",
        query="medieval sourdough baking fermentation recipe",
        backend="local",
        min_score=0.2,
    )
    assert result["grounded"] is False
    assert result["abstained"] is True
    assert result["citations"] == []
    assert result["abstention_reason"] is not None
    assert "0.20" in result["abstention_reason"]

    empty_q = build_grounded_result(query="   ", citations=[])
    assert empty_q.abstained is True
    assert empty_q.grounded is False


def test_invalid_retrieval_parameters_raise_value_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="top_k"):
        ingest_and_retrieve(
            corpus_path=CORPUS_DIR,
            persist_dir=tmp_path / "bad_k",
            query="overfitting",
            backend="local",
            top_k=0,
        )
    with pytest.raises(ValueError, match="min_score"):
        ingest_and_retrieve(
            corpus_path=CORPUS_DIR,
            persist_dir=tmp_path / "bad_score",
            query="overfitting",
            backend="local",
            min_score=1.5,
        )
    with pytest.raises(ValueError, match="Unsupported backend"):
        resolve_backend("qdrant")


def test_chroma_adapter_contract_with_fake_module(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify ChromaVectorStore upsert/query/cap/abstention logic without chromadb installed."""
    state: dict[str, Any] = {"items": {}, "last_n_results": None}

    class _FakeCollection:
        def upsert(self, *, ids, documents, embeddings, metadatas) -> None:
            for cid, doc, emb, meta in zip(ids, documents, embeddings, metadatas):
                state["items"][cid] = (doc, emb, meta)

        def count(self) -> int:
            return len(state["items"])

        def query(self, *, query_embeddings, n_results, include):
            state["last_n_results"] = n_results
            entries = list(state["items"].values())[:n_results]
            return {
                "documents": [[doc for doc, _emb, _meta in entries]],
                "metadatas": [[meta for _doc, _emb, meta in entries]],
                # Cosine distances: first close (0.1 -> score 0.9), rest far (0.95 -> score 0.05)
                "distances": [[0.1 if i == 0 else 0.95 for i in range(len(entries))]],
            }

    class _FakeClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def get_or_create_collection(self, *, name, metadata):
            return _FakeCollection()

    fake_chromadb = types.ModuleType("chromadb")
    fake_chromadb.PersistentClient = _FakeClient
    fake_chromadb.HttpClient = _FakeClient
    monkeypatch.setitem(sys.modules, "chromadb", fake_chromadb)

    docs = load_corpus_documents(CORPUS_DIR)
    chunks = chunk_documents(docs, chunk_size=60, overlap=15)[:2]
    store = ChromaVectorStore(tmp_path / "chroma_fake")

    # Empty collection returns [] without querying Chroma.
    assert store.retrieve("overfitting", top_k=5) == []

    indexed = store.index(chunks)
    assert indexed == 2

    hits = store.retrieve("overfitting", top_k=5)
    # n_results must be capped at collection size (2 < top_k=5).
    assert state["last_n_results"] == 2
    assert len(hits) == 2
    assert isinstance(hits[0], CitationRef)
    assert hits[0].score == pytest.approx(0.9, abs=1e-4)

    abstained = store.retrieve_grounded("unrelated query", top_k=5, min_score=0.95)
    assert abstained.abstained is True
    assert abstained.citations == []


def test_chroma_real_persistence_if_installed(tmp_path: Path) -> None:
    pytest.importorskip("chromadb")
    result = ingest_and_retrieve(
        corpus_path=CORPUS_DIR,
        persist_dir=tmp_path / "chroma_real",
        query="How does regularization reduce overfitting?",
        backend="chroma",
        top_k=5,
    )
    assert result["backend"] == "chroma"
    assert result["grounded"] is True
    assert "overfitting" in result["citations"][0]["source_id"]


def test_faiss_real_persistence_if_installed(tmp_path: Path) -> None:
    pytest.importorskip("faiss")
    pytest.importorskip("numpy")
    store = FaissVectorStore(tmp_path / "faiss_real")
    docs = load_corpus_documents(CORPUS_DIR)
    chunks = chunk_documents(docs, chunk_size=50, overlap=10)
    assert store.index(chunks) == len(chunks)
    grounded = store.retrieve_grounded("vanishing gradient sigmoid backpropagation", top_k=5)
    assert grounded.grounded is True
    assert "backpropagation" in grounded.citations[0].source_id
