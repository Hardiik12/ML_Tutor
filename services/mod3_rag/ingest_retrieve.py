"""Document ingestion, chunking, and cited vector retrieval for Module 3 (RAG).

Supports three vector-store backends:
- `chroma`: ChromaDB PersistentClient (when `chromadb` is installed)
- `faiss`: FAISS IndexFlatIP + JSON metadata sidecar (when `faiss` & `numpy` are installed)
- `local`: Pure-Python persistent JSON cosine-similarity index for lightweight CI/dev smoke tests

Returns structured `shared.contracts.mod1_schemas.CitationRef` objects with source IDs,
titles, snippets, and bounded similarity scores in [0.0, 1.0].
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from shared.contracts.mod1_schemas import CitationRef

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
        "for", "from", "how", "in", "is", "it", "of", "on", "or", "that", "the",
        "this", "to", "what", "when", "where", "which", "why", "with",
    }
)


@dataclass(frozen=True)
class DocumentChunk:
    """Chunked text unit preserving source provenance for citations."""

    chunk_id: str
    source_id: str
    title: str
    chunk_index: int
    text: str


EmbedderFn = Callable[[Sequence[str]], list[list[float]]]


def load_corpus_documents(corpus_path: str | Path) -> list[tuple[str, str, str]]:
    """Read Markdown/text files into `(source_id, title, content)` tuples.

    Markdown files with `# Heading` sections are split by section so citations
    point cleanly to `filename#section-slug`.
    """
    path = Path(corpus_path)
    if not path.exists():
        raise FileNotFoundError(f"Corpus path not found: {path}")

    files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.suffix.lower() in {".md", ".txt"})
    if not files:
        raise ValueError(f"No .md or .txt files found under {path}.")

    docs: list[tuple[str, str, str]] = []
    for file_path in files:
        raw = file_path.read_text(encoding="utf-8").strip()
        if not raw:
            continue
        if file_path.suffix.lower() == ".md" and re.search(r"^#{1,3}\s+", raw, flags=re.MULTILINE):
            current_title = file_path.stem.replace("_", " ").title()
            current_lines: list[str] = []

            def _flush(title: str, lines: list[str]) -> None:
                body = "\n".join(lines).strip()
                if not body:
                    return
                slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-") or "section"
                docs.append((f"{file_path.name}#{slug}", title, body))

            for line in raw.splitlines():
                heading_match = re.match(r"^#{1,3}\s+(.*)$", line.strip())
                if heading_match:
                    _flush(current_title, current_lines)
                    current_title = heading_match.group(1).strip()
                    current_lines = []
                else:
                    current_lines.append(line)
            _flush(current_title, current_lines)
        else:
            title = file_path.stem.replace("_", " ").title()
            docs.append((file_path.name, title, raw))

    return docs


def chunk_documents(
    docs: Sequence[tuple[str, str, str]],
    *,
    chunk_size: int = 80,
    overlap: int = 20,
) -> list[DocumentChunk]:
    """Split documents into overlapping word chunks while keeping metadata intact."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size.")

    step = chunk_size - overlap
    chunks: list[DocumentChunk] = []

    for source_id, title, content in docs:
        words = content.split()
        if not words:
            continue
        chunk_index = 0
        for start in range(0, len(words), step):
            window = words[start : start + chunk_size]
            if not window:
                break
            chunk_text = " ".join(window)
            digest = hashlib.sha1(f"{source_id}:{chunk_index}:{chunk_text}".encode("utf-8")).hexdigest()[:10]
            chunks.append(
                DocumentChunk(
                    chunk_id=f"chk-{digest}",
                    source_id=source_id,
                    title=title,
                    chunk_index=chunk_index,
                    text=chunk_text,
                )
            )
            chunk_index += 1
            if start + chunk_size >= len(words):
                break

    return chunks


def _hash_feature(feature: str, dim: int) -> int:
    return int.from_bytes(hashlib.blake2b(feature.encode("utf-8"), digest_size=4).digest(), "little") % dim


def hashed_tfidf_embed(texts: Sequence[str], dim: int = 256) -> list[list[float]]:
    """Deterministic L2-normalized hashed unigram+bigram embedder (zero external deps).

    Intended for lightweight CI/dev smoke testing; swap with sentence-transformers
    embeddings for production semantic retrieval.
    """
    vectors: list[list[float]] = []
    for text in texts:
        raw_tokens = _TOKEN_RE.findall(text.lower())
        tokens = [t for t in raw_tokens if t not in _STOPWORDS] or raw_tokens
        vec = [0.0] * dim
        if not tokens:
            vectors.append(vec)
            continue

        for tok in tokens:
            vec[_hash_feature(tok, dim)] += 1.0
        for left, right in zip(tokens, tokens[1:]):
            vec[_hash_feature(f"{left}_{right}", dim)] += 0.5

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        vectors.append(vec)
    return vectors


def _cosine_score(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    return max(0.0, min(1.0, float(dot)))


def _make_citation(chunk: DocumentChunk, score: float, snippet_chars: int = 240) -> CitationRef:
    snippet = chunk.text[:snippet_chars].strip()
    if len(chunk.text) > snippet_chars:
        snippet = snippet.rstrip() + "..."
    return CitationRef(
        source_id=chunk.source_id,
        title=chunk.title,
        snippet=snippet,
        score=round(max(0.0, min(1.0, score)), 4),
    )


def resolve_backend(requested: str) -> str:
    if requested != "auto":
        if requested not in {"chroma", "faiss", "local"}:
            raise ValueError(f"Unsupported backend '{requested}'. Choose from: auto, chroma, faiss, local.")
        return requested

    try:
        import chromadb  # noqa: F401

        return "chroma"
    except ImportError:
        pass

    try:
        import faiss  # noqa: F401
        import numpy  # noqa: F401

        return "faiss"
    except ImportError:
        pass

    return "local"


class LocalJsonVectorStore:
    """Persistent pure-Python cosine index for lightweight smoke testing."""

    def __init__(self, persist_dir: str | Path, embedder: EmbedderFn = hashed_tfidf_embed) -> None:
        self.persist_dir = Path(persist_dir)
        self.index_path = self.persist_dir / "local_rag_index.json"
        self.embedder = embedder

    def index(self, chunks: Sequence[DocumentChunk]) -> int:
        embeddings = self.embedder([f"{c.title}. {c.text}" for c in chunks])
        payload = {
            "backend": "local",
            "records": [
                {"chunk": asdict(chunk), "embedding": emb}
                for chunk, emb in zip(chunks, embeddings)
            ],
        }
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.index_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return len(chunks)

    def retrieve(self, query: str, *, top_k: int = 3) -> list[CitationRef]:
        if not self.index_path.exists():
            raise FileNotFoundError(f"Local RAG index not found at {self.index_path}. Run index() first.")
        data = json.loads(self.index_path.read_text(encoding="utf-8"))
        query_vec = self.embedder([query])[0]
        scored: list[tuple[float, DocumentChunk]] = []
        for record in data.get("records", []):
            chunk = DocumentChunk(**record["chunk"])
            score = _cosine_score(query_vec, record["embedding"])
            scored.append((score, chunk))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [_make_citation(chunk, score) for score, chunk in scored[: max(1, top_k)]]


class ChromaVectorStore:
    """ChromaDB persistent vector store adapter."""

    def __init__(
        self,
        persist_dir: str | Path,
        *,
        collection_name: str = "ml_tutor_concepts",
        embedder: EmbedderFn = hashed_tfidf_embed,
    ) -> None:
        try:
            import chromadb
        except ImportError as exc:
            raise RuntimeError("chromadb is not installed. Install chromadb>=0.5.0 to use backend='chroma'.") from exc
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def index(self, chunks: Sequence[DocumentChunk]) -> int:
        if not chunks:
            return 0
        embeddings = self.embedder([f"{c.title}. {c.text}" for c in chunks])
        self.collection.upsert(
            ids=[c.chunk_id for c in chunks],
            documents=[c.text for c in chunks],
            embeddings=embeddings,
            metadatas=[
                {"source_id": c.source_id, "title": c.title, "chunk_index": c.chunk_index}
                for c in chunks
            ],
        )
        return len(chunks)

    def retrieve(self, query: str, *, top_k: int = 3) -> list[CitationRef]:
        query_emb = self.embedder([query])[0]
        res = self.collection.query(
            query_embeddings=[query_emb],
            n_results=max(1, top_k),
            include=["documents", "metadatas", "distances"],
        )
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        citations: list[CitationRef] = []
        for idx, (doc_text, meta, dist) in enumerate(zip(docs, metas, dists)):
            score = max(0.0, min(1.0, 1.0 - float(dist)))
            chunk = DocumentChunk(
                chunk_id=f"chroma-{idx}",
                source_id=str(meta.get("source_id", "unknown")),
                title=str(meta.get("title", "Untitled")),
                chunk_index=int(meta.get("chunk_index", idx)),
                text=str(doc_text),
            )
            citations.append(_make_citation(chunk, score))
        return citations


class FaissVectorStore:
    """FAISS inner-product (cosine on L2-normalized vectors) persistent adapter."""

    def __init__(self, persist_dir: str | Path, embedder: EmbedderFn = hashed_tfidf_embed) -> None:
        try:
            import faiss
            import numpy as np
        except ImportError as exc:
            raise RuntimeError(
                "faiss-cpu and numpy are required to use backend='faiss'."
            ) from exc
        self._faiss = faiss
        self._np = np
        self.persist_dir = Path(persist_dir)
        self.index_path = self.persist_dir / "ml_tutor.faiss"
        self.meta_path = self.persist_dir / "ml_tutor_meta.json"
        self.embedder = embedder

    def index(self, chunks: Sequence[DocumentChunk]) -> int:
        if not chunks:
            return 0
        embeddings = self._np.asarray(self.embedder([f"{c.title}. {c.text}" for c in chunks]), dtype="float32")
        self._faiss.normalize_L2(embeddings)
        index = self._faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self._faiss.write_index(index, str(self.index_path))
        self.meta_path.write_text(json.dumps([asdict(c) for c in chunks], indent=2), encoding="utf-8")
        return len(chunks)

    def retrieve(self, query: str, *, top_k: int = 3) -> list[CitationRef]:
        if not self.index_path.exists() or not self.meta_path.exists():
            raise FileNotFoundError(f"FAISS index not found in {self.persist_dir}. Run index() first.")
        index = self._faiss.read_index(str(self.index_path))
        meta = [DocumentChunk(**item) for item in json.loads(self.meta_path.read_text(encoding="utf-8"))]
        q = self._np.asarray(self.embedder([query]), dtype="float32")
        self._faiss.normalize_L2(q)
        scores, indices = index.search(q, min(max(1, top_k), len(meta)))
        citations: list[CitationRef] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            citations.append(_make_citation(meta[int(idx)], float(score)))
        return citations


def create_vector_store(backend: str, persist_dir: str | Path) -> LocalJsonVectorStore | ChromaVectorStore | FaissVectorStore:
    chosen = resolve_backend(backend)
    if chosen == "chroma":
        return ChromaVectorStore(persist_dir)
    if chosen == "faiss":
        return FaissVectorStore(persist_dir)
    return LocalJsonVectorStore(persist_dir)


def ingest_and_retrieve(
    *,
    corpus_path: str | Path,
    persist_dir: str | Path,
    query: str,
    backend: str = "auto",
    chunk_size: int = 80,
    overlap: int = 20,
    top_k: int = 3,
) -> dict[str, Any]:
    """Convenience end-to-end helper: load -> chunk -> index -> retrieve."""
    chosen = resolve_backend(backend)
    docs = load_corpus_documents(corpus_path)
    chunks = chunk_documents(docs, chunk_size=chunk_size, overlap=overlap)
    store = create_vector_store(chosen, persist_dir)
    indexed_count = store.index(chunks)
    citations = store.retrieve(query, top_k=top_k)
    return {
        "backend": chosen,
        "documents": len(docs),
        "chunks_indexed": indexed_count,
        "query": query,
        "citations": [c.model_dump(mode="json") for c in citations],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest, chunk, and retrieve ML notes with source citations.")
    parser.add_argument("--corpus", default="services/mod3_rag/sample_corpus", help="File or directory of .md/.txt notes.")
    parser.add_argument("--backend", default="auto", choices=("auto", "chroma", "faiss", "local"))
    parser.add_argument("--persist-dir", default="data/local_rag", help="Directory for persisted index files.")
    parser.add_argument("--chunk-size", type=int, default=80)
    parser.add_argument("--overlap", type=int, default=20)
    parser.add_argument("--query", required=True, help="Learner query to retrieve citations for.")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    result = ingest_and_retrieve(
        corpus_path=args.corpus,
        persist_dir=args.persist_dir,
        query=args.query,
        backend=args.backend,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        top_k=args.top_k,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
