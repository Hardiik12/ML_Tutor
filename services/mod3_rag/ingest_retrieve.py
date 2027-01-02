"""Document ingestion, chunking, and cited vector retrieval for Module 3 (RAG).

Supports three vector-store backends:
- `chroma`: ChromaDB PersistentClient or HttpClient (when `chromadb` is installed)
- `faiss`: FAISS IndexFlatIP + JSON metadata sidecar (when `faiss` & `numpy` are installed)
- `local`: Pure-Python persistent JSON cosine-similarity index for lightweight CI/dev smoke tests

Returns structured `shared.contracts.mod1_schemas.CitationRef` objects with source IDs,
titles, snippets, and bounded similarity scores in [0.0, 1.0]. When no source meets
the minimum relevance threshold, returns an explicit abstention (`abstained=True`,
`grounded=False`, `citations=[]`, and a human-readable `abstention_reason`).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable, Sequence

from shared.contracts.mod1_schemas import CitationRef

DEFAULT_CHUNK_SIZE = 80
DEFAULT_OVERLAP = 20
DEFAULT_TOP_K = 5
DEFAULT_MIN_SCORE = 0.18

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


@dataclass(frozen=True)
class GroundedRetrievalResult:
    """Grounded citation bundle with explicit abstention signaling."""

    query: str
    grounded: bool
    abstained: bool
    abstention_reason: str | None
    min_score: float
    top_k: int
    citations: list[CitationRef]


EmbedderFn = Callable[[Sequence[str]], list[list[float]]]


class _HTMLTextExtractor(HTMLParser):
    """Strip HTML tags cleanly while skipping script/style blocks."""

    def __init__(self) -> None:
        super().__init__()
        self._skip = False
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, _attrs) -> None:
        if tag in {"script", "style"}:
            self._skip = True

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style"}:
            self._skip = False

    def handle_data(self, data: str) -> None:
        if not self._skip and data.strip():
            self.parts.append(data.strip())


def _supported_suffixes() -> set[str]:
    return {".md", ".txt", ".json", ".jsonl", ".csv", ".html", ".htm", ".pdf"}


def _slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-") or "item"


def _load_structured_file(file_path: Path) -> list[tuple[str, str, str]]:
    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        docs: list[tuple[str, str, str]] = []
        with file_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for idx, row in enumerate(reader, start=1):
                clean_row = {k.strip(): (v or "").strip() for k, v in row.items() if k}
                if not any(clean_row.values()):
                    continue
                title = clean_row.get("title") or clean_row.get("concept") or f"{file_path.stem} row {idx}"
                body = ". ".join(f"{k}: {v}" for k, v in clean_row.items() if v)
                docs.append((f"{file_path.name}#{_slugify(title)}", title, body))
        return docs

    if suffix in {".json", ".jsonl"}:
        rows: list[Any]
        if suffix == ".json":
            parsed = json.loads(file_path.read_text(encoding="utf-8"))
            rows = parsed if isinstance(parsed, list) else [parsed]
        else:
            rows = [
                json.loads(line)
                for line in file_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        docs = []
        for idx, row in enumerate(rows, start=1):
            if isinstance(row, dict):
                title = str(row.get("title") or row.get("concept") or row.get("id") or f"{file_path.stem} #{idx}").strip()
                item_id = _slugify(str(row.get("id") or title))
                body = ". ".join(f"{k}: {v}" for k, v in row.items() if k != "id" and v not in (None, ""))
            else:
                title = f"{file_path.stem} #{idx}"
                item_id = str(idx)
                body = str(row).strip()
            if body:
                docs.append((f"{file_path.name}#{item_id}", title, body))
        return docs

    if suffix in {".html", ".htm"}:
        parser = _HTMLTextExtractor()
        parser.feed(file_path.read_text(encoding="utf-8"))
        text = re.sub(r"\s+", " ", " ".join(parser.parts)).strip()
        if not text:
            return []
        title = file_path.stem.replace("_", " ").title()
        return [(file_path.name, title, text)]

    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError:
            return []
        reader = PdfReader(str(file_path))
        docs = []
        for page_num, page in enumerate(reader.pages, start=1):
            page_text = re.sub(r"\s+", " ", (page.extract_text() or "")).strip()
            if page_text:
                title = f"{file_path.stem.replace('_', ' ').title()} (p.{page_num})"
                docs.append((f"{file_path.name}#page-{page_num}", title, page_text))
        return docs

    return []


def load_corpus_documents(corpus_path: str | Path) -> list[tuple[str, str, str]]:
    """Read mixed knowledge sources into `(source_id, title, content)` tuples.

    Supports `.md`, `.txt`, `.json`, `.jsonl`, `.csv`, `.html`/`.htm`, and `.pdf`
    (when optional `pypdf` is installed). Markdown files split on `#..###` headings
    so citations point cleanly to `filename#section-slug`.
    """
    path = Path(corpus_path)
    if not path.exists():
        raise FileNotFoundError(f"Corpus path not found: {path}")

    allowed = _supported_suffixes()
    files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.suffix.lower() in allowed)
    if not files:
        raise ValueError(f"No supported corpus files found under {path}.")

    docs: list[tuple[str, str, str]] = []
    for file_path in files:
        suffix = file_path.suffix.lower()
        if suffix in {".csv", ".json", ".jsonl", ".html", ".htm", ".pdf"}:
            docs.extend(_load_structured_file(file_path))
            continue

        raw = file_path.read_text(encoding="utf-8").strip()
        if not raw:
            continue
        if suffix == ".md" and re.search(r"^#{1,3}\s+", raw, flags=re.MULTILINE):
            current_title = file_path.stem.replace("_", " ").title()
            current_lines: list[str] = []

            def _flush(title: str, lines: list[str]) -> None:
                body = "\n".join(lines).strip()
                if not body:
                    return
                docs.append((f"{file_path.name}#{_slugify(title)}", title, body))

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
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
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


def hashed_tfidf_embed(texts: Sequence[str], dim: int = 2048) -> list[list[float]]:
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


def _validate_retrieval_params(top_k: int, min_score: float) -> None:
    if top_k < 1:
        raise ValueError("top_k must be >= 1.")
    if not (0.0 <= min_score <= 1.0):
        raise ValueError("min_score must be in [0.0, 1.0].")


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


def build_grounded_result(
    *,
    query: str,
    citations: Sequence[CitationRef],
    top_k: int = DEFAULT_TOP_K,
    min_score: float = DEFAULT_MIN_SCORE,
) -> GroundedRetrievalResult:
    """Filter citations by `min_score` and emit an explicit abstention if none match."""
    _validate_retrieval_params(top_k, min_score)
    if not query.strip():
        return GroundedRetrievalResult(
            query=query,
            grounded=False,
            abstained=True,
            abstention_reason="Query is empty; abstaining because no retrieval evidence can be verified.",
            min_score=min_score,
            top_k=top_k,
            citations=[],
        )

    supported = sorted(
        (c for c in citations if (c.score or 0.0) >= min_score),
        key=lambda c: c.score or 0.0,
        reverse=True,
    )[:top_k]

    if not supported:
        return GroundedRetrievalResult(
            query=query,
            grounded=False,
            abstained=True,
            abstention_reason=(
                f"No indexed source met the minimum relevance threshold ({min_score:.2f}) "
                "to support this query."
            ),
            min_score=min_score,
            top_k=top_k,
            citations=[],
        )

    return GroundedRetrievalResult(
        query=query,
        grounded=True,
        abstained=False,
        abstention_reason=None,
        min_score=min_score,
        top_k=top_k,
        citations=list(supported),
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


class _BaseVectorStore:
    def retrieve(
        self,
        query: str,
        *,
        top_k: int = DEFAULT_TOP_K,
        min_score: float = 0.0,
    ) -> list[CitationRef]:
        raise NotImplementedError

    def retrieve_grounded(
        self,
        query: str,
        *,
        top_k: int = DEFAULT_TOP_K,
        min_score: float = DEFAULT_MIN_SCORE,
    ) -> GroundedRetrievalResult:
        _validate_retrieval_params(top_k, min_score)
        if not query.strip():
            return build_grounded_result(query=query, citations=[], top_k=top_k, min_score=min_score)
        raw_hits = self.retrieve(query, top_k=top_k, min_score=0.0)
        return build_grounded_result(query=query, citations=raw_hits, top_k=top_k, min_score=min_score)


class LocalJsonVectorStore(_BaseVectorStore):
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

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = DEFAULT_TOP_K,
        min_score: float = 0.0,
    ) -> list[CitationRef]:
        _validate_retrieval_params(top_k, min_score)
        if not self.index_path.exists():
            raise FileNotFoundError(f"Local RAG index not found at {self.index_path}. Run index() first.")
        data = json.loads(self.index_path.read_text(encoding="utf-8"))
        records = data.get("records", [])
        if not records or not query.strip():
            return []
        query_vec = self.embedder([query])[0]
        scored: list[tuple[float, DocumentChunk]] = []
        for record in records:
            chunk = DocumentChunk(**record["chunk"])
            emb = record["embedding"]
            if len(emb) != len(query_vec):
                raise ValueError(
                    f"Query embedding dim ({len(query_vec)}) does not match local index dim ({len(emb)})."
                )
            score = _cosine_score(query_vec, emb)
            if score >= min_score:
                scored.append((score, chunk))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [_make_citation(chunk, score) for score, chunk in scored[:top_k]]


class ChromaVectorStore(_BaseVectorStore):
    """ChromaDB persistent or HTTP client vector store adapter."""

    def __init__(
        self,
        persist_dir: str | Path,
        *,
        collection_name: str = "ml_tutor_concepts",
        embedder: EmbedderFn = hashed_tfidf_embed,
        http_host: str | None = None,
        http_port: int = 8000,
    ) -> None:
        try:
            import chromadb
        except ImportError as exc:
            raise RuntimeError("chromadb is not installed. Install chromadb>=0.5.0 to use backend='chroma'.") from exc
        self.persist_dir = Path(persist_dir)
        self.embedder = embedder
        if http_host:
            self.client = chromadb.HttpClient(host=http_host, port=http_port)
        else:
            self.persist_dir.mkdir(parents=True, exist_ok=True)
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

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = DEFAULT_TOP_K,
        min_score: float = 0.0,
    ) -> list[CitationRef]:
        _validate_retrieval_params(top_k, min_score)
        if not query.strip():
            return []
        existing_count = int(self.collection.count())
        if existing_count <= 0:
            return []

        query_emb = self.embedder([query])[0]
        res = self.collection.query(
            query_embeddings=[query_emb],
            n_results=min(top_k, existing_count),
            include=["documents", "metadatas", "distances"],
        )
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        citations: list[CitationRef] = []
        for idx, (doc_text, meta, dist) in enumerate(zip(docs, metas, dists)):
            score = max(0.0, min(1.0, 1.0 - float(dist)))
            if score < min_score:
                continue
            chunk = DocumentChunk(
                chunk_id=f"chroma-{idx}",
                source_id=str(meta.get("source_id", "unknown")),
                title=str(meta.get("title", "Untitled")),
                chunk_index=int(meta.get("chunk_index", idx)),
                text=str(doc_text),
            )
            citations.append(_make_citation(chunk, score))
        citations.sort(key=lambda c: c.score or 0.0, reverse=True)
        return citations[:top_k]


class FaissVectorStore(_BaseVectorStore):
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

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = DEFAULT_TOP_K,
        min_score: float = 0.0,
    ) -> list[CitationRef]:
        _validate_retrieval_params(top_k, min_score)
        if not self.index_path.exists() or not self.meta_path.exists():
            raise FileNotFoundError(f"FAISS index not found in {self.persist_dir}. Run index() first.")
        meta = [DocumentChunk(**item) for item in json.loads(self.meta_path.read_text(encoding="utf-8"))]
        if not meta or not query.strip():
            return []
        index = self._faiss.read_index(str(self.index_path))
        q = self._np.asarray(self.embedder([query]), dtype="float32")
        if q.shape[1] != index.d:
            raise ValueError(f"Query embedding dim ({q.shape[1]}) does not match FAISS index dim ({index.d}).")
        self._faiss.normalize_L2(q)
        scores, indices = index.search(q, min(top_k, len(meta)))
        citations: list[CitationRef] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            bounded_score = max(0.0, min(1.0, float(score)))
            if bounded_score < min_score:
                continue
            citations.append(_make_citation(meta[int(idx)], bounded_score))
        citations.sort(key=lambda c: c.score or 0.0, reverse=True)
        return citations[:top_k]


def create_vector_store(
    backend: str,
    persist_dir: str | Path,
    *,
    embedder: EmbedderFn = hashed_tfidf_embed,
    collection_name: str = "ml_tutor_concepts",
    http_host: str | None = None,
    http_port: int = 8000,
) -> LocalJsonVectorStore | ChromaVectorStore | FaissVectorStore:
    chosen = resolve_backend(backend)
    if chosen == "chroma":
        return ChromaVectorStore(
            persist_dir,
            collection_name=collection_name,
            embedder=embedder,
            http_host=http_host,
            http_port=http_port,
        )
    if chosen == "faiss":
        return FaissVectorStore(persist_dir, embedder=embedder)
    return LocalJsonVectorStore(persist_dir, embedder=embedder)


def ingest_and_retrieve(
    *,
    corpus_path: str | Path,
    persist_dir: str | Path,
    query: str,
    backend: str = "auto",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
    top_k: int = DEFAULT_TOP_K,
    min_score: float = DEFAULT_MIN_SCORE,
    embedder: EmbedderFn = hashed_tfidf_embed,
    http_host: str | None = None,
    http_port: int = 8000,
) -> dict[str, Any]:
    """Convenience end-to-end helper: load -> chunk -> index -> grounded retrieve."""
    _validate_retrieval_params(top_k, min_score)
    chosen = resolve_backend(backend)
    docs = load_corpus_documents(corpus_path)
    chunks = chunk_documents(docs, chunk_size=chunk_size, overlap=overlap)
    store = create_vector_store(
        chosen,
        persist_dir,
        embedder=embedder,
        http_host=http_host,
        http_port=http_port,
    )
    indexed_count = store.index(chunks)
    grounded = store.retrieve_grounded(query, top_k=top_k, min_score=min_score)
    return {
        "backend": chosen,
        "documents": len(docs),
        "chunks_indexed": indexed_count,
        "chunk_size": chunk_size,
        "overlap": overlap,
        "top_k": grounded.top_k,
        "min_score": grounded.min_score,
        "query": query,
        "grounded": grounded.grounded,
        "abstained": grounded.abstained,
        "abstention_reason": grounded.abstention_reason,
        "citations": [c.model_dump(mode="json") for c in grounded.citations],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest, chunk, and retrieve ML notes with source citations.")
    parser.add_argument("--corpus", default="services/mod3_rag/sample_corpus", help="File or directory of .md/.txt notes.")
    parser.add_argument("--backend", default="auto", choices=("auto", "chroma", "faiss", "local"))
    parser.add_argument("--persist-dir", default="data/local_rag", help="Directory for persisted index files.")
    parser.add_argument("--chroma-host", default=None, help="Optional ChromaDB HTTP host (uses PersistentClient if unset).")
    parser.add_argument("--chroma-port", type=int, default=8000)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    parser.add_argument("--query", required=True, help="Learner query to retrieve citations for.")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--min-score", type=float, default=DEFAULT_MIN_SCORE)
    args = parser.parse_args()

    result = ingest_and_retrieve(
        corpus_path=args.corpus,
        persist_dir=args.persist_dir,
        query=args.query,
        backend=args.backend,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        top_k=args.top_k,
        min_score=args.min_score,
        http_host=args.chroma_host,
        http_port=args.chroma_port,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
